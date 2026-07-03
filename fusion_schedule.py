#!/usr/bin/env python
# coding=utf-8
"""
PSO 与 DQN 之间的调度与状态–奖励桥接（不含训练主循环）。

功能概述
--------
- 将 PSO 路径与 ``Config`` 中的融合系数写入 ``Env``（shaping、走廊半径、折返惩罚等）。
- 把原始 ``[x,y,z]`` 增广为网络输入（可选拼接 ``pso_features``，并按阶段衰减 PSO 特征权重）。
- 训练三阶段：用 sigmoid 插值连续调整 ``lambda_pso``、示范采样比例、导引概率等，避免硬切换。
- 在线 PRE：在独立影子环境上沿 PSO 标签链式 ``step``，向回放池写入 ``pso_online`` 转移。

实现说明
--------
- ``unpack_step_result``：统一解析 ``env.step`` 的 3 元组或更长返回值，供训练与 PRE 共用。
- ``push_online_pre_chain``：``clone_env_like`` 复制模板环境的 PSO 相关字段后链式推进。
- ``replay_source_ratio``：对回放池随机子样统计 ``source`` 标签分布，用于日志诊断。

依赖：``config.Config``、``pso_features``、``Env``、``agent.DQN``（类型与回放接口）。
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Tuple

import numpy as np

from Env import Env
from agent import DQN
from config import Config
from pso_features import build_pso_features, compute_label_from_path


def unpack_step_result(step_result: Any):
    """兼容 env.step 返回 3 项或 5 项的情况。"""
    if not isinstance(step_result, (tuple, list)) or len(step_result) < 3:
        raise ValueError(f"Unexpected env.step return format: {step_result}")
    next_state = step_result[0]
    reward = float(step_result[1])
    done = bool(step_result[2])
    return next_state, reward, done


def sync_env_pso(env: Env, pso_path: np.ndarray, cfg: Config) -> None:
    """将 PSO 路径与奖励系数写入 Env（浅拷贝路径数组）。"""
    if pso_path is not None:
        env.pso_path = np.asarray(pso_path, dtype=float).copy()
    else:
        env.pso_path = None
    env.lambda_pso = float(getattr(cfg, "lambda_pso", 0.0))
    env.corridor_radius = float(getattr(cfg, "corridor_radius", 5.0))
    env.use_pso_reward = bool(getattr(cfg, "use_pso_reward", True))
    env.turn_penalty_weight = float(getattr(cfg, "turn_penalty_weight", 0.08))
    env.reverse_penalty = float(getattr(cfg, "reverse_penalty", 0.12))
    env.scale_switch_penalty = float(getattr(cfg, "scale_switch_penalty", 0.03))
    env._rl_gamma = float(getattr(cfg, "gamma", 0.9))
    env._step_efficiency_bonus = float(getattr(cfg, "step_efficiency_bonus", 0.05))
    env.z_progress_penalty_weight = float(getattr(cfg, "z_progress_penalty_weight", 0.0))


def augment_state(
    env: Env,
    pso_path: np.ndarray,
    raw_state,
    cfg: Config,
) -> np.ndarray:
    """
    原始 [x,y,z] -> 网络输入向量（可选拼接 PSO 特征）。

    pso_feature_weight（由 apply_stage_schedule 写入 cfg）：
      - early stage ≈ 1.0：PSO 特征全量输入
      - middle stage ≈ 0.5：半自主，仍保留走廊感知
      - late  stage ≥ late_pso_feature_weight_min（默认 0.05）：极弱输入，
        防止输入分布突变的同时，不再对 Q 值产生明显的 PSO 方向偏置。
    """
    x, y, z = float(raw_state[0]), float(raw_state[1]), float(raw_state[2])
    if pso_path is not None and len(pso_path) >= 2 and bool(getattr(cfg, "use_pso_state", True)):
        feat = build_pso_features(
            env,
            pso_path,
            x,
            y,
            z,
            corridor_radius=float(getattr(env, "corridor_radius", 5.0)),
            pso_confidence=float(getattr(cfg, "pso_confidence", 1.0)),
        )
        weight = float(getattr(cfg, "pso_feature_weight", 1.0))
        feat = feat.astype(np.float32) * weight
        return np.concatenate([np.array([x, y, z], dtype=np.float32), feat])
    return np.array(raw_state, dtype=np.float32)


def clone_env_like(template: Env) -> Env:
    e = Env()
    e.pso_path = template.pso_path
    e.lambda_pso = template.lambda_pso
    e.corridor_radius = template.corridor_radius
    e.use_pso_reward = template.use_pso_reward
    return e


def push_online_pre_chain(
    agent: DQN,
    template_env: Env,
    pso_path: np.ndarray,
    cfg: Config,
    start_xyz: Tuple[float, float, float],
    n_steps: int,
) -> int:
    """在独立 Env 上沿 PSO 导引链式推入若干条 pso_online 样本。"""
    if pso_path is None or len(pso_path) < 2:
        return 0
    shadow = clone_env_like(template_env)
    shadow.x, shadow.y, shadow.z = start_xyz
    added = 0
    for _ in range(max(1, int(n_steps))):
        aug_s = augment_state(shadow, pso_path, shadow._get_state(), cfg)
        try:
            a = compute_label_from_path(shadow, pso_path, [shadow.x, shadow.y, shadow.z])
        except (ValueError, TypeError, IndexError, ArithmeticError):
            break
        raw_next, r, done = unpack_step_result(shadow.step(int(a)))
        aug_next = augment_state(shadow, pso_path, raw_next, cfg)
        agent.memory.push(
            aug_s.tolist(),
            int(a),
            float(r),
            aug_next.tolist(),
            bool(done),
            source="pso_online",
            guide_action=int(a),
            quality_score=0.85,
            priority=0.82,
        )
        added += 1
        if done or float(r) == float(shadow.collision_penalty):
            break
    return added


def guidance_on(agent: DQN, cfg: Config, env: "Env | None" = None) -> bool:
    """
    判断当前步是否采用 PSO 引导动作。

    决策链（任一条件不满足即关闭引导）：
    1. warmup 期：完全随机探索，不引导
    2. epsilon 已衰减到低值：DQN 已收敛，不再需要外部引导
    3. 近终点保护：agent 距终点 < guidance_goal_cutoff 时强制关闭。
       原因：PSO 路径最后几个 waypoint 方向与"直奔目标"方向不一致，
       此时 compute_label_from_path 会把 agent 导向 PSO 的最末 waypoint
       而非目标，产生"路径末端外扩-回拉"拐弯（图中红线末端弯圈）。
    4. 概率采样：base_prob 随帧数指数衰减，base_prob=0 时直接短路跳过
    """
    # 1. warmup
    if agent.frame_idx < int(getattr(cfg, "warmup_pure_rl_steps", 0)):
        return False

    # 2. epsilon 阈值
    eps_now = agent.epsilon(agent.frame_idx)
    if eps_now <= float(getattr(cfg, "guidance_epsilon_threshold", 0.55)):
        return False

    # 3. 近终点保护：禁止在接近目标时引导，防止 PSO waypoint 产生末端拐弯
    cutoff = float(getattr(cfg, "guidance_goal_cutoff", 15.0))
    if cutoff > 0.0 and env is not None:
        dx = float(getattr(env, "x", 0.0)) - float(getattr(env, "target_x", 0.0))
        dy = float(getattr(env, "y", 0.0)) - float(getattr(env, "target_y", 0.0))
        dz = float(getattr(env, "z", 0.0)) - float(getattr(env, "target_z", 0.0))
        if math.sqrt(dx * dx + dy * dy + dz * dz) < cutoff:
            return False

    # 4. 概率采样（base_prob=0 时直接返回 False，无需计算）
    base_p = float(getattr(cfg, "guidance_base_prob", 0.0))
    min_p = float(getattr(cfg, "guidance_min_prob", 0.0))
    if base_p <= 0.0:
        return False
    decay = max(float(getattr(cfg, "guidance_decay_frames", 12000)), 1.0)
    p = min_p + (base_p - min_p) * math.exp(-float(agent.frame_idx) / decay)
    return random.random() < float(np.clip(p, min_p, base_p))


def _sigmoid_lerp(v_start: float, v_end: float, progress: float, center: float, sharpness: float = 10.0) -> float:
    """
    关于 progress 的 sigmoid 插值：progress < center 时接近 v_start，
    progress > center 时接近 v_end，sharpness 控制过渡陡峭程度。
    sharpness=10 时 ±0.2 的进度范围内完成 90% 过渡，足够平滑。
    """
    t = 1.0 / (1.0 + math.exp(-sharpness * (progress - center)))
    return v_start + (v_end - v_start) * t


def apply_stage_schedule(cfg: Config, env: Env, i_episode: int) -> str:
    """
    三阶段调度（ACOG-DQN 单通道重构版）：

    单通道设计原则（参考 ACOG-DQN §2.3）：
      PSO 仅通过动作选择引导（guidance）影响 DQN，其余通道（state features、
      reward shaping、BC loss、replay sample injection）均已关闭。
      当 guidance 在 guidance_stage_boundary（默认 0.60）处完全退出后，
      DQN 已完全通过自身 Q 值学习到最优策略，退出代价为零。

    三阶段用途：
      Early  [0, b1=0.30] : PSO 引导动作选择 + 初始示范样本热身
      Middle [b1, g_b2]   : guidance 逐步衰减，DQN 接管比例上升
      Late   [g_b2, 1.0]  : guidance=0（ACOG-DQN 硬截断），完全 DQN 决策
    """
    progress = float(i_episode + 1) / max(float(cfg.train_eps), 1.0)
    b1, b2 = getattr(cfg, "stage_boundaries", (0.30, 0.70))
    # [Rec 2] guidance 专用截断边界（0.60 对应 ACOG-DQN 的"前 60% 三路策略"）
    g_b2 = float(getattr(cfg, "guidance_stage_boundary", 0.60))

    if progress < b1:
        stage = "early"
    elif progress < b2:
        stage = "middle"
    else:
        stage = "late"

    def blend(v_e, v_m, v_l):
        """early→middle→late 两段 sigmoid 连续过渡。"""
        mid_val = _sigmoid_lerp(v_e, v_m, progress, center=b1)
        return _sigmoid_lerp(mid_val, v_l, progress, center=b2)

    # ── 阶段参数 Late 下界 ───────────────────────────────────────────────
    late_lambda   = float(getattr(cfg, "late_lambda_pso_min", 0.0))
    late_online_pre = float(getattr(cfg, "late_online_pre_prob_min", 0.0))
    late_batch    = float(getattr(cfg, "late_pso_batch_fraction_min", 0.0))
    late_aux_bc   = float(getattr(cfg, "late_aux_bc_weight_min", 0.0))
    late_fail_pre = float(getattr(cfg, "late_fail_pre_inject_min", 4.0))
    late_feat_w   = float(getattr(cfg, "late_pso_feature_weight_min", 1.0))

    # ── 连续调度（奖励/BC/示范比例）───────────────────────────────────────
    cfg.lambda_pso          = blend(0.04, 0.02, late_lambda)
    cfg.online_pre_prob     = blend(0.030, 0.010, late_online_pre)
    cfg.pso_batch_fraction  = blend(0.10, 0.07, late_batch)   # 初始值已降低
    cfg.aux_bc_weight       = blend(0.08, 0.03, late_aux_bc)
    cfg.fail_pre_inject     = max(1, round(blend(8.0, 4.0, late_fail_pre)))
    if bool(getattr(cfg, "use_dynamic_reward_schedule", False)):
        cfg.turn_penalty_weight = blend(0.05, 0.08, 0.12)
        cfg.reverse_penalty = blend(0.08, 0.12, 0.18)
        cfg.scale_switch_penalty = blend(0.02, 0.03, 0.05)
    cfg.pso_feature_weight  = blend(1.0, 0.5, late_feat_w)

    # ── [Rec 2] Guidance 线性衰减 + 硬截断（精确对应 ACOG-DQN p 衰减曲线）───
    # ACOG-DQN：p 从 1.0 线性降至 0 （前 60%），之后 p=0 完全 DQN。
    # 此处：guidance_base_prob / min_prob 在 [0, g_b2] 内线性降至 0，g_b2 后强制归零。
    if progress >= g_b2:
        cfg.guidance_base_prob = 0.0
        cfg.guidance_min_prob  = 0.0
        cfg.guidance_risk_only = False   # 已无引导，risk_only 无意义
    else:
        decay_ratio = 1.0 - progress / g_b2   # 1.0 (开始) → 0.0 (g_b2)
        guide_base_start = float(getattr(cfg, "guidance_init_base_prob", 0.30))
        guide_min_start = float(getattr(cfg, "guidance_init_min_prob", 0.10))
        cfg.guidance_base_prob = guide_base_start * decay_ratio
        cfg.guidance_min_prob  = guide_min_start * decay_ratio
        cfg.guidance_risk_only = False

    # 阈值从 0.40 起始：guidance 仅在 epsilon > 0.40 时启用，约 ep 0-40 生效。
    # 阈值过低(0.05)会让 guidance 持续到 ep 250，DQN 过度依赖 PSO waypoint 路线
    # 导致终点附近出现盘旋路径（Q 值学到"跟 PSO 走"而非独立接近目标）。
    # 现在探索分支已由 use_pso_exploration 独立控制（episode-based, ep 0-800）
    # greedy 分支只需较低阈值（0.25）以便在 agent 尚未稳定时做 PSO 比较
    cfg.guidance_epsilon_threshold = blend(0.25, 0.20, 0.15)

    # ── [Rec 1] 经验筛选百分位：early/middle 用 top-50%，late 全量 ────────
    # 对应 ACOG-DQN §2.3.3："后期不再筛选，调用全部经验池"
    if stage == "late":
        cfg.td_filter_percentile = 1.0
    else:
        cfg.td_filter_percentile = float(getattr(cfg, "td_filter_percentile", 0.5))

    # ── Ablation 开关（消融实验用，优先级高于调度输出）────────────────────
    if bool(getattr(cfg, "ablate_no_pso_reward", False)) or not bool(getattr(cfg, "use_pso_reward", True)):
        cfg.lambda_pso = 0.0
    if bool(getattr(cfg, "ablate_no_online_pre", False)):
        cfg.online_pre_prob = 0.0
    if bool(getattr(cfg, "ablate_no_pso_replay", False)):
        cfg.pso_batch_fraction = 0.0
    if bool(getattr(cfg, "ablate_no_aux_bc", False)) or not bool(getattr(cfg, "use_aux_bc", True)):
        cfg.aux_bc_weight = 0.0
    if bool(getattr(cfg, "ablate_no_guidance", False)):
        cfg.guidance_base_prob = 0.0
        cfg.guidance_min_prob  = 0.0

    # 在线 PRE 全局开关
    if not bool(getattr(cfg, "use_online_pre", True)):
        cfg.online_pre_prob = 0.0

    env.lambda_pso           = float(cfg.lambda_pso)
    env.use_pso_reward       = bool(getattr(cfg, "use_pso_reward", True))
    env.turn_penalty_weight  = float(cfg.turn_penalty_weight)
    env.reverse_penalty      = float(cfg.reverse_penalty)
    env.scale_switch_penalty = float(cfg.scale_switch_penalty)
    env._rl_gamma            = float(getattr(cfg, "gamma", 0.9))
    cfg.current_stage        = stage
    return stage


def replay_source_ratio(agent: DQN, sample_cap: int = 4000) -> str:
    buf = agent.memory.buffer
    if not buf:
        return "(empty buffer)"
    n = min(int(sample_cap), len(buf))
    idx = random.sample(range(len(buf)), n)
    ctr = Counter(str(buf[i]["source"]) for i in idx)
    total = max(sum(ctr.values()), 1)
    parts = []
    for k in sorted(ctr.keys()):
        parts.append(f"{k}:{ctr[k]/total:.2f}")
    return ", ".join(parts)
