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
    env._rl_gamma = float(getattr(cfg, "gamma", 0.9))
    env._step_efficiency_bonus = float(getattr(cfg, "step_efficiency_bonus", 0.05))


def augment_state(
    env: Env,
    pso_path: np.ndarray,
    raw_state,
    cfg: Config,
) -> np.ndarray:
    """
    原始 [x,y,z] -> 网络输入向量（可选拼接 PSO 特征）。

    pso_feature_weight（由 apply_stage_schedule 写入 cfg）：
      - early stage ≈ 1.0：PSO 特征全量输入，FusionResidual 充分利用路径信息
      - late  stage ≈ 0.0：PSO 特征置零，网络退化为纯位置输入，
        消除 FusionResidual 在 late stage 的"路径锚定"效应。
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
    return np.array([x, y, z], dtype=np.float32)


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
        aug_s = augment_state(shadow, pso_path, [shadow.x, shadow.y, shadow.z], cfg)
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


def guidance_on(agent: DQN, cfg: Config) -> bool:
    # 训练最早期先让 DQN 学基本可行动作，避免直接被路径导引“接管”
    if agent.frame_idx < int(getattr(cfg, "warmup_pure_rl_steps", 0)):
        return False

    eps_now = agent.epsilon(agent.frame_idx)
    if eps_now <= float(getattr(cfg, "guidance_epsilon_threshold", 0.55)):
        return False

    # 导引概率随帧数衰减，避免后期过度依赖 PSO
    base_p = float(getattr(cfg, "guidance_base_prob", 0.35))
    min_p = float(getattr(cfg, "guidance_min_prob", 0.02))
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
    三阶段调度（渐进插值版）：
    用两个 sigmoid 软过渡替代原先的硬切换，消除分布激变。
    Early [0, b1]: PSO 引导探索 + 强示范注入
    Middle [b1, b2]: 强化 replay 中 PSO 样本优先训练
    Late [b2, 1.0]: 风险触发纠偏，DQN 主导
    """
    progress = float(i_episode + 1) / max(float(cfg.train_eps), 1.0)
    b1, b2 = getattr(cfg, "stage_boundaries", (0.30, 0.70))

    # 当前所属阶段（只影响标签显示，参数已连续）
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

    cfg.lambda_pso = blend(0.12, 0.08, 0.00)  # late stage 完全关闭 PSO shaping
    cfg.online_pre_prob = blend(0.030, 0.010, 0.001)
    cfg.pso_batch_fraction = blend(0.35, 0.20, 0.03)
    cfg.aux_bc_weight = blend(0.08, 0.03, 0.00)
    cfg.guidance_epsilon_threshold = blend(0.05, 0.20, 0.40)
    cfg.guidance_base_prob = blend(0.75, 0.35, 0.03)
    cfg.guidance_min_prob = blend(0.25, 0.08, 0.00)
    cfg.guidance_risk_only = stage == "late"
    cfg.fail_pre_inject = max(1, round(blend(8.0, 4.0, 1.0)))
    cfg.turn_penalty_weight = blend(0.05, 0.08, 0.12)
    cfg.reverse_penalty = blend(0.08, 0.12, 0.18)
    cfg.pso_feature_weight = blend(1.0, 0.5, 0.0)

    env.lambda_pso = float(cfg.lambda_pso)
    env.turn_penalty_weight = float(cfg.turn_penalty_weight)
    env.reverse_penalty = float(cfg.reverse_penalty)
    env._rl_gamma = float(getattr(cfg, "gamma", 0.9))
    cfg.current_stage = stage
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
