#!/usr/bin/env python
# coding=utf-8
"""
基于 PSO 路径的经验回放预填充与示范相关工具。

功能概述
--------
- 将连续 PSO 路径离散为与环境 ``towards`` 一致的动作序列，仿真 ``env.step`` 生成转移并
  写入回放池（``source="pso"``），可选按 PSO 迭代统计划分质量档以设置优先级。
- 提供轨迹质量标量、回放 ``source`` 抽样摘要，供训练日志或消融实验使用。

实现说明
--------
- ``_pso_path_to_discrete_actions``：路径点四舍五入到整数网格，相邻点差分分解为单位方向步，
  再映射为动作索引；起终点强制与 ``env.start`` / ``env.goal`` 对齐。
- ``prefill_replay_with_pso``：依赖 ``fusion_schedule`` 的 ``sync_env_pso``、``augment_state``、
  ``unpack_step_result``，与主训练使用同一状态增广与步进语义。

依赖：``config``、``fusion_schedule``、``Env``、``agent.DQN``。
"""

from __future__ import annotations

import random
from collections import Counter
from typing import List, Tuple

import numpy as np

from Env import Env
from agent import DQN
from config import Config
from fusion_schedule import augment_state, sync_env_pso, unpack_step_result


def summarize_replay_sources(agent: DQN, sample_cap: int = 4000) -> str:
    """随机抽样统计回放池中 source 分布（用于消融日志）。"""
    buf = agent.memory.buffer
    if not buf:
        return "(empty buffer)"

    n = min(int(sample_cap), len(buf))
    idx = random.sample(range(len(buf)), n)
    ctr = Counter(str(buf[i]["source"]) for i in idx)
    return ", ".join(f"{k}={v}" for k, v in sorted(ctr.items()))


def evaluate_pso_quality_tiers(pso_stats, num_tiers: int = 3) -> dict:
    """
    从 PSO 迭代统计中提取多个质量等级的示范轨迹段。

    思路：迭代中的 fitness 值从高到低排序，分为 num_tiers 个等级；
    最好的k%为"优秀"（priority=0.9），中间为"良好"（priority=0.6），最差为"导引"（priority=0.4）。

    Returns: {"tiers": [tier_info, ...], "best_fitness": ..., "worst_fitness": ...}
    """
    if not pso_stats or len(pso_stats) < 2:
        return {"tiers": [], "best_fitness": float("inf"), "worst_fitness": 0.0}

    fitnesses = np.array([s.best_fitness for s in pso_stats])
    best_fitness = float(fitnesses.min())
    worst_fitness = float(fitnesses.max())
    fitness_range = max(worst_fitness - best_fitness, 1e-6)

    tiers = []
    tier_names = ["excellent", "good", "fair"]
    tier_priorities = [0.9, 0.6, 0.35]

    for tier_id in range(min(num_tiers, len(tier_names))):
        threshold_low = best_fitness + (fitness_range * tier_id / max(num_tiers, 1))
        threshold_high = best_fitness + (fitness_range * (tier_id + 1) / max(num_tiers, 1))

        tier_stats = [s for s in pso_stats if threshold_low <= s.best_fitness < threshold_high]
        if tier_stats:
            quality_score = 1.0 - (tier_id / max(num_tiers, 1))  # 越高等级，分越高
            priority = tier_priorities[tier_id]
            tiers.append(
                {
                    "name": tier_names[tier_id],
                    "quality_score": quality_score,
                    "priority": priority,
                    "fitness_range": (threshold_low, threshold_high),
                    "count": len(tier_stats),
                    "stats": tier_stats,
                }
            )

    return {
        "tiers": tiers,
        "best_fitness": best_fitness,
        "worst_fitness": worst_fitness,
        "num_tiers": len(tiers),
    }


def compute_trajectory_quality_score(
    path_length: float,
    smoothness: float,
    collision: int,
    ref_length: float,
    ref_smooth: float,
) -> float:
    """
    为单条轨迹计算质量分（0 ~ 1）。

    综合考虑：路径长度、平滑度、碰撞。相对于参考值（通常是 PSO 结果）进行评分。
    """
    if collision > 0:
        return 0.1  # 有碰撞直接低分

    # 长度评分：越短越好
    length_score = 1.0 - min(path_length / (ref_length + 1e-6), 1.0) if ref_length > 0 else 0.5

    # 平滑度评分：越低越好
    smooth_score = 1.0 - min(smoothness / (ref_smooth + 1e-6), 1.0) if ref_smooth > 0 else 0.5

    # 综合分（长度权 0.6，平滑度权 0.4）
    quality = 0.6 * length_score + 0.4 * smooth_score
    return float(np.clip(quality, 0.0, 1.0))


def _action_index_from_step(env: Env, step: Tuple[int, int, int]) -> int:
    """把 (dx,dy,dz) in {-1,0,1}^3\\{0} 映射到 env.towards 的动作索引。"""
    dx, dy, dz = step
    for i, (tx, ty, tz) in enumerate(env.towards):
        if int(tx) == int(dx) and int(ty) == int(dy) and int(tz) == int(dz):
            return i
    raise ValueError(f"Invalid step {step}, not found in env.towards")


def _pso_path_to_discrete_actions(env: Env, pso_path: np.ndarray) -> List[int]:
    """将 PSO 的连续 3D 路径离散成环境的 26 动作序列。

    环境一步是 (dx,dy,dz) ∈ {-1,0,1}^3 \\ {(0,0,0)}。
    这里把 PSO waypoint 四舍五入到整数网格，并把相邻 waypoint 之间的差分分解为若干单位步。
    """
    if pso_path is None or len(pso_path) < 2:
        return []

    pts = np.array(pso_path, dtype=float)
    pts = np.rint(pts).astype(int)

    # 强制起终点一致，避免 rounding 后偏离
    pts[0] = np.array(env.start, dtype=int)
    pts[-1] = np.array(env.goal, dtype=int)

    actions: List[int] = []
    cur = pts[0].copy()
    for target in pts[1:]:
        # 将 cur -> target 的位移拆成若干步，每步各轴取 sign
        while True:
            delta = target - cur
            if delta[0] == 0 and delta[1] == 0 and delta[2] == 0:
                break
            step = (
                int(np.sign(delta[0])),
                int(np.sign(delta[1])),
                int(np.sign(delta[2])),
            )
            if step == (0, 0, 0):
                break
            actions.append(_action_index_from_step(env, step))
            cur = cur + np.array(step, dtype=int)

    return actions


def prefill_replay_with_pso(
    agent: DQN,
    env: Env,
    pso_path: np.ndarray,
    cfg: Config,
    *,
    pso_stats: List = None,
    repeat: int = 3,
    max_steps: int = 6000,
) -> dict:
    """
    用 PSO 路径生成 demonstration transitions，并预填充到 DQN 经验回放池。

    融合增强：若提供 pso_stats，则按质量等级分配优先级和质量分。
    原理：DQN 是 off-policy，可直接学习其他策略（PSO 轨迹）产生的转移样本。
    repeat 用于在无优先回放时增强 demo 的采样概率。
    """
    actions = _pso_path_to_discrete_actions(env, pso_path)
    if not actions:
        return {"added": 0, "actions": 0, "collisions": 0}

    # 评估 PSO 质量等级
    quality_tiers = evaluate_pso_quality_tiers(pso_stats, num_tiers=3) if pso_stats else None

    # 使用最高等级的优先级（excellent tier）
    if quality_tiers and quality_tiers["tiers"]:
        best_tier = quality_tiers["tiers"][0]  # excellent tier
        default_priority = best_tier["priority"]
        default_quality = best_tier["quality_score"]
    else:
        default_priority = 0.9
        default_quality = 1.0

    sync_env_pso(env, pso_path, cfg)

    added = 0
    collisions = 0
    for _ in range(max(1, int(repeat))):
        raw0 = env.reset()
        state = augment_state(env, pso_path, raw0, cfg)
        steps = 0
        for a in actions:
            if steps >= max_steps:
                break
            raw_next, reward, done = unpack_step_result(env.step(int(a)))
            if float(reward) == float(env.collision_penalty):
                collisions += 1
                break
            aug_next = augment_state(env, pso_path, raw_next, cfg)
            agent.memory.push(
                state.tolist(),
                int(a),
                float(reward),
                aug_next.tolist(),
                bool(done),
                source="pso",
                guide_action=int(a),
                quality_score=default_quality,
                priority=default_priority,
            )
            added += 1
            state = aug_next
            steps += 1
            if done:
                break

    if quality_tiers and quality_tiers.get("tiers"):
        print(
            f"[PSO Fusion] Quality tiers: {quality_tiers['num_tiers']} levels, "
            f"Best tier: {quality_tiers['tiers'][0]['name']} (priority={quality_tiers['tiers'][0]['priority']})"
        )

    return {"added": added, "actions": len(actions), "collisions": collisions, "quality_tiers": quality_tiers}
