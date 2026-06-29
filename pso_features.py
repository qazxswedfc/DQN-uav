#!/usr/bin/env python
# coding=utf-8
"""
PSO 路径几何特征与离散导引动作（与 Env 的 26 邻域一致）。

功能概述
--------
- 定义 PSO 特征维度 ``PSO_FEATURE_DIM`` 与全状态维 ``FULL_STATE_DIM``（位置 + 特征），
  供 ``Config`` 与融合网络对齐。
- 提供折线几何量、沿路径最近点、势函数 shaping 分量，以及从当前位置到 PSO 折线的离散动作标签。

实现说明
--------
- ``build_pso_features``：输出固定长度特征向量，经 ``fusion_schedule.augment_state`` 与
  位置拼接后输入 DQN。
- ``compute_label_from_path``：将连续几何投影为 ``env.towards`` 中的单位步方向索引，
  用于示范动作与在线 PRE。

依赖：``numpy``；与 ``Env`` 交互读取障碍与尺度信息。
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

# 与 MLP input 对齐：3 (xyz) + PSO_FEATURE_DIM
PSO_FEATURE_DIM = 8
FULL_STATE_DIM = 3 + PSO_FEATURE_DIM


def _segment_closest_point(
    p: np.ndarray, a: np.ndarray, b: np.ndarray
) -> Tuple[float, float]:
    """点 p 到线段 ab 的最近点参数 t in [0,1]，返回 (t, sq_dist)。"""
    ab = b - a
    lab2 = float(np.dot(ab, ab))
    if lab2 < 1e-12:
        d = p - a
        return 0.0, float(np.dot(d, d))
    t = float(np.dot(p - a, ab) / lab2)
    t = max(0.0, min(1.0, t))
    closest = a + t * ab
    d = p - closest
    return t, float(np.dot(d, d))


def polyline_geometry(pso_path: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    预计算顶点累积弧长 cumlen[i]，及总长度。
    pso_path: (N, 3) float
    """
    if pso_path is None or len(pso_path) < 2:
        return np.zeros(0, dtype=float), np.zeros((0, 3)), 0.0
    pts = np.asarray(pso_path, dtype=float)
    segs = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    cumlen = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(cumlen[-1])
    return cumlen, pts, total


def closest_on_polyline(
    x: float, y: float, z: float, pts: np.ndarray
) -> Tuple[int, float, float, np.ndarray, np.ndarray, int]:
    """
    返回 (seg_idx, t_on_seg, dist, closest_pt, tangent_unit, next_vertex_idx)
    tangent 指向路径前进方向（沿折线）。
    """
    p = np.array([x, y, z], dtype=float)
    n = len(pts)
    if n < 2:
        c = pts[0].copy() if n == 1 else p.copy()
        return 0, 0.0, float(np.linalg.norm(p - c)), c, np.array([1.0, 0.0, 0.0]), 0

    best_sq = float("inf")
    best_seg = 0
    best_t = 0.0
    best_closest = pts[0].copy()

    for i in range(n - 1):
        t, sqd = _segment_closest_point(p, pts[i], pts[i + 1])
        if sqd < best_sq:
            best_sq = sqd
            best_seg = i
            best_t = t
            best_closest = pts[i] + t * (pts[i + 1] - pts[i])

    i = best_seg
    t = best_t
    seg_vec = pts[i + 1] - pts[i]
    ln = float(np.linalg.norm(seg_vec))
    if ln < 1e-9:
        tangent = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]
    else:
        tangent = seg_vec / ln
    tan_norm = float(np.linalg.norm(tangent))
    if tan_norm > 1e-9:
        tangent = tangent / tan_norm
    else:
        tangent = np.array([1.0, 0.0, 0.0], dtype=float)

    # 下一个路径顶点（沿折线前进方向）
    next_v = min(best_seg + 1, n - 1)

    return best_seg, t, math.sqrt(max(best_sq, 0.0)), best_closest, tangent, next_v


def arc_length_at_closest(cumlen: np.ndarray, seg_idx: int, t: float, pts: np.ndarray) -> float:
    if len(cumlen) == 0:
        return 0.0
    base = cumlen[seg_idx]
    seg_len = float(np.linalg.norm(pts[seg_idx + 1] - pts[seg_idx])) if seg_idx + 1 < len(pts) else 0.0
    return base + t * seg_len


def build_pso_features(
    env,
    pso_path: Optional[np.ndarray],
    x: float,
    y: float,
    z: float,
    corridor_radius: float = 5.0,
    pso_confidence: float = 1.0,
) -> np.ndarray:
    """
    构造 PSO_FEATURE_DIM 维特征（不含 xyz）。
    """
    out = np.zeros(PSO_FEATURE_DIM, dtype=np.float32)
    if pso_path is None or len(pso_path) < 2:
        return out

    diag = math.sqrt(
        (env.x_max - env.x_min) ** 2
        + (env.y_max - env.y_min) ** 2
        + (env.z_max - env.z_min) ** 2
    )
    pts = np.asarray(pso_path, dtype=float)
    cumlen, _, total_len = polyline_geometry(pts)
    seg_idx, t, dist, _, tangent, next_v = closest_on_polyline(x, y, z, pts)

    out[0] = np.clip(dist / (diag + 1e-6), 0.0, 1.0)
    s_along = arc_length_at_closest(cumlen, seg_idx, t, pts)
    out[1] = np.clip(s_along / (total_len + 1e-6), 0.0, 1.0)
    out[2] = float(seg_idx) / max(len(pts) - 2, 1)
    out[3] = 1.0 if dist <= corridor_radius else 0.0
    goal_vec = np.array(
        [env.target_x - x, env.target_y - y, env.target_z - z], dtype=float
    )
    gn = float(np.linalg.norm(goal_vec))
    if gn > 1e-6:
        goal_vec = goal_vec / gn
    out[4] = float(np.clip(np.dot(tangent, goal_vec), -1.0, 1.0))

    # ── 前向 next_v 推进：防止"全局最近段"跳回已走过的线段导致特征向量反向
    # 从 next_v 开始向后搜索，找第一个在 agent-to-goal 方向"前方"的 waypoint。
    # 若所有 waypoint 都在后方（已超越终点），则使用最后一个 waypoint。
    p_agent = np.array([x, y, z], dtype=float)
    to_goal = goal_vec.copy()   # 已单位化
    forward_v = next_v
    for k in range(next_v, len(pts)):
        to_wp = pts[k] - p_agent
        wp_norm = float(np.linalg.norm(to_wp))
        if wp_norm < 1e-6:
            continue
        # 该 waypoint 在目标方向上有正分量 → 认为是"前方"
        if float(np.dot(to_wp / wp_norm, to_goal)) > -0.1:
            forward_v = k
            break
    else:
        forward_v = len(pts) - 1   # 全部在后方时指向终点

    toward_next = pts[forward_v] - p_agent
    tn = float(np.linalg.norm(toward_next))
    if tn > 1e-6:
        toward_next = toward_next / tn
    out[5] = float(np.clip(toward_next[0], -1.0, 1.0))
    out[6] = float(np.clip(toward_next[1], -1.0, 1.0))
    out[7] = float(np.clip(pso_confidence, 0.0, 1.0))
    return out


def compute_label_from_path(
    env,
    pso_path: Optional[np.ndarray],
    state_xyz: List[float],
) -> int:
    """
    在全部合法动作（含多尺度）中选使到路径下一吸引点距离最小的一步。
    多尺度动作用 env.if_action_collides() 检查所有中间整数点，
    避免推荐一个"终点无障碍但中途穿障"的非法大步长动作。
    """
    if pso_path is None or len(pso_path) < 2:
        return 0
    x, y, z = float(state_xyz[0]), float(state_xyz[1]), float(state_xyz[2])
    pts = np.asarray(pso_path, dtype=float)
    _, _, _, _, _, next_v = closest_on_polyline(x, y, z, pts)
    target = pts[next_v]

    best_a = 0
    best_d = float("inf")
    for a, disp in enumerate(env.towards):
        # 多尺度：检查路径上所有中间整数点
        if env.if_action_collides(x, y, z, a):
            continue
        nx = x + disp[0]
        ny = y + disp[1]
        nz = z + disp[2]
        d = math.sqrt((nx - target[0]) ** 2 + (ny - target[1]) ** 2
                      + (nz - target[2]) ** 2)
        if d < best_d:
            best_d = d
            best_a = a
    if best_d == float("inf"):
        return 0
    return best_a


def _pso_potential(s_along: float, total_len: float, dist_to_path: float,
                   corridor_radius: float,
                   collision_weight: float = 1.0) -> float:
    """
    势函数 Φ(s) = collision_weight × (Φ_progress + Φ_corridor)。

    collision_weight: 外部传入，当该 PSO 路径段经过障碍区域时可衰减至 0，
    使 F = γΦ(s') - Φ(s) 自动失效，避免"锚定在碰撞路径段"陷阱。
    """
    phi_progress = s_along / (total_len + 1e-6)
    if dist_to_path <= corridor_radius:
        phi_corridor = 0.5
    else:
        excess = (dist_to_path - corridor_radius) / (corridor_radius + 1e-6)
        phi_corridor = 0.5 * math.exp(-excess)
    return collision_weight * (phi_progress + phi_corridor)


def _segment_collision_weight(env, pts: np.ndarray, seg_idx: int) -> float:
    """
    计算折线段 [pts[seg_idx], pts[seg_idx+1]] 的碰撞权重。
    若该线段的中点落在障碍区域内，权重衰减为 0，
    否则为 1.0。这样势函数在 PSO 自身有碰撞的段上不产生吸引力。
    """
    if env is None or seg_idx + 1 >= len(pts):
        return 1.0
    mid = (pts[seg_idx] + pts[seg_idx + 1]) / 2.0
    if env.if_in_obs(float(mid[0]), float(mid[1]), float(mid[2])):
        return 0.0
    return 1.0


def pso_shaping_components(
    env,
    pso_path: Optional[np.ndarray],
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    action: int,
    corridor_radius: float,
    gamma: float = 0.9,
) -> Tuple[float, float, float, float]:
    """
    返回 (F_potential, 0.0, 0.0, new_arc_progress01)。

    r_align 项已移除：
    - r_align 给"与 PSO 动作完全一致"的 step 固定 +0.2 离散奖励，
      在多尺度动作空间中极易产生量化误差——PSO 推荐 scale-1 而
      DQN 用 scale-5 到达更远位置时，两者方向向量相同但 action_idx 不同，
      r_align 始终为 0，相当于惩罚了实际更高效的大步长动作。
    - 离散奖励阶跃不满足 Ng et al. 1999 的势函数形式，会改变最优策略。

    F_potential = γΦ(s') - Φ(s) 满足势函数定理；
    障碍路径段的 collision_weight=0 消除"锚定在碰撞段"陷阱。
    """
    if pso_path is None or len(pso_path) < 2:
        return 0.0, 0.0, 0.0, 0.0

    pts = np.asarray(pso_path, dtype=float)
    cumlen, _, total_len = polyline_geometry(pts)
    if total_len < 1e-6:
        return 0.0, 0.0, 0.0, 0.0

    s0_seg, s0_t, d0, _, _, _ = closest_on_polyline(x0, y0, z0, pts)
    s1_seg, s1_t, d1, _, _, _ = closest_on_polyline(x1, y1, z1, pts)
    s0_along = arc_length_at_closest(cumlen, s0_seg, s0_t, pts)
    s1_along = arc_length_at_closest(cumlen, s1_seg, s1_t, pts)

    # 障碍碰撞权重：PSO 路径自身经过障碍区域的段，势函数失效
    w0 = _segment_collision_weight(env, pts, s0_seg)
    w1 = _segment_collision_weight(env, pts, s1_seg)

    phi_s  = _pso_potential(s0_along, total_len, d0, corridor_radius,
                            collision_weight=w0)
    phi_s1 = _pso_potential(s1_along, total_len, d1, corridor_radius,
                            collision_weight=w1)
    F_potential = gamma * phi_s1 - phi_s

    p01 = s1_along / (total_len + 1e-6)

    return float(F_potential), 0.0, 0.0, float(p01)


def mean_distance_to_pso_path(
    pso_path: Optional[np.ndarray],
    x: List[float],
    y: List[float],
    z: List[float],
) -> float:
    """离散轨迹点到 PSO 折线的平均欧氏距离（用于消融日志 / 离管指标）。"""
    if pso_path is None or len(pso_path) < 2:
        return 0.0
    pts = np.asarray(pso_path, dtype=float)
    n = min(len(x), len(y), len(z))
    if n <= 0:
        return 0.0
    s = 0.0
    for i in range(n):
        _, _, d, _, _, _ = closest_on_polyline(float(x[i]), float(y[i]), float(z[i]), pts)
        s += d
    return float(s / n)
