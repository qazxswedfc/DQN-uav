#!/usr/bin/env python
# coding=utf-8
"""
路径几何度量、碰撞检测与路径质量对比（与训练循环解耦）。

功能概述
--------
- 将离散点列 ``(x,y,z)`` 转为折线后计算长度、平滑度；提供 RDP 简化用于可视化口径统一。
- 对路径做分段插值碰撞检测；校验轨迹是否满足环境多尺度离散动作的连续性约束。
- ``compare_paths_quality``：打印并返回两条路径相对指标，便于消融或论文级对比。

实现说明
--------
- 长度与平滑度底层复用 ``pso3D`` 中基于 ``numpy`` 数组的实现（``path_length_3d`` /
  ``smoothness_3d``），本模块负责列表到数组的适配。
- ``is_discrete_continuous_path``：从 ``Env.SCALES`` 推断最大单轴步长，与多尺度动作空间一致。
"""

from __future__ import annotations

import numpy as np

from Env import Env
from pso3D import path_length_3d as pso_path_length_3d, smoothness_3d as pso_smoothness_3d


def _xyz_to_path(x, y, z) -> np.ndarray:
    n = min(len(x), len(y), len(z))
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    return np.column_stack(
        (
            np.asarray(x[:n], dtype=float),
            np.asarray(y[:n], dtype=float),
            np.asarray(z[:n], dtype=float),
        )
    )


def path_length_3d(x, y, z):
    return float(pso_path_length_3d(_xyz_to_path(x, y, z)))


def path_smoothness_3d(x, y, z):
    return float(pso_smoothness_3d(_xyz_to_path(x, y, z)))


def rdp_simplify_path(x_list, y_list, z_list, epsilon: float = 1.5):
    """
    Ramer-Douglas-Peucker 路径简化。
    去除偏离相邻端点连线不超过 epsilon 的中间点，保留拐弯和避障关键节点。
    仅用于可视化与指标展示，不改变训练数据。
    epsilon=1.5 可保留障碍绕行节点，同时消除微锯齿。
    """
    points = list(zip(x_list, y_list, z_list))
    if len(points) < 3:
        return x_list, y_list, z_list

    def _rdp(pts, eps):
        if len(pts) < 3:
            return pts
        start = np.array(pts[0], dtype=float)
        end = np.array(pts[-1], dtype=float)
        line = end - start
        llen2 = float(np.dot(line, line))
        max_d, max_i = 0.0, 0
        for i in range(1, len(pts) - 1):
            p = np.array(pts[i], dtype=float)
            if llen2 < 1e-12:
                d = float(np.linalg.norm(p - start))
            else:
                t = float(np.clip(np.dot(p - start, line) / llen2, 0.0, 1.0))
                d = float(np.linalg.norm(p - (start + t * line)))
            if d > max_d:
                max_d, max_i = d, i
        if max_d > eps:
            left = _rdp(pts[: max_i + 1], eps)
            right = _rdp(pts[max_i:], eps)
            return left[:-1] + right
        return [pts[0], pts[-1]]

    simplified = _rdp(points, epsilon)
    xs = [p[0] for p in simplified]
    ys = [p[1] for p in simplified]
    zs = [p[2] for p in simplified]
    return xs, ys, zs


def check_path_collision(env: Env, x, y, z, steps_per_seg=None):
    """
    逐段插值检查碰撞（比只检查离散点更严格）。
    若 steps_per_seg 为 None，则按段长自适应采样，避免长段漏检。
    """
    n = min(len(x), len(y), len(z))
    if n < 2:
        return False, -1

    for i in range(n - 1):
        p1 = np.array([x[i], y[i], z[i]], dtype=float)
        p2 = np.array([x[i + 1], y[i + 1], z[i + 1]], dtype=float)
        seg_len = float(np.linalg.norm(p2 - p1))
        adaptive_steps = max(2, int(np.ceil(seg_len)) + 1)
        if steps_per_seg is None:
            n_steps = adaptive_steps
        else:
            n_steps = max(int(steps_per_seg), adaptive_steps)
        t = np.linspace(0, 1, n_steps)[:, None]
        pts = p1 * (1 - t) + p2 * t
        for _k, p in enumerate(pts):
            if env.if_in_obs(float(p[0]), float(p[1]), float(p[2])):
                return True, i  # 第 i 段发生碰撞
    return False, -1


def is_discrete_continuous_path(x, y, z, tol: float = 1e-6, max_step_scale: int = None) -> bool:
    """
    检查离散轨迹是否连续：相邻点位移必须是某个合法 scale 的整数倍方向步。
    多尺度动作（scale ∈ {1,3,5}）时允许相邻点最大位移 = max_scale × √3。
    若 max_step_scale 为 None，自动从 Env.SCALES 推断；传入 1 则退化为原始单步检查。
    """
    n = min(len(x), len(y), len(z))
    if n < 2:
        return False

    if max_step_scale is None:
        try:
            from Env import Env as _Env

            max_step_scale = max(_Env.SCALES)
        except Exception:
            max_step_scale = 1

    max_axis_step = float(max_step_scale) + tol  # 单轴最大允许位移

    for i in range(n - 1):
        dx = abs(float(x[i + 1]) - float(x[i]))
        dy = abs(float(y[i + 1]) - float(y[i]))
        dz = abs(float(z[i + 1]) - float(z[i]))
        # 必须移动（防止原地停留）
        if dx < tol and dy < tol and dz < tol:
            return False
        # 各轴位移不超过最大合法步长
        if dx > max_axis_step or dy > max_axis_step or dz > max_axis_step:
            return False
    return True


def compare_paths_quality(env, path_x, path_y, path_z, reference_x, reference_y, reference_z, name="Path"):
    """对比两条路径的质量指标，用于验证融合效果。"""
    path_length = path_length_3d(path_x, path_y, path_z)
    path_smooth = path_smoothness_3d(path_x, path_y, path_z)
    has_collision, _ = check_path_collision(env, path_x, path_y, path_z)

    ref_length = path_length_3d(reference_x, reference_y, reference_z)
    ref_smooth = path_smoothness_3d(reference_x, reference_y, reference_z)

    length_gain = (ref_length - path_length) / (ref_length + 1e-6) * 100  # 百分比改进
    smooth_gain = (ref_smooth - path_smooth) / (ref_smooth + 1e-6) * 100

    print(f"""
    [路径对比] {name}
    ────────────────────
    长度: {path_length:.2f} (vs PSO {ref_length:.2f}, 改进 {length_gain:+.1f}%)
    平滑度: {path_smooth:.4f} (vs PSO {ref_smooth:.4f}, 改进 {smooth_gain:+.1f}%)
    碰撞: {'✗' if has_collision else '✓'}
    步数: {len(path_x)}
    """)

    return {
        "length": path_length,
        "smooth": path_smooth,
        "collision": int(has_collision),
        "length_gain": length_gain,
        "smooth_gain": smooth_gain,
    }
