# -*- coding: utf-8 -*-
"""
旧版 / 实验用 PSO 参考实现（当前全部为注释）。

功能概述
--------
- 保留早期粒子、适应度与动态惯性权重的草稿代码，便于对照 ``pso3D.py`` 中的现行实现。
- 主流程与 ``main.py`` 均使用 ``pso3D.PSO3D``，本文件不参与 import 依赖。

说明：若需恢复其中算法，请取消注释并解决与 ``pso3D`` 的符号重复问题。
"""
# import numpy as np
# import math
# from dataclasses import dataclass
# from typing import List, Tuple

# @dataclass
# class OptimizationStats:
#     iteration: int
#     best_fitness: float
#     path_length: float
#     smoothness: float
#     collision_count: int

# def path_length_3d(path: np.ndarray) -> float:
#     if len(path) < 2:
#         return 0.0
#     dif = path[1:] - path[:-1]
#     return float(np.sum(np.linalg.norm(dif, axis=1)))

# def smoothness_3d(path: np.ndarray) -> float:
#     # 角度累加：越小越平滑
#     if len(path) < 3:
#         return 0.0
#     s = 0.0
#     for i in range(1, len(path)-1):
#         v1 = path[i] - path[i-1]
#         v2 = path[i+1] - path[i]
#         n1 = np.linalg.norm(v1)
#         n2 = np.linalg.norm(v2)
#         if n1 < 1e-9 or n2 < 1e-9:
#             continue
#         cos = np.clip(np.dot(v1, v2) / (n1*n2), -1.0, 1.0)
#         s += float(np.arccos(cos))
#     return s

# def interpolate_points_3d(p1: np.ndarray, p2: np.ndarray, steps: int = 20) -> np.ndarray:
#     t = np.linspace(0, 1, steps)[:, None]
#     return p1*(1-t) + p2*t

# def collision_count_path(env, path: np.ndarray, steps_per_seg: int = 20) -> int:
#     cnt = 0
#     for i in range(len(path)-1):
#         pts = interpolate_points_3d(path[i], path[i+1], steps=steps_per_seg)
#         for p in pts:
#             if env.if_in_obs(float(p[0]), float(p[1]), float(p[2])):
#                 cnt += 1
#     return cnt

# class Particle:
#     def __init__(self, n_waypoints: int, bounds: Tuple[Tuple[float,float],Tuple[float,float],Tuple[float,float]],
#                  start: np.ndarray, goal: np.ndarray):
#         self.n = n_waypoints
#         self.bounds = bounds

#         # 用直线+高斯扰动初始化
#         t = np.linspace(0, 1, n_waypoints)[:, None]
#         line = start*(1-t) + goal*t
#         variation_scale = np.linalg.norm(goal-start) * 0.05
#         noise = np.random.normal(0, variation_scale, size=(n_waypoints, 3))
#         pos = line + noise

#         # 固定端点
#         pos[0] = start
#         pos[-1] = goal

#         # clip
#         pos[:,0] = np.clip(pos[:,0], bounds[0][0], bounds[0][1])
#         pos[:,1] = np.clip(pos[:,1], bounds[1][0], bounds[1][1])
#         pos[:,2] = np.clip(pos[:,2], bounds[2][0], bounds[2][1])

#         self.position = pos
#         self.velocity = np.random.uniform(-0.5, 0.5, size=(n_waypoints, 3))
#         self.velocity[0] = 0
#         self.velocity[-1] = 0

#         self.best_position = self.position.copy()
#         self.best_score = float('inf')

# class PSO:
#     def __init__(self, env, num_particles: int = 40, n_waypoints: int = 60,
#                  w: float = 0.8, w_damping: float = 0.995, c1: float = 1.5, c2: float = 1.5,
#                  collision_weight: float = 1000.0, smooth_weight: float = 5.0):
#         self.env = env
#         self.num_particles = num_particles
#         self.n_waypoints = n_waypoints

#         self.start = np.array(env.start, dtype=float)
#         self.goal = np.array(env.goal, dtype=float)
#         self.bounds = ((env.x_min, env.x_max), (env.y_min, env.y_max), (env.z_min, env.z_max))

#         self.w = w
#         self.w_damping = w_damping
#         self.c1 = c1
#         self.c2 = c2

#         # 适应度权重
#         self.collision_weight = collision_weight
#         self.smooth_weight = smooth_weight

#         self.particles = [Particle(n_waypoints, self.bounds, self.start, self.goal)
#                           for _ in range(num_particles)]
#         self.gbest_pos = None
#         self.gbest_score = float('inf')

#         self.stats: List[OptimizationStats] = []

#     # def fitness(self, path: np.ndarray) -> Tuple[float, float, float, int]:
#     #     L = path_length_3d(path)
#     #     S = smoothness_3d(path)
#     #     C = collision_count_path(self.env, path, steps_per_seg=15)
#     #
#     #
#     #     # 适应度：越小越好
#     #     score = L + self.smooth_weight*S + self.collision_weight*C
#     #     return score, L, S, C
#     def fitness(self, path: np.ndarray) -> Tuple[float, float, float, int]:
#         # 基本指标
#         L = path_length_3d(path)
#         S = smoothness_3d(path)

#         # ——(1) 更严格的碰撞：插值步数随段长自适应（避免跨越柱体却漏检）
#         C = 0
#         for i in range(len(path) - 1):
#             seg_len = float(np.linalg.norm(path[i + 1] - path[i]))
#             steps = int(max(15, seg_len * 3))  # 段越长，插值越密
#             pts = interpolate_points_3d(path[i], path[i + 1], steps=steps)
#             for p in pts:
#                 if self.env.if_in_obs(float(p[0]), float(p[1]), float(p[2])):
#                     C += 1

#         # ——(2) 相邻点间距约束（关键！让路径不乱跳）
#         seg = np.linalg.norm(path[1:] - path[:-1], axis=1)
#         max_step = 6.0  # 允许的最大相邻距离（你可以调 4~8）
#         stretch_penalty = float(np.sum(np.maximum(0.0, seg - max_step)))

#         # ——(3) 端点贴合（稳一点，避免被速度带偏）
#         start_err = float(np.linalg.norm(path[0] - self.start))
#         goal_err = float(np.linalg.norm(path[-1] - self.goal))

#         # ——(4) 碰撞硬惩罚（只要碰一次就把分数拉爆，逼迫PSO找无碰撞解）
#         hard_collision_penalty = 0.0
#         if C > 0:
#             hard_collision_penalty = 1e6

#         # 适应度（越小越好）
#         score = (
#                 L
#                 + self.smooth_weight * S
#                 + 100.0 * stretch_penalty  # 连续性：建议先用 50~200
#                 + 1000.0 * (start_err + goal_err)
#                 + hard_collision_penalty
#                 + self.collision_weight * C  # 软惩罚，配合 hard penalty
#         )
#         return score, L, S, C

#     # def step(self, inertia_w: float):
#     #     for p in self.particles:
#     #         score, _, _, _ = self.fitness(p.position)
#     #         if score < p.best_score:
#     #             p.best_score = score
#     #             p.best_position = p.position.copy()
#     #         if score < self.gbest_score:
#     #             self.gbest_score = score
#     #             self.gbest_pos = p.position.copy()
#     #
#     #     # 更新速度和位置（端点固定）
#     #     for p in self.particles:
#     #         r1 = np.random.rand()
#     #         r2 = np.random.rand()
#     #         p.velocity = (inertia_w * p.velocity +
#     #                       self.c1 * r1 * (p.best_position - p.position) +
#     #                       self.c2 * r2 * (self.gbest_pos - p.position))
#     #
#     #         p.velocity[0] = 0
#     #         p.velocity[-1] = 0
#     #
#     #         p.position = p.position + p.velocity
#     #
#     #         # clip + 固定端点
#     #         p.position[:,0] = np.clip(p.position[:,0], self.bounds[0][0], self.bounds[0][1])
#     #         p.position[:,1] = np.clip(p.position[:,1], self.bounds[1][0], self.bounds[1][1])
#     #         p.position[:,2] = np.clip(p.position[:,2], self.bounds[2][0], self.bounds[2][1])
#     #         p.position[0] = self.start
#     #         p.position[-1] = self.goal


#     # def step(self, inertia_w: float):
#     #     # 先评估 & 更新 pbest / gbest
#     #     for p in self.particles:
#     #         score, _, _, _ = self.fitness(p.position)
#     #         if score < p.best_score:
#     #             p.best_score = score
#     #             p.best_position = p.position.copy()
#     #         if score < self.gbest_score:
#     #             self.gbest_score = score
#     #             self.gbest_pos = p.position.copy()
#     #
#     #     # 更新速度和位置（端点固定）
#     #     vmax = 2.0  # 每次迭代 waypoint 最大移动幅度（非常关键，建议 1~3）
#     #     for p in self.particles:
#     #         r1 = np.random.rand()
#     #         r2 = np.random.rand()
#     #         p.velocity = (inertia_w * p.velocity +
#     #                       self.c1 * r1 * (p.best_position - p.position) +
#     #                       self.c2 * r2 * (self.gbest_pos - p.position))
#     #
#     #         # ——(1) 速度限幅：防止 waypoint 巨幅跳跃
#     #         p.velocity = np.clip(p.velocity, -vmax, vmax)
#     #
#     #         p.velocity[0] = 0
#     #         p.velocity[-1] = 0
#     #
#     #         p.position = p.position + p.velocity
#     #
#     #         # clip + 固定端点
#     #         p.position[:, 0] = np.clip(p.position[:, 0], self.bounds[0][0], self.bounds[0][1])
#     #         p.position[:, 1] = np.clip(p.position[:, 1], self.bounds[1][0], self.bounds[1][1])
#     #         p.position[:, 2] = np.clip(p.position[:, 2], self.bounds[2][0], self.bounds[2][1])
#     #         p.position[0] = self.start
#     #         p.position[-1] = self.goal
#     #
#     #         # ——(2) 轻微“拉普拉斯平滑”中间点（防止折返交叉，保持顺序）
#     #         # 只对内部点做一轮小平滑，不改变端点
#     #         lam = 0.2
#     #         mid = p.position[1:-1].copy()
#     #         p.position[1:-1] = (1 - lam) * mid + lam * 0.5 * (p.position[:-2] + p.position[2:])
#     #
#     # def optimize(self, max_iter: int = 150) -> Tuple[np.ndarray, List[OptimizationStats]]:
#     #     self.stats.clear()
#     #     inertia_w = self.w
#     #
#     #     for it in range(max_iter):
#     #         self.step(inertia_w)
#     #         inertia_w *= self.w_damping
#     #
#     #         # 记录统计
#     #         if self.gbest_pos is not None:
#     #             score, L, S, C = self.fitness(self.gbest_pos)
#     #             self.stats.append(OptimizationStats(it, score, L, S, C))
#     #
#     #     return self.gbest_pos, self.stats


#     def step(self, inertia_w: float):
#         # 先评估 & 更新 pbest / gbest
#         for p in self.particles:
#             score, _, _, _ = self.fitness(p.position)
#             if score < p.best_score:
#                 p.best_score = score
#                 p.best_position = p.position.copy()
#             if score < self.gbest_score:
#                 self.gbest_score = score
#                 self.gbest_pos = p.position.copy()

#         # 更新速度和位置（端点固定）
#         vmax = 2.0
#         for p in self.particles:
#             r1 = np.random.rand()
#             r2 = np.random.rand()
#             p.velocity = (inertia_w * p.velocity +
#                           self.c1 * r1 * (p.best_position - p.position) +
#                           self.c2 * r2 * (self.gbest_pos - p.position))

#             p.velocity = np.clip(p.velocity, -vmax, vmax)
#             p.velocity[0] = 0
#             p.velocity[-1] = 0

#             p.position = p.position + p.velocity

#             p.position[:, 0] = np.clip(p.position[:, 0], self.bounds[0][0], self.bounds[0][1])
#             p.position[:, 1] = np.clip(p.position[:, 1], self.bounds[1][0], self.bounds[1][1])
#             p.position[:, 2] = np.clip(p.position[:, 2], self.bounds[2][0], self.bounds[2][1])
#             p.position[0] = self.start
#             p.position[-1] = self.goal

#             lam = 0.2
#             mid = p.position[1:-1].copy()
#             p.position[1:-1] = (1 - lam) * mid + lam * 0.5 * (p.position[:-2] + p.position[2:])

#     def _compute_diversity(self) -> float:
#         """
#         【修复】使用【位置多样性】替代适应度CV：
#           - 计算所有粒子当前位置与群体质心的平均距离
#           - 再归一化到搜索空间对角线长度，确保 D(t) ∈ [0,1]，数值稳定

#         避免了适应度CV因量纲问题导致 D(t) >> 1 的爆炸问题。
#         """
#         positions = np.array([p.position.flatten() for p in self.particles])  # (N, dim)
#         centroid = positions.mean(axis=0)  # (dim,)
#         distances = np.linalg.norm(positions - centroid, axis=1)  # (N,)
#         mean_dist = distances.mean()

#         # 归一化：除以搜索空间对角线长度
#         diag = np.sqrt(
#             (self.bounds[0][1] - self.bounds[0][0]) ** 2 +
#             (self.bounds[1][1] - self.bounds[1][0]) ** 2 +
#             (self.bounds[2][1] - self.bounds[2][0]) ** 2
#         ) * np.sqrt(len(self.particles[0].position))  # 考虑waypoint数量维度

#         D = mean_dist / (diag + 1e-8)
#         return float(np.clip(D, 0.0, 1.0))  # 严格保证在 [0, 1]

#     def _compute_dynamic_inertia(self, it: int, max_iter: int) -> float:
#         """
#         双维度动态惯性权重（修复版）：
#           D(t) = 位置多样性（归一化到[0,1]，数值稳定）
#           r(t) = t / MaxIter
#           w(t) = w_min + (w_max - w_min) * (λ*(1-r(t)) + (1-λ)*clip(D(t),0,1))

#         修复要点：
#           1. D(t) 改用位置多样性，避免适应度CV爆炸
#           2. 对 D(t) 做指数移动平均（EMA），消除逐帧抖动
#           3. λ=0.7，时间衰减为主，多样性为辅
#           4. w范围收窄为 [0.4, 0.85]，防止过大惯性
#         """
#         w_min = getattr(self, 'w_min', 0.4)
#         w_max = getattr(self, 'w_max', 0.85)  # ← 收窄上界（原0.9）
#         lam = getattr(self, 'w_lambda', 0.7)  # ← 时间项权重提高（原0.5）
#         ema_a = getattr(self, 'w_ema_alpha', 0.3)  # EMA平滑系数，越小越平滑

#         # —— 维度1：时间进度项（线性从1→0）——
#         r_t = it / max(max_iter - 1, 1)

#         # —— 维度2：位置多样性（EMA平滑）——
#         D_raw = self._compute_diversity()

#         # 指数移动平均：平滑历史，防止权重抖动
#         if not hasattr(self, '_D_ema'):
#             self._D_ema = D_raw  # 第一次直接赋值
#         else:
#             self._D_ema = ema_a * D_raw + (1 - ema_a) * self._D_ema

#         D_t = float(np.clip(self._D_ema, 0.0, 1.0))

#         # —— 融合 ——
#         blend = lam * (1.0 - r_t) + (1.0 - lam) * D_t
#         w_t = w_min + (w_max - w_min) * blend
#         return float(np.clip(w_t, w_min, w_max))

#     def optimize1(self, max_iter: int = 150) -> Tuple[np.ndarray, List[OptimizationStats]]:
#         self.stats.clear()

#         # 重置EMA状态（支持多次调用optimize）
#         if hasattr(self, '_D_ema'):
#             del self._D_ema

#         self._cooldown_counter = 0
#         self._recent_gbest_scores = []
#         self._mutation_trigger_count = 0
#         self.gbest_pos = None
#         self.gbest_score = float('inf')
#         for p in self.particles:
#             p.best_score = float('inf')

#         for it in range(max_iter):
#             inertia_w = self._compute_dynamic_inertia(it, max_iter)
#             self.step(inertia_w)

#             if self.gbest_pos is not None:
#                 score, L, S, C = self.fitness(self.gbest_pos)
#                 self.stats.append(OptimizationStats(it, score, L, S, C))

#         return self.gbest_pos, self.stats

