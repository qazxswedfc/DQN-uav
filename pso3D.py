"""
三维路径表示下的粒子群优化（PSO）：连续路径、适应度与迭代统计。

功能概述
--------
- 在若干 waypoint 上优化连续 3D 路径，综合考虑长度、平滑、碰撞（插值采样）及势函数相关项。
- ``optimize`` 返回最优路径与 ``OptimizationStats`` 列表，供主程序可视化、示范质量分档与 DQN 融合。

实现说明
--------
- 粒子位置/速度在边界与起终点约束下更新；适应度越小越优。
- ``path_length_3d`` / ``smoothness_3d`` 等工具函数对 ``(N,3)`` 数组路径定义指标，
  与 ``path_metrics`` 中基于列表的包装互为补充（本模块侧重 PSO 内部数组表示）。

依赖：``numpy``；与 ``Env`` 耦合用于碰撞查询。
"""
import numpy as np
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class OptimizationStats:
    iteration: int
    best_fitness: float
    path_length: float
    smoothness: float
    collision_count: int


def path_length_3d(path: np.ndarray) -> float:
    if len(path) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(path[1:] - path[:-1], axis=1)))


def smoothness_3d(path: np.ndarray) -> float:
    if len(path) < 3:
        return 0.0
    s = 0.0
    for i in range(1, len(path) - 1):
        v1, v2 = path[i] - path[i-1], path[i+1] - path[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        s += float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))
    return s


def interpolate_points_3d(p1, p2, steps=20):
    t = np.linspace(0, 1, steps)[:, None]
    return p1 * (1 - t) + p2 * t


class Particle3D:
    def __init__(self, n_waypoints, bounds, start, goal):
        self.n, self.bounds = n_waypoints, bounds
        t    = np.linspace(0, 1, n_waypoints)[:, None]
        line = start * (1 - t) + goal * t
        noise = np.random.normal(0, np.linalg.norm(goal - start) * 0.05,
                                 size=(n_waypoints, 3))
        pos = line + noise
        pos[0], pos[-1] = start, goal
        for k in range(3):
            pos[:, k] = np.clip(pos[:, k], bounds[k][0], bounds[k][1])
        self.position      = pos
        self.velocity      = np.random.uniform(-0.5, 0.5, size=(n_waypoints, 3))
        self.velocity[0]   = self.velocity[-1] = 0
        self.best_position = pos.copy()
        self.best_score    = float('inf')


class PSO3D:
    def __init__(self, env, num_particles=40, n_waypoints: Optional[int] = 60,
                 w=0.8, w_damping=0.995, c1=1.5, c2=1.5,
                 collision_weight=1000.0, smooth_weight=5.0):
        self.env           = env
        self.num_particles = num_particles
        self.start  = np.array(env.start, dtype=float)
        self.goal   = np.array(env.goal,  dtype=float)

        # waypoint 数量：固定维度优化更稳定；若传 None 则按起终点距离自适应估计
        if n_waypoints is None:
            straight_dist = float(np.linalg.norm(self.goal - self.start))
            # 经验值：距离越长用更多点，但上限不要太高，否则搜索维度爆炸、路径易抖
            n_waypoints = int(np.clip(round(straight_dist * 0.35), 20, 80))
        self.n_waypoints = int(n_waypoints)
        self.bounds = ((env.x_min, env.x_max),
                       (env.y_min, env.y_max),
                       (env.z_min, env.z_max))
        self.w, self.w_damping = w, w_damping
        self.c1, self.c2       = c1, c2
        self.collision_weight  = collision_weight
        self.smooth_weight     = smooth_weight

        # 避障安全距离：用于让路径与柱体保持“可见间隙”，减少擦边/穿模观感
        self.obs_clearance      = 1.0

        # 动态惯性权重参数
        self.w_min, self.w_max = 0.4, 0.85
        self.w_lambda          = 0.7
        self.w_ema_alpha       = 0.3

        # ── 变异参数（彻底修正）────────────────────────────────
        # 不再用绝对阈值，改用【相对变化率】判断收敛
        # cond1: 连续K代gbest改进幅度 < rel_tol（相对停滞）
        self.mutation_rel_tol        = 5e-3   # 相对改进阈值
        self.mutation_stagnation_K   = 15     # 停滞代数
        self.mutation_poor_ratio     = 0.30
        self.mutation_elite_ratio    = 0.05
        self.mutation_vel_scale      = 0.5    # 速度噪声强度
        self.mutation_reset_prob     = 0.15   # 位置重置概率
        self.mutation_cooldown       = 20     # 触发后冷却代数
        # ──────────────────────────────────────────────────────

        self.particles   = [Particle3D(self.n_waypoints, self.bounds, self.start, self.goal)
                            for _ in range(num_particles)]
        self.gbest_pos   = None
        self.gbest_score = float('inf')
        self.stats: List[OptimizationStats] = []

        # 停滞 & 冷却状态
        self._stagnation_counter = 0
        self._prev_gbest_score   = float('inf')
        self._cooldown_counter   = 0
        # 记录最近K代的gbest分数，用于相对改进判断
        self._recent_gbest_scores: List[float] = []

        # 调试统计
        self._mutation_trigger_count = 0

    # ─────────────────────────────────────────────────────────────
    # 输出路径后处理：碰撞约束的 shortcut 简化（得到可变长度路径）
    # ─────────────────────────────────────────────────────────────
    def _segment_collision_free(self, p1: np.ndarray, p2: np.ndarray) -> bool:
        dist = float(np.linalg.norm(p2 - p1))
        steps = int(max(15, dist * 3))
        for p in interpolate_points_3d(p1, p2, steps):
            if self._if_in_obs_with_clearance(float(p[0]), float(p[1]), float(p[2])):
                return False
        return True

    def simplify_path(self, path: np.ndarray) -> np.ndarray:
        """将 PSO 输出路径简化为更少的 waypoint（保持无碰撞约束）。

        采用贪心 shortcut：从当前点尽可能跳到最远的可直连点。
        这会自动移除冗余点，实现“步数不固定”。
        """
        if path is None or len(path) < 3:
            return path

        pts = np.array(path, dtype=float)
        pts[0] = self.start
        pts[-1] = self.goal

        kept = [0]
        i = 0
        n = len(pts)
        while i < n - 1:
            # 从后往前找最远可连接点
            j = n - 1
            found = False
            while j > i + 1:
                if self._segment_collision_free(pts[i], pts[j]):
                    kept.append(j)
                    i = j
                    found = True
                    break
                j -= 1
            if not found:
                # 退化：至少保留下一个点
                kept.append(i + 1)
                i = i + 1

        kept = sorted(set(kept))
        simplified = pts[kept]
        simplified[0] = self.start
        simplified[-1] = self.goal
        return simplified

    # ─────────────────────────────────────────────────────────────
    # 适应度
    # ───────────────────────────────────────────────────��─────────
    def _if_in_obs_with_clearance(self, x: float, y: float, z: float) -> bool:
        # 复用 env 的边界语义（越界也算碰撞）
        if not self.env.in_bounds(x, y, z):
            return True
        c2 = float(self.obs_clearance) ** 2
        for c in self.env.cylinders:
            dx = x - float(c["cx"])
            dy = y - float(c["cy"])
            r = float(c["r"])
            rr = (r + float(self.obs_clearance))
            if dx * dx + dy * dy <= rr * rr:
                if float(c["z_min"]) <= z <= float(c["z_max"]):
                    return True
        return False

    def _push_waypoints_out_of_cylinders(self, path: np.ndarray) -> None:
        if path is None or len(path) < 3:
            return

        # 只推中间点，避免破坏起终点
        for i in range(1, len(path) - 1):
            x, y, z = float(path[i, 0]), float(path[i, 1]), float(path[i, 2])
            for c in self.env.cylinders:
                z0, z1 = float(c["z_min"]), float(c["z_max"])
                if not (z0 <= z <= z1):
                    continue
                cx, cy, r = float(c["cx"]), float(c["cy"]), float(c["r"])
                dx = x - cx
                dy = y - cy
                dist = float(np.hypot(dx, dy))
                min_dist = r + float(self.obs_clearance)
                if dist < min_dist:
                    # 若恰好在中心附近，随机一个方向推出去
                    if dist < 1e-6:
                        ang = float(np.random.uniform(0, 2 * np.pi))
                        dx = math.cos(ang)
                        dy = math.sin(ang)
                        dist = 1.0
                    scale = (min_dist + 1e-3) / dist
                    x = cx + dx * scale
                    y = cy + dy * scale
                    path[i, 0] = x
                    path[i, 1] = y

    def fitness(self, path: np.ndarray) -> Tuple[float, float, float, int]:
        L = path_length_3d(path)
        S = smoothness_3d(path)
        C = 0
        for i in range(len(path) - 1):
            steps = int(max(15, np.linalg.norm(path[i+1] - path[i]) * 3))
            for p in interpolate_points_3d(path[i], path[i+1], steps):
                if self._if_in_obs_with_clearance(float(p[0]), float(p[1]), float(p[2])):
                    C += 1
        seg             = np.linalg.norm(path[1:] - path[:-1], axis=1)
        stretch_penalty = float(np.sum(np.maximum(0.0, seg - 6.0)))
        start_err = float(np.linalg.norm(path[0]  - self.start))
        goal_err  = float(np.linalg.norm(path[-1] - self.goal))
        score = (L
                 + self.smooth_weight * S
                 + 100.0  * stretch_penalty
                 + 1000.0 * (start_err + goal_err)
                 + (1e6 if C > 0 else 0.0)
                 + self.collision_weight * C)
        return score, L, S, C

    # ─────────────────────────────────────────────────────────────
    # 动态惯性权重
    # ─────────────────────────────────────────────────────────────
    def _compute_diversity(self) -> float:
        positions = np.array([p.position.flatten() for p in self.particles])
        centroid  = positions.mean(axis=0)
        mean_dist = np.linalg.norm(positions - centroid, axis=1).mean()
        diag = np.sqrt(sum((self.bounds[k][1]-self.bounds[k][0])**2 for k in range(3))
                       ) * np.sqrt(self.n_waypoints)
        return float(np.clip(mean_dist / (diag + 1e-8), 0.0, 1.0))

    def _compute_dynamic_inertia(self, it: int, max_iter: int) -> float:
        r_t   = it / max(max_iter - 1, 1)
        D_raw = self._compute_diversity()
        if not hasattr(self, '_D_ema'):
            self._D_ema = D_raw
        else:
            self._D_ema = self.w_ema_alpha*D_raw + (1-self.w_ema_alpha)*self._D_ema
        blend = self.w_lambda*(1-r_t) + (1-self.w_lambda)*float(self._D_ema)
        return float(np.clip(self.w_min + (self.w_max-self.w_min)*blend,
                             self.w_min, self.w_max))

    # ─────────────────────────────────────────────────────────────
    # 可行性修复
    # ─────────────────────────────────────────────────────────────
    def _feasibility_repair(self, p: Particle3D) -> None:
        for k in range(3):
            p.position[:, k] = np.clip(p.position[:, k],
                                       self.bounds[k][0], self.bounds[k][1])
        p.position[0]  = self.start
        p.position[-1] = self.goal
        p.velocity[0]  = p.velocity[-1] = 0
        # 避障修复：把落在/贴近柱体内的点推出去
        self._push_waypoints_out_of_cylinders(p.position)

        # 适度拉普拉斯平滑消除尖刺（随后再次做避障推离，避免平滑把点拉回柱体）
        for _ in range(5):
            mid = p.position[1:-1].copy()
            p.position[1:-1] = (0.7*mid
                                + 0.3*0.5*(p.position[:-2]+p.position[2:]))
            self._push_waypoints_out_of_cylinders(p.position)
        p.position[0]  = self.start
        p.position[-1] = self.goal

    # ─────────────────────────────────────────────────────────────
    # ★ 变异：改用相对停滞判断（彻底修复触发问题）
    # ─────────────────────────────────────────────────────────────
    def _maybe_mutate(self) -> None:
        """
        触发条件改为【纯停滞判断】，完全抛弃绝对 sigma_F 阈值：
          - 记录最近 K 代 gbest 分数
          - 计算相对改进量：(max-min)/max
          - 若相对改进 < rel_tol，则认定停滞 → 触发变异
        这样无论适应度量级多大，判断都是相对的、自适应的。
        """
        # 冷却期
        if self._cooldown_counter > 0:
            self._cooldown_counter -= 1
            return

        K = self.mutation_stagnation_K

        # 历史记录不足，不触发
        if len(self._recent_gbest_scores) < K:
            return

        # ── Step-1：相对停滞判断 ─────────────────────────────────
        recent  = np.array(self._recent_gbest_scores[-K:])
        best_K  = recent.min()
        worst_K = recent.max()
        # 相对改进量 = (最坏 - 最好) / |最坏|
        rel_improvement = (worst_K - best_K) / (abs(worst_K) + 1e-8)
        cond_stagnated  = rel_improvement < self.mutation_rel_tol

        if not cond_stagnated:
            return

        # ── Step-2：确定变异对象 ─────────────────────────────────
        scores     = np.array([p.best_score for p in self.particles])
        sorted_idx = np.argsort(scores)                    # 升序
        n_poor     = max(1, int(self.num_particles * self.mutation_poor_ratio))
        poor_idx   = sorted_idx[-n_poor:]                  # 最差粒子

        x_r = self.bounds[0][1]-self.bounds[0][0]
        y_r = self.bounds[1][1]-self.bounds[1][0]
        z_r = self.bounds[2][1]-self.bounds[2][0]

        # ── Step-3：变异 ─────────────────────────────────────────
        for idx in poor_idx:
            p = self.particles[idx]

            # 3a. 速度微扰
            noise      = np.random.normal(0, self.mutation_vel_scale,
                                          size=p.velocity.shape)
            p.velocity = np.clip(p.velocity + noise, -2.0, 2.0)

            # 3b. 小概率位置重置（靠近 gbest + 随机偏移，比纯随机更有效）
            if np.random.rand() < self.mutation_reset_prob:
                # 以 gbest 为基础叠加小扰动，而非纯随机骨干线
                # 这样重置后的粒子仍在较好解的邻域探索
                gbest_noise = np.stack([
                    np.random.uniform(-0.08*x_r, 0.08*x_r, self.n_waypoints),
                    np.random.uniform(-0.08*y_r, 0.08*y_r, self.n_waypoints),
                    np.random.uniform(-0.08*z_r, 0.08*z_r, self.n_waypoints),
                ], axis=1)
                p.position = self.gbest_pos.copy() + gbest_noise
                p.velocity = np.random.uniform(-0.3, 0.3, size=p.velocity.shape)

        # ── Step-4��可行性修复 + pbest 更新 ─────────────────────
            self._feasibility_repair(p)

            # ★ 变异后立即评估并更新 pbest（核心修复）
            new_score, _, _, _ = self.fitness(p.position)
            if new_score < p.best_score:
                p.best_score    = new_score
                p.best_position = p.position.copy()
            # ★ 同步检查是否更新 gbest
            if new_score < self.gbest_score:
                self.gbest_score = new_score
                self.gbest_pos   = p.position.copy()

        # 触发后：重置停滞历史 + 启动冷却
        self._recent_gbest_scores.clear()
        self._stagnation_counter = 0
        self._cooldown_counter   = self.mutation_cooldown
        self._mutation_trigger_count += 1

    # ─────────────────────────────────────────────────────────────
    # 单步迭代
    # ─────────────────────────────────────────────────────────────
    def step(self, inertia_w: float) -> None:
        for p in self.particles:
            score, _, _, _ = self.fitness(p.position)
            if score < p.best_score:
                p.best_score    = score
                p.best_position = p.position.copy()
            if score < self.gbest_score:
                self.gbest_score = score
                self.gbest_pos   = p.position.copy()

        # 更新停滞历史
        self._recent_gbest_scores.append(self.gbest_score)
        if len(self._recent_gbest_scores) > self.mutation_stagnation_K * 2:
            self._recent_gbest_scores.pop(0)   # 保持窗口大小

        vmax = 2.0
        for p in self.particles:
            r1, r2 = np.random.rand(), np.random.rand()
            p.velocity = (inertia_w * p.velocity
                          + self.c1*r1*(p.best_position - p.position)
                          + self.c2*r2*(self.gbest_pos   - p.position))
            p.velocity = np.clip(p.velocity, -vmax, vmax)
            p.velocity[0] = p.velocity[-1] = 0

            p.position = p.position + p.velocity
            for k in range(3):
                p.position[:, k] = np.clip(p.position[:, k],
                                           self.bounds[k][0], self.bounds[k][1])
            p.position[0]  = self.start
            p.position[-1] = self.goal

            mid = p.position[1:-1].copy()
            p.position[1:-1] = (0.8*mid
                                + 0.2*0.5*(p.position[:-2]+p.position[2:]))

            # ★ 每代都做一次可行性修复（含避障推离 + 平滑），避免“平滑把路径拉进柱体”
            self._feasibility_repair(p)

        self._maybe_mutate()

    # ─────────────────────────────────────────────────────────────
    # 主优化循环
    # ─────────────────────────────────────────────────────────────
    def optimize(self, max_iter: int, simplify_output: bool = False) -> Tuple[np.ndarray, List[OptimizationStats]]:
        self.stats.clear()
        if hasattr(self, '_D_ema'):
            del self._D_ema
        self._stagnation_counter      = 0
        self._prev_gbest_score        = float('inf')
        self._cooldown_counter        = 0
        self._recent_gbest_scores     = []
        self._mutation_trigger_count  = 0

        for it in range(max_iter):
            inertia_w = self._compute_dynamic_inertia(it, max_iter)
            self.step(inertia_w)

            if self.gbest_pos is not None:
                score, L, S, C = self.fitness(self.gbest_pos)
                self.stats.append(OptimizationStats(it, score, L, S, C))

        # 打印变异触发次数（调试用，确认变异确实工作）
        print(f"[PSO] 变异共触发 {self._mutation_trigger_count} 次 / {max_iter} 代")
        # 返回前再做一次轻量修复，减少擦边并提升平滑
        if self.gbest_pos is not None:
            tmp = self.gbest_pos.copy()
            dummy = Particle3D(self.n_waypoints, self.bounds, self.start, self.goal)
            dummy.position = tmp
            dummy.velocity = np.zeros_like(tmp)
            self._feasibility_repair(dummy)
            self.gbest_pos = dummy.position.copy()

        # 可选输出后处理：shortcut 简化会改变路径点集合，默认关闭以保持与优化统计口径一致。
        if simplify_output and self.gbest_pos is not None:
            self.gbest_pos = self.simplify_path(self.gbest_pos)

        # 统一最终统计口径：用最终返回路径重新计算一次指标，避免“统计路径”和“展示路径”不一致。
        if self.gbest_pos is not None:
            final_score, final_L, final_S, final_C = self.fitness(self.gbest_pos)
            self.gbest_score = final_score
            if self.stats:
                last_it = self.stats[-1].iteration
                self.stats[-1] = OptimizationStats(last_it, final_score, final_L, final_S, final_C)
            else:
                self.stats.append(OptimizationStats(0, final_score, final_L, final_S, final_C))
        return self.gbest_pos, self.stats