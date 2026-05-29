"""
三维圆柱障碍网格世界中的强化学习环境。

功能概述
--------
- 提供多尺度离散移动（``SCALES``）、起终点、柱体障碍与碰撞判定。
- 在 ``step`` 中根据 ``Config``/``Env`` 上的 PSO 相关字段计算势函数 shaping、
  转弯/折返惩罚及步长效率奖励，与 ``fusion_schedule``、``pso_features`` 协同。

实现说明
--------
- 动作空间由 ``SCALES`` 与 ``{-1,0,1}^3`` 方向组合展开为 ``towards`` / ``towards_unit`` 列表。
- 轨迹记录 ``x_g, y_g, z_g`` 等供训练后路径提取与 ``path_metrics.is_discrete_continuous_path`` 校验。

依赖：``numpy``；势函数细节见 ``pso_features.pso_shaping_components``。
"""
import numpy as np
import math
import random

from pso_features import pso_shaping_components

random.seed(1)


class Env:
    # 多尺度步长：scale-1（精细导航）/ scale-3（中程）/ scale-5（远程直线）
    SCALES = [1, 3, 5]

    def __init__(self):
        # ====== 3D 边界 ======
        self.x_min, self.x_max = 0, 100
        self.y_min, self.y_max = 0, 100
        self.z_min, self.z_max = 0, 100

        self.start = (10, 10, 0)
        self.goal  = (88, 90, 90)

        self.x, self.y, self.z = self.start
        self.target_x, self.target_y, self.target_z = self.goal

        # ====== 多尺度动作空间 ======
        # towards[a]      : 实际位移向量 (scale * dx_unit, ...)
        # towards_unit[a] : 单位方向向量 (dx, dy, dz) ∈ {-1,0,1}³
        # action_scales[a]: 该动作的步长尺度
        self.towards       = []
        self.towards_unit  = []
        self.action_scales = []
        self.actions       = []

        _base_dirs = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    _base_dirs.append((dx, dy, dz))

        for s in self.SCALES:
            for (dx, dy, dz) in _base_dirs:
                self.towards.append([dx * s, dy * s, dz * s])
                self.towards_unit.append([dx, dy, dz])
                self.action_scales.append(s)
                self.actions.append(f"move({dx},{dy},{dz})*{s}")

        self.action_dim = len(self.towards)   # 26 × 3 = 78
        self.n_base_dirs = len(_base_dirs)    # 26

        # 轨迹记录
        self.x_g, self.y_g, self.z_g = [], [], []
        self.best_x, self.best_y, self.best_z = [], [], []
        # 动作计数（供外部统计实际 action 调用次数）
        self.action_count = 0

        # ====== 柱状体障碍 ======
        self.cylinders = [
            {"cx": 20, "cy": 30, "r": 10, "z_min": 0, "z_max": 90},
            {"cx": 50, "cy": 60, "r": 15, "z_min": 0, "z_max": 80},
            {"cx": 85, "cy": 50, "r": 8,  "z_min": 0, "z_max": 60},
            {"cx": 35, "cy": 20, "r": 7,  "z_min": 0, "z_max": 40},
            {"cx": 70, "cy": 70, "r": 10, "z_min": 0, "z_max": 80},
        ]

        # reward 参数
        self.alpha            = 1.0
        self.collision_penalty = -100.0
        # 每次 action 调用固定惩罚（不随 scale 变化），天然激励选大步长
        self.step_penalty     = -0.2
        self.goal_reward      = 300.0

        self.w_goal        = 1.0
        self.w_obs         = 200.0
        self.obs_influence = 20.0
        self.last_step_collision = False

        # PSO 路径奖励 shaping
        self.pso_path        = None
        self.lambda_pso      = 0.25
        self.corridor_radius = 5.0
        self.use_pso_reward  = True
        # 轨迹平滑惩罚
        self.turn_penalty_weight = 0.08
        self.reverse_penalty     = 0.12
        self.prev_action_idx     = None

        # RL gamma（由外部同步写入，用于势函数 shaping）
        self._rl_gamma = 0.9

    # ------------------------------------------------------------------ #
    # 基础几何工具                                                         #
    # ------------------------------------------------------------------ #
    def distance3(self, x1, y1, z1, x2, y2, z2):
        return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)

    def in_bounds(self, x, y, z):
        return (self.x_min <= x <= self.x_max and
                self.y_min <= y <= self.y_max and
                self.z_min <= z <= self.z_max)

    def if_in_obs(self, x, y, z):
        if not self.in_bounds(x, y, z):
            return True
        for c in self.cylinders:
            dx = x - c["cx"]
            dy = y - c["cy"]
            if dx * dx + dy * dy <= c["r"] * c["r"]:
                if c["z_min"] <= z <= c["z_max"]:
                    return True
        return False

    def if_action_collides(self, x, y, z, action_idx: int) -> bool:
        """
        检查从 (x,y,z) 执行 action_idx 的整条路径是否碰撞。
        对每个中间整数坐标 k=1..scale 逐一调用 if_in_obs，
        任意一步碰障碍或越界即返回 True。
        """
        unit  = self.towards_unit[action_idx]
        scale = self.action_scales[action_idx]
        for k in range(1, scale + 1):
            if self.if_in_obs(x + k * unit[0], y + k * unit[1], z + k * unit[2]):
                return True
        return False

    def compute_angel(self, a0, a1):
        """两个动作方向的余弦相似度（scale 在分子分母中消去，结果与单位方向一致）。"""
        v0 = self.towards[a0]
        v1 = self.towards[a1]
        dot = v0[0] * v1[0] + v0[1] * v1[1] + v0[2] * v1[2]
        n0  = math.sqrt(v0[0] ** 2 + v0[1] ** 2 + v0[2] ** 2)
        n1  = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
        return dot / (n0 * n1 + 1e-9)

    # ------------------------------------------------------------------ #
    # 环境交互                                                             #
    # ------------------------------------------------------------------ #
    def reset(self):
        self.x, self.y, self.z = self.start
        self.x_g, self.y_g, self.z_g = [self.x], [self.y], [self.z]
        self.last_step_collision = False
        self.prev_action_idx    = None
        self.action_count       = 0
        return [self.x, self.y, self.z]

    def step(self, action: int):
        x0, y0, z0 = self.x, self.y, self.z
        self.last_step_collision = False
        self.action_count += 1

        unit  = self.towards_unit[action]
        scale = self.action_scales[action]

        # 安全起见：逐步检查中间点（正常情况下 legal mask 已过滤）
        for k in range(1, scale + 1):
            xi = x0 + k * unit[0]
            yi = y0 + k * unit[1]
            zi = z0 + k * unit[2]
            if self.if_in_obs(xi, yi, zi):
                # 在第 k 步碰撞：停在碰撞点，结束回合
                self.x, self.y, self.z = xi, yi, zi
                self.last_step_collision = True
                return [self.x, self.y, self.z], self.collision_penalty, True

        # 移动到终点
        dx, dy, dz = self.towards[action]
        self.x = x0 + dx
        self.y = y0 + dy
        self.z = z0 + dz

        # 距离奖励（按实际欧氏距离变化量，自然与 scale 成比例）
        d0 = self.distance3(x0, y0, z0, self.target_x, self.target_y, self.target_z)
        d1 = self.distance3(self.x, self.y, self.z, self.target_x, self.target_y, self.target_z)
        reward = self.alpha * (d0 - d1) + self.step_penalty

        # 方向连续性惩罚（基于方向余弦，scale 消去，仅惩罚转向）
        if self.prev_action_idx is not None:
            cos_turn = float(self.compute_angel(int(self.prev_action_idx), int(action)))
            if cos_turn < 0.0:
                reward -= float(self.reverse_penalty) * abs(cos_turn)
            if cos_turn < 0.5:
                reward -= float(self.turn_penalty_weight) * (0.5 - cos_turn)

        # PSO 势函数奖励 shaping
        if (self.use_pso_reward and self.lambda_pso > 0.0
                and self.pso_path is not None and len(self.pso_path) >= 2):
            rc, rp, ra, _ = pso_shaping_components(
                self, self.pso_path,
                x0, y0, z0,
                float(self.x), float(self.y), float(self.z),
                int(action), float(self.corridor_radius),
                gamma=float(self._rl_gamma),
            )
            reward += float(self.lambda_pso) * (rc + ra)

        # 步数效率奖励：鼓励选用大步长动作（scale-3 给 2×bonus，scale-5 给 4×bonus）
        _bonus = float(getattr(self, "_step_efficiency_bonus", 0.05))
        _scale = self.action_scales[action]
        if _scale > 1:
            reward += _bonus * (_scale - 1)

        # 记录轨迹（仅记录每次 action 的落点，保持 n_waypoints == n_actions）
        self.x_g.append(self.x)
        self.y_g.append(self.y)
        self.z_g.append(self.z)

        done = (self.x, self.y, self.z) == (self.target_x, self.target_y, self.target_z)
        if done:
            reward += self.goal_reward
        self.prev_action_idx = int(action)
        return [self.x, self.y, self.z], reward, done
