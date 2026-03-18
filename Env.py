import numpy as np
import math
import random

random.seed(1)

class Env:
    def __init__(self):
        # ====== 3D 边界 ======
        self.x_min, self.x_max = 0, 100
        self.y_min, self.y_max = 0, 100
        self.z_min, self.z_max = 0, 100

        # 起点终点（你可改成任意）
        self.start = (0, 0, 0)
        self.goal  = (90, 100, 100)

        self.x, self.y, self.z = self.start
        self.target_x, self.target_y, self.target_z = self.goal

        # ====== 26动作：towards = [(dx,dy,dz), ...] ======
        self.towards = []
        self.actions = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    self.towards.append([dx, dy, dz])
                    self.actions.append(f"move({dx},{dy},{dz})")
        self.action_dim = len(self.towards)  # 26

        # 轨迹记录，用来绘制轨迹
        self.x_g, self.y_g, self.z_g = [], [], []
        self.best_x, self.best_y, self.best_z = [], [], []

        #====== 柱状体障碍：示例（你按图自行改） ======
        self.cylinders = [
            {"cx": 20, "cy": 30, "r": 10, "z_min": 0, "z_max": 90},
            {"cx": 50, "cy": 60, "r": 15, "z_min": 0, "z_max": 80},
            {"cx": 85, "cy": 50, "r": 8,  "z_min": 0, "z_max": 60},
            {"cx": 35, "cy": 20, "r": 7,  "z_min": 0, "z_max": 40},
            {"cx": 70, "cy": 70, "r": 10, "z_min": 0, "z_max": 80},
        ]

        # reward 参数（沿用你原来结构）路径奖励：距离减少、补偿惩罚、碰撞惩罚
        self.alpha = 1.0
        self.collision_penalty = -10.0
        self.step_penalty = -1.0

        # 势场参数（给 compute_label 用），用来指导DQN
        self.w_goal = 1.0      # 吸引项权重
        self.w_obs  = 200.0    # 斥力项权重（可调）
        self.obs_influence = 20.0  # 障碍影响半径（可调）


    def distance3(self, x1, y1, z1, x2, y2, z2):
        "计算距离"
        return math.sqrt((x1-x2)**2 + (y1-y2)**2 + (z1-z2)**2)

    def in_bounds(self, x, y, z):
        "边界检测"
        return (self.x_min <= x <= self.x_max and
                self.y_min <= y <= self.y_max and
                self.z_min <= z <= self.z_max)

    def if_in_obs(self, x, y, z):
        # 越界也算碰撞，碰撞检测
        if not self.in_bounds(x, y, z):
            return True
        for c in self.cylinders:
            dx = x - c["cx"]
            dy = y - c["cy"]
            if dx*dx + dy*dy <= c["r"]*c["r"]:
                if c["z_min"] <= z <= c["z_max"]:
                    return True
        return False

    def compute_angel(self, a0, a1):
        # 3D 余弦相似度：towards[a] 是 (dx,dy,dz)
        v0 = self.towards[a0]
        v1 = self.towards[a1]
        dot = v0[0]*v1[0] + v0[1]*v1[1] + v0[2]*v1[2]
        n0 = math.sqrt(v0[0]**2 + v0[1]**2 + v0[2]**2)
        n1 = math.sqrt(v1[0]**2 + v1[1]**2 + v1[2]**2)
        return dot / (n0*n1 + 1e-9)

    # =========================
    # 动态势场（不预计算 3D 表）
    # =========================
    def potential(self, x, y, z):
        # 吸引项：到目标距离
        d_goal = self.distance3(x, y, z, self.target_x, self.target_y, self.target_z)
        U_goal = self.w_goal * d_goal

        # 斥力项：离障碍越近越大（在 influence 半径内生效）
        U_obs = 0.0
        for c in self.cylinders:
            # 计算点到柱体轴线的水平距离
            dx = x - c["cx"]
            dy = y - c["cy"]
            d_xy = math.sqrt(dx*dx + dy*dy) - c["r"]

            # 若在柱高度范围附近才考虑斥力（简单版：只要 z 在柱范围内就算）
            if c["z_min"] <= z <= c["z_max"]:
                if d_xy <= 0:
                    return math.inf  # 在柱内部，势能无穷
                if d_xy < self.obs_influence:
                    # 常见 APF 形式：w*(1/d - 1/R)^2
                    U_obs += self.w_obs * (1.0/d_xy - 1.0/self.obs_influence)**2

        return U_goal + U_obs

    def compute_label(self, state):
        """
        类似你 2D 的 compute_label：在邻域动作中选势场最小的那个作为“引导动作”
        给DQN的监督信号
        """
        x, y, z = state
        best_a = 0
        best_U = math.inf
        for a, (dx, dy, dz) in enumerate(self.towards):
            nx, ny, nz = x + dx, y + dy, z + dz
            if self.if_in_obs(nx, ny, nz):
                continue
            U = self.potential(nx, ny, nz)
            if U < best_U:
                best_U = U
                best_a = a
        return best_a

    # =========================
    # 环境交互
    # =========================
    def _step(self, action):
        dx, dy, dz = self.towards[action]
        self.x += dx
        self.y += dy
        self.z += dz

    def reset(self):
        self.x, self.y, self.z = self.start
        self.x_g, self.y_g, self.z_g = [self.x], [self.y], [self.z]  # 先记录起点
        return [self.x, self.y, self.z]

    def step(self, action):
        # 当前状态 label（给 B-APFDQN 用）
        label = self.compute_label([self.x, self.y, self.z])

        x0, y0, z0 = self.x, self.y, self.z
        self._step(action)

        # 碰撞：reset + 惩罚
        if self.if_in_obs(self.x, self.y, self.z):
            self.reset()
            reward = self.collision_penalty
            next_label = self.compute_label([self.x, self.y, self.z])
            done = False
            return [self.x, self.y, self.z], reward, done, label, next_label

        # 正常：距离减少量 shaping（沿用你的风格）
        d0 = self.distance3(x0, y0, z0, self.target_x, self.target_y, self.target_z)
        d1 = self.distance3(self.x, self.y, self.z, self.target_x, self.target_y, self.target_z)
        reward = self.alpha * (d0 - d1) + self.step_penalty

        # 记录 step 后的位置（你之前 2D 版本少记录最后点导致画不到终点）
        self.x_g.append(self.x)
        self.y_g.append(self.y)
        self.z_g.append(self.z)

        done = (self.x, self.y, self.z) == (self.target_x, self.target_y, self.target_z)
        next_label = self.compute_label([self.x, self.y, self.z])
        return [self.x, self.y, self.z], reward, done, label, next_label
