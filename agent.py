#!/usr/bin/env python
# coding=utf-8
"""
DQN 智能体：ε-贪心探索、混合回放更新与 PSO 导引元数据。

功能概述
--------
- 封装策略网络 / 目标网络、优化器与 ``ReplayBuffer``，实现带 PER 权重的批量 TD 学习。
- 根据 ``Config.use_fusion_net`` 与 PSO 特征维选择 ``DuelingWithFusion`` 或退化结构。
- ``action_selection`` 在训练早期后可按 ``guidance_on`` 与风险条件混合 PSO 离散标签。

实现说明
--------
- ``update_net``：按 ``pso_batch_fraction`` 等从回放池混合采样 RL 与示范转移，支持 IS beta、
  软目标更新系数来自 ``Config``。
- 依赖 ``pso_features.compute_label_from_path`` 在需要时从当前位置推断沿 PSO 的离散动作。

相关模块：``memory``、``model``、``pso_features``。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
import math
import numpy as np
from memory import ReplayBuffer
from model import DuelingWithFusion, QWithFusion, MLP, Dueling
from pso_features import compute_label_from_path

torch.manual_seed(0)


class DQN:
    def __init__(self, state_dim, action_dim, cfg):
        self.action_dim = action_dim
        self.state_dim = int(state_dim)
        self.device = cfg.device
        self.gamma = cfg.gamma
        self.batch_size = cfg.batch_size
        self.cfg = cfg

        pso_fd = int(getattr(cfg, "pso_feature_dim", 0))
        # [Rec 3] 单通道模式：use_pso_state=False 时不使用融合网络，改用纯 Dueling
        use_pso_state = bool(getattr(cfg, "use_pso_state", True))
        use_fusion = (bool(getattr(cfg, "use_fusion_net", False))
                      and pso_fd > 0
                      and use_pso_state)

        # use_pso_state=True  → DuelingWithFusion(state_dim=11)：PSO 特征条件残差修正
        # use_pso_state=False → Dueling(state_dim=3)：纯 xyz 输入，零 PSO 依赖
        if use_fusion:
            self.policy_net = DuelingWithFusion(
                state_dim, action_dim, cfg.hidden_dim, pso_feat_dim=pso_fd
            ).to(self.device)
            self.target_net = DuelingWithFusion(
                state_dim, action_dim, cfg.hidden_dim, pso_feat_dim=pso_fd
            ).to(self.device)
        else:
            self.policy_net = Dueling(state_dim, action_dim, hidden_dim=cfg.hidden_dim).to(
                self.device
            )
            self.target_net = Dueling(state_dim, action_dim, hidden_dim=cfg.hidden_dim).to(
                self.device
            )

        # 初始时两网络参数相同
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg.lr)

        # 余弦退火调度：T_max 取训练总 episode 数，eta_min 下界由 lr_min_factor 控制
        # lr_min_factor=0.20 → eta_min=6e-5，保留 late 阶段更新能力，防止负 TD 误差缓降 Q 值
        _T_max = int(getattr(cfg, "train_eps", 2000))
        _lr_min = float(cfg.lr) * float(getattr(cfg, "lr_min_factor", 0.05))
        self.lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=_T_max, eta_min=_lr_min
        )

        self.memory = ReplayBuffer(cfg.memory_capacity)
        if hasattr(self.memory, "set_priority_blend"):
            self.memory.set_priority_blend(
                rho=float(getattr(cfg, "per_priority_rho", 0.35)),
                eps=float(getattr(cfg, "per_priority_eps", 1e-3)),
            )
        self.frame_idx = 0
        self._ep_q_vals: list = []

        self.alpha = 0.9
        self.beta = 0.5

        # P0: 软目标更新衰减系数，τ ∈ (0,1)，越小越保守
        self.soft_update_tau = float(getattr(cfg, "soft_update_tau", 0.005))

        # P3: 梯度裁剪阈值
        self.grad_clip = float(getattr(cfg, "grad_clip", 10.0))

        self.epsilon = lambda frame_idx: cfg.epsilon_end + (
            cfg.epsilon_start - cfg.epsilon_end
        ) * math.exp(-1.0 * frame_idx / cfg.epsilon_decay)
        self.last_action_meta = {}

    #软目标更新，目标网络参数更新为策略网络参数的tau倍
    def soft_update_target(self, tau: float = None):
        """
        θ_target ← τ·θ_policy + (1-τ)·θ_target
        每个 episode 末调用一次（取代原先硬复制）。
        τ 默认取 self.soft_update_tau；可外部传入覆盖。
        """
        tau = tau if tau is not None else self.soft_update_tau
        with torch.no_grad():
            for tp, pp in zip(self.target_net.parameters(),
                               self.policy_net.parameters()):
                tp.data.mul_(1.0 - tau).add_(tau * pp.data)

    #合法动作工具，返回从当前状态出发所有不碰撞的动作索引。
    def _valid_actions(self, env, state_linear):
        """
        返回从当前状态出发所有不碰撞且不会飞越目标的动作索引。

        近目标限速（防止"飞越再折返"）：
        - scale-5 对角线最大步长 ≈ 8.66 → dist < 9.0 时禁用 scale-5
        - scale-3 对角线最大步长 ≈ 5.20 → dist < 5.2 时禁用 scale-3，只用 scale-1
        目标检测为精确整数匹配，大步长在近距离极易飞越，造成可视化中的折返圆圈。
        """
        x = float(state_linear[0])
        y = float(state_linear[1])
        z = float(state_linear[2])
        valid = [a for a in range(env.action_dim)
                 if not env.if_action_collides(x, y, z, a)]

        # 近目标限速：根据剩余距离限制可用动作的最大步长尺度
        # 阈值 5.0/8.0：比旧 8.0/14.0 更宽松，避免离目标尚远时就过早限制大步长
        # 精确落点只在 5 单位内需要；scale-3 禁用阈值降到 8（对角线 scale-3 最大步长≈5.2）
        if hasattr(env, "target_x") and hasattr(env, "action_scales"):
            _dist_goal = math.sqrt(
                (x - float(env.target_x)) ** 2 +
                (y - float(env.target_y)) ** 2 +
                (z - float(env.target_z)) ** 2
            )
            if _dist_goal < 5.0:
                _scale_cap = 1   # 5 单位内只用 scale-1 精准落点
            elif _dist_goal < 8.0:
                _scale_cap = 3   # 8 单位内禁用 scale-5
            else:
                _scale_cap = 99  # 全部可用
            _restricted = [a for a in valid if env.action_scales[a] <= _scale_cap]
            if _restricted:
                valid = _restricted

        return valid if valid else list(range(env.action_dim))

    def _apply_action_smooth_bias(self, env, q: torch.Tensor, valid_actions):
        """
        在动作打分上加入轻量平滑偏置，降低“方向突变 + 尺度突变”概率。
        只在贪心/近贪心选择时生效，不影响 replay target 计算。
        """
        prev_a = getattr(env, "prev_action_idx", None)
        if prev_a is None:
            masked_q = torch.full_like(q, -1e9)
            masked_q[valid_actions] = q[valid_actions]
            return masked_q

        dir_w = float(getattr(self.cfg, "action_smooth_bias", 0.0))
        scale_w = float(getattr(self.cfg, "scale_switch_penalty", 0.0))
        masked_q = torch.full_like(q, -1e9)
        for a in valid_actions:
            cos_turn = float(env.compute_angel(int(prev_a), int(a)))
            dir_pen = 0.5 * (1.0 - cos_turn)  # [0,1]，越反向惩罚越大
            prev_scale = int(env.action_scales[int(prev_a)])
            cur_scale = int(env.action_scales[int(a)])
            scale_pen = float(abs(cur_scale - prev_scale))
            bias = dir_w * dir_pen + scale_w * scale_pen
            masked_q[a] = q[a] - bias
        return masked_q

    @staticmethod
    def _legal_action_mask_batch_numpy(env, xyz_np):
        """
        向量化批量合法动作掩码（多尺度版本）。
        xyz_np : (B, 3)；返回 (B, action_dim) bool，True 表示合法。

        对每个 scale，检查路径上 k=1..scale 的所有中间点。
        外层按 scale 分组处理，内层按步数 k 做全矩阵 broadcast。
        """
        B = xyz_np.shape[0]
        if B == 0:
            return np.zeros((0, env.action_dim), dtype=bool)

        n_dirs = env.n_base_dirs   # 26
        scales = env.SCALES        # [1, 3, 5]
        A = env.action_dim         # 78

        x = xyz_np[:, 0:1].astype(np.float32, copy=False)  # (B,1)
        y = xyz_np[:, 1:2].astype(np.float32, copy=False)
        z = xyz_np[:, 2:3].astype(np.float32, copy=False)

        # 单位方向向量（前 n_dirs 条，各 scale 共享）
        dx_u = np.array([env.towards_unit[d][0] for d in range(n_dirs)], dtype=np.float32)
        dy_u = np.array([env.towards_unit[d][1] for d in range(n_dirs)], dtype=np.float32)
        dz_u = np.array([env.towards_unit[d][2] for d in range(n_dirs)], dtype=np.float32)

        legal = np.ones((B, A), dtype=bool)

        for s_idx, scale in enumerate(scales):
            col_start = s_idx * n_dirs

            for k in range(1, scale + 1):
                nx = x + k * dx_u   # (B, n_dirs)
                ny = y + k * dy_u
                nz = z + k * dz_u

                # 边界检查
                step_ok = (
                    (nx >= env.x_min) & (nx <= env.x_max)
                    & (ny >= env.y_min) & (ny <= env.y_max)
                    & (nz >= env.z_min) & (nz <= env.z_max)
                )
                # 柱状体检查
                for c in env.cylinders:
                    cx, cy, r = float(c["cx"]), float(c["cy"]), float(c["r"])
                    z0, z1   = float(c["z_min"]), float(c["z_max"])
                    ddx, ddy = nx - cx, ny - cy
                    in_cyl   = (ddx * ddx + ddy * ddy <= r * r) & (nz >= z0) & (nz <= z1)
                    step_ok &= ~in_cyl

                legal[:, col_start:col_start + n_dirs] &= step_ok

        # 回退：若某状态无任何合法动作，开放全部
        no_legal = ~np.any(legal, axis=1)
        if np.any(no_legal):
            legal = legal.copy()
            legal[no_legal, :] = True
        return legal

    # ------------------------------------------------------------------ #
    # 动作选择                                                             #
    # ------------------------------------------------------------------ #
    def greedy_action(self, state_linear, env):
        """评估时贪心动作（带非法动作屏蔽）。"""
        with torch.no_grad():
            st = torch.tensor([state_linear], device=self.device, dtype=torch.float32)
            q_value, _ = self.policy_net(st)
            q = q_value.squeeze(0)
            valid = self._valid_actions(env, state_linear)
            masked_q = self._apply_action_smooth_bias(env, q, valid)
            return int(torch.argmax(masked_q).item())

    def action_selection(self, state_linear, env, use_pso_guidance=False,
                         use_pso_exploration=False):
        """
        ε-greedy + 合法动作 mask + PSO 决策融合（可选）。

        ACOG-DQN 核心架构：PSO/ACO 引导作用于两个分支
          - Greedy 分支（1-ε）：PSO 与 Q-value 比较，选更优者（原有逻辑）
          - 探索分支（ε）：用 PSO 引导替换纯随机（本次新增）
            * use_pso_exploration=True 时，以 guidance_base_prob 概率选 PSO 动作
            * 保留 goal_cutoff 保护，终点附近恢复随机探索（避免末端盘旋）

        state_linear: 增广状态向量（前 3 维为 xyz）。
        """
        self.frame_idx += 1
        valid_actions = self._valid_actions(env, state_linear)
        action = random.choice(valid_actions)
        self.last_action_meta = {
            "used_epsilon_random": True,
            "guidance_considered": False,
            "guidance_applied": False,
            "selected_by": "random",
        }

        if random.random() > self.epsilon(self.frame_idx):
            with torch.no_grad():
                state_linear_tensor = torch.tensor(
                    [state_linear], device=self.device, dtype=torch.float32
                )
                q_value, _ = self.policy_net(state_linear_tensor)
                q = q_value.squeeze(0)
                masked_q = self._apply_action_smooth_bias(env, q, valid_actions)
                a_dqn = int(torch.argmax(masked_q).item())
                action = a_dqn
                self.last_action_meta = {
                    "used_epsilon_random": False,
                    "guidance_considered": False,
                    "guidance_applied": False,
                    "selected_by": "dqn",
                }

                if use_pso_guidance:
                    pso_path = getattr(env, "pso_path", None)
                    xyz = [float(state_linear[0]), float(state_linear[1]),
                           float(state_linear[2])]
                    try:
                        a_pso = compute_label_from_path(env, pso_path, xyz)
                        cos_angle = env.compute_angel(a_dqn, a_pso)
                        self.last_action_meta["guidance_considered"] = True
                        if cos_angle >= math.cos(math.pi / 4):
                            action = a_dqn
                        else:
                            dqn_step = env.towards[a_dqn]
                            pso_step = env.towards[a_pso]
                            dqn_next = (xyz[0] + dqn_step[0], xyz[1] + dqn_step[1],
                                        xyz[2] + dqn_step[2])
                            pso_next = (xyz[0] + pso_step[0], xyz[1] + pso_step[1],
                                        xyz[2] + pso_step[2])
                            dqn_bad = env.if_in_obs(*dqn_next)
                            pso_bad = env.if_in_obs(*pso_next)
                            risk_only = bool(getattr(self.cfg, "guidance_risk_only", False))
                            if dqn_bad and not pso_bad:
                                action = a_pso
                            elif (not dqn_bad) and pso_bad:
                                action = a_dqn
                            elif risk_only:
                                action = a_dqn
                            elif (not dqn_bad) and (not pso_bad):
                                d_dqn = env.distance3(
                                    dqn_next[0], dqn_next[1], dqn_next[2],
                                    env.target_x, env.target_y, env.target_z
                                )
                                d_pso = env.distance3(
                                    pso_next[0], pso_next[1], pso_next[2],
                                    env.target_x, env.target_y, env.target_z
                                )
                                action = a_dqn if d_dqn <= d_pso + 0.15 else a_pso
                            else:
                                action = a_dqn
                        if int(action) == int(a_pso):
                            self.last_action_meta["guidance_applied"] = True
                            self.last_action_meta["selected_by"] = "pso"
                    except (ValueError, TypeError, IndexError, ArithmeticError):
                        action = a_dqn
                else:
                    action = a_dqn

        # ── ACOG-DQN 核心：PSO 引导探索分支（exploration branch） ────────────
        # 当前步骤仍处于 epsilon 随机探索时（not greedy），以 guidance_base_prob
        # 概率用 PSO 引导动作代替纯随机——对应 ACOG-DQN "ACO guides ε-branch" 设计。
        # 结果：训练前期 agent 几乎不再盲目乱走，快速积累到达目标的正向经验。
        if self.last_action_meta.get("used_epsilon_random", False) and use_pso_exploration:
            g_base = float(getattr(self.cfg, "guidance_base_prob", 0.0))
            if g_base > 0.0 and random.random() < g_base:
                _pso_path = getattr(env, "pso_path", None)
                _xyz = [float(state_linear[0]), float(state_linear[1]),
                        float(state_linear[2])]
                try:
                    _a_pso = int(compute_label_from_path(env, _pso_path, _xyz))
                    if _a_pso in valid_actions:
                        action = _a_pso
                        self.last_action_meta.update({
                            "used_epsilon_random": False,
                            "guidance_considered": True,
                            "guidance_applied": True,
                            "selected_by": "pso_explore",
                        })
                except (ValueError, TypeError, IndexError, ArithmeticError):
                    pass  # 保持随机动作

        return action

    # ------------------------------------------------------------------ #
    # 网络更新（P1 IS 权重 + P3 梯度裁剪 + 已有 Double-DQN + 批量掩码）   #
    # ------------------------------------------------------------------ #
    def update_net(self, env, is_beta: float = 1.0):
        """
        Double-DQN + Dueling + IS 修正损失 + 梯度裁剪。
        is_beta: PER 重要性采样 beta，从外部按退火计划传入（0.4→1.0）。
        """
        if len(self.memory) < self.batch_size:
            return
        frac = float(getattr(self.cfg, "pso_batch_fraction", 0.0))
        # [Rec 1] 经验筛选：early/middle 阶段只采 top-percentile TD error 样本（ACOG-DQN §2.3.3）
        # apply_stage_schedule 在 late 阶段自动将 td_filter_percentile 置为 1.0（不筛选）
        filter_p = float(getattr(self.cfg, "td_filter_percentile", 1.0))
        use_filter = filter_p < 1.0 and hasattr(self.memory, "sample_filtered")
        if use_filter:
            batch_data = self.memory.sample_filtered(self.batch_size,
                                                      pso_fraction=frac,
                                                      beta=is_beta,
                                                      filter_percentile=filter_p)
        elif frac > 0.0 and hasattr(self.memory, "sample_mixed"):
            batch_data = self.memory.sample_mixed(self.batch_size,
                                                   pso_fraction=frac,
                                                   beta=is_beta)
        else:
            batch_data = self.memory.sample(self.batch_size, beta=is_beta)

        if isinstance(batch_data, dict):
            state_linear_batch      = batch_data["state"]
            action_batch            = batch_data["action"]
            reward_batch            = batch_data["reward"]
            next_state_linear_batch = batch_data["next_state"]
            done_batch              = batch_data["done"]
            batch_indices           = batch_data.get("indices", None)
            is_weights              = batch_data.get("is_weights", None)
        else:
            (state_linear_batch, action_batch, reward_batch,
             next_state_linear_batch, done_batch) = batch_data
            batch_indices = None
            is_weights = None

        state_t      = torch.tensor(state_linear_batch,      device=self.device, dtype=torch.float)
        action_t     = torch.tensor(action_batch,            device=self.device).unsqueeze(1)
        reward_t     = torch.tensor(reward_batch,            device=self.device, dtype=torch.float)
        next_state_t = torch.tensor(next_state_linear_batch, device=self.device, dtype=torch.float)
        done_t       = torch.tensor(np.float32(done_batch),  device=self.device)

        # P1: IS 权重张量
        if is_weights is not None:
            w_t = torch.tensor(is_weights, device=self.device, dtype=torch.float)
        else:
            w_t = torch.ones(len(reward_batch), device=self.device, dtype=torch.float)

        # 当前 Q(s, a)
        q_value, _ = self.policy_net(state_t)
        q_values = q_value.gather(dim=1, index=action_t)
        self._ep_q_vals.append(float(q_values.detach().mean().item()))

        # Double-DQN + 向量化合法动作掩码
        with torch.no_grad():
            next_q_policy, _ = self.policy_net(next_state_t)
            next_q_target, _ = self.target_net(next_state_t)
            xyz_np = next_state_t[:, :3].detach().cpu().numpy()
            legal_mask = self._legal_action_mask_batch_numpy(env, xyz_np)
            legal_t = torch.from_numpy(legal_mask).to(device=self.device, dtype=torch.bool)
            nq = next_q_policy.masked_fill(~legal_t, -1e9)
            next_action_idx = nq.argmax(dim=1, keepdim=True)
            next_q_values = next_q_target.gather(1, next_action_idx).squeeze(1)

        expected_q = reward_t + self.gamma * next_q_values * (1 - done_t)

        # P1: IS 加权 TD 误差（Huber loss 更鲁棒于偶发大误差）
        td_errors = q_values.squeeze(1) - expected_q
        huber = F.smooth_l1_loss(q_values.squeeze(1), expected_q.detach(), reduction="none")
        self.loss = (w_t * huber).mean()

        # 辅助行为克隆损失（保持不变，已有 aux_bc_weight 控制权重）
        aux_w = float(getattr(self.cfg, "aux_bc_weight", 0.0))
        if aux_w > 0.0 and isinstance(batch_data, dict):
            guides = batch_data.get("guide_action", [])
            mask_idx = [i for i, g in enumerate(guides) if g is not None]
            if mask_idx:
                q_all, _ = self.policy_net(state_t)
                idx_t = torch.tensor(mask_idx, device=self.device, dtype=torch.long)
                tgt = torch.tensor(
                    [int(guides[i]) for i in mask_idx],
                    device=self.device, dtype=torch.long,
                )
                self.loss = self.loss + aux_w * F.cross_entropy(
                    q_all.index_select(0, idx_t), tgt
                )

        # 回写优先级（用 TD 误差绝对值）
        with torch.no_grad():
            td_abs = td_errors.abs().detach().cpu().numpy()
            if batch_indices is not None and hasattr(self.memory, "update_priorities"):
                self.memory.update_priorities(batch_indices, td_abs)

        # P3: 梯度裁剪 + 反向传播
        self.optimizer.zero_grad()
        self.loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(),
                                       max_norm=self.grad_clip)
        self.optimizer.step()

    def flush_episode_q(self) -> float:
        """返回本 episode 内所有 update_net 调用的平均 Q 值，并清空缓存。"""
        if not self._ep_q_vals:
            return float("nan")
        v = float(np.mean(self._ep_q_vals))
        self._ep_q_vals.clear()
        return v

    def step_lr_scheduler(self):
        """每个 episode 末调用一次，推进余弦退火学习率。"""
        if hasattr(self, "lr_scheduler"):
            self.lr_scheduler.step()
