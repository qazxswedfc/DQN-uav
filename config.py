#!/usr/bin/env python
# coding=utf-8
"""
全局超参数与计算设备配置。

功能概述
--------
- 集中定义 DQN 与 PSO–DQN 融合相关的学习率、回放容量、探索衰减、三阶段调度默认值、
  PER/软更新/梯度裁剪等训练超参。
- 根据环境变量与硬件可用性选择 PyTorch 设备（CUDA / MPS / CPU）。

实现说明
--------
- ``select_torch_device()``：读取 ``ADWPSO_DEVICE``，否则按 CUDA → MPS → CPU 自动选择。
- ``Config.__init__``：``ADWPSO_BATCH_SIZE`` 可覆盖 batch；``state_dim`` 与 ``pso_feature_dim``
  与 ``pso_features`` 中的常量对齐，保证网络输入维一致。

注意：PSO 与环境 ``step`` 仍在 Python/CPU 侧执行；设备主要加速神经网络前向与批量回放更新。
"""

import os

import torch

from pso_features import FULL_STATE_DIM, PSO_FEATURE_DIM


def select_torch_device() -> torch.device:
    """
    训练网络设备：CUDA（NVIDIA）> MPS（Apple Silicon GPU）> CPU。
    可通过环境变量覆盖：ADWPSO_DEVICE=cuda|mps|cpu|auto（默认 auto）。
    说明：PSO 与 Env 仍在 CPU 上；加速主要来自 DQN 前向/反向与 batch 张量。
    """
    raw = os.environ.get("ADWPSO_DEVICE", "").strip().lower()
    if raw in ("cuda", "gpu"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[ADWPSO_DEVICE] 请求 CUDA 但当前不可用，将尝试自动选择。")
    elif raw == "mps":
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        print("[ADWPSO_DEVICE] 请求 MPS 但当前不可用，使用 CPU。")
        return torch.device("cpu")
    elif raw == "cpu":
        return torch.device("cpu")
    elif raw not in ("", "auto"):
        print(f"[ADWPSO_DEVICE] 未知取值 {raw!r}，使用自动 CUDA>MPS>CPU。")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Config:
    """
    Initializing parameters，强化学习参数配置
    """

    def __init__(self):
        self.gamma = 0.9  # Discount Factor
        self.lr = 3e-4  # Learning rate of neural networks学习率
        self.memory_capacity = 300000  # Capacity of memory replay，内容容量
        self.train_eps = 2000  # 训练的episodes数量（ADWPSO-DQN）
        # Vanilla DQN 基线单独训练轮次（无 PSO 融合，通常需更多 episode）
        _base_eps_env = os.environ.get("ADWPSO_BASE_DQN_TRAIN_EPS", "").strip()
        if _base_eps_env:
            try:
                self.base_dqn_train_eps = max(100, int(_base_eps_env))
            except ValueError:
                print(
                    f"[Config] 忽略无效 ADWPSO_BASE_DQN_TRAIN_EPS={_base_eps_env!r}，"
                    f"使用 base_dqn_train_eps=2000"
                )
                self.base_dqn_train_eps = 2000
        else:
            self.base_dqn_train_eps = 2000
        self.target_update = 10  # Frequency of target network updates 目标更新频率
        self.device = select_torch_device()
        # batch：环境变量 ADWPSO_BATCH_SIZE 优先；否则在 MPS/CUDA 上默认 128 以提高 GPU 吞吐
        _bs_env = os.environ.get("ADWPSO_BATCH_SIZE", "").strip()
        self.batch_size = 64
        if _bs_env:
            try:
                self.batch_size = max(8, min(4096, int(_bs_env)))
            except ValueError:
                print(f"[Config] 忽略无效 ADWPSO_BATCH_SIZE={_bs_env!r}，使用 batch_size=64")
        elif self.device.type in ("cuda", "mps"):
            self.batch_size = 128
        self.hidden_dim = 128  # Number of neurons in the hidden layers 隐藏层神经元数量
        self.n_layer = 2  # Number of hidden layers 隐藏层数量
        self.best_x = []
        self.best_y = []
        self.epsilon_start = 0.6  # 开始时的epsilon值，完全随机探索
        self.epsilon_end = 0.01
        self.epsilon_decay = 8000  # eplison update delay 控制epsilon从start衰减到end的速度，数值越小衰减越快

        # —— ADW-PSO / DQN 三融合 ——
        self.pso_feature_dim = PSO_FEATURE_DIM
        self.state_dim = FULL_STATE_DIM
        self.lambda_pso = 0.04
        # 走廊半径从 3.0 扩大到 8.0：直线起终点偏差需 ~9 单位才能绕过最大障碍物，
        # 3.0 太窄导致 DQN 脱离走廊后无任何 PSO 引导，自己学出了绕行策略
        self.corridor_radius = 8.0
        self.use_pso_reward = True
        self.use_pso_state = True
        self.online_pre_prob = 0.005
        self.pso_batch_fraction = 0.10
        self.aux_bc_weight = 0.03
        self.use_fusion_net = True
        self.guidance_epsilon_threshold = 0.55
        # A4 消融实验确认：PSO 引导探索是路径变长的主因（REF 186→A4 180）。
        # 关闭全局 guidance，让 DQN 依靠自身策略探索最短路径。
        # 路径末端拐弯也由此修复（guidance 在靠近终点时把 agent 拉向 PSO 最后几个 waypoint）。
        self.guidance_base_prob = 0.0
        self.guidance_min_prob = 0.0
        self.guidance_decay_frames = 12000
        self.warmup_pure_rl_steps = 800
        self.guidance_risk_only = False
        # 近终点禁用 guidance 的距离阈值（backup 保护，即使 base_prob 恢复非 0 也生效）
        self.guidance_goal_cutoff = 15.0
        self.fail_pre_inject = 6
        self.pso_confidence = 1.0
        self.keep_best_partial_path = True
        self.stage_boundaries = (0.30, 0.70)
        self.current_stage = "early"
        # 单回合步数上限：500 步强制效率，减少超时坏样本污染回放池
        self.max_steps_per_episode = 500
        # 轨迹平滑奖励（Env.step 内使用）
        self.turn_penalty_weight = 0.10
        self.reverse_penalty = 0.16
        # 多尺度动作平滑：惩罚连续动作中尺度频繁切换，抑制“跳跃-回拉”锯齿
        self.scale_switch_penalty = 0.03
        # 动作选择阶段的平滑偏置（agent.action_selection 内对Q值做轻量校正）
        # 从 0.04 降至 0.02，避免过强平滑偏置抵消 step_efficiency_bonus 对大步长的激励
        self.action_smooth_bias = 0.02
        # 成功回合重放增强：提升成功轨迹在 PER 中的被采样概率
        self.success_replay_boost = 1.25
        self.success_replay_tail_boost = 1.60
        # P0: Polyak 软更新系数 (τ)；P3: 梯度裁剪上限
        self.soft_update_tau = 0.005
        self.grad_clip = 10.0
        # N-step return（论文常用 3~5）：提升稀疏奖励场景下的信用分配稳定性
        self.n_step = 5
        # 多尺度动作：步数效率奖励（scale>1 时额外给正向奖励，进一步激励大步长）
        # 从 0.015 降至 0.008，避免过强激励导致"先飞高空、绕行再降落"
        self.step_efficiency_bonus = 0.008
        # 改进 PER：priority_t = (1-rho)*|td| + rho*priority_{t-1} + eps
        self.per_priority_rho = 0.35
        self.per_priority_eps = 1e-3
        # Z 进度偏差惩罚：超出 XY 进度对应期望 Z + 12 单位时触发，按超出量扣分
        # 直接抑制"先飞高空再水平绕行"策略；weight=0.005 ≈ 每超出 1 单位扣 0.005
        self.z_progress_penalty_weight = 0.005
        # PSO 特征权重：由 apply_stage_schedule 按阶段写入；late 下界见 late_pso_feature_weight_min
        self.pso_feature_weight = 1.0
        # —— Late 阶段下界（抗遗忘：PSO 通道弱化但不崩塌）——
        # 实验证明：late_feat_w=0.25 时 A4(no-guidance) 消融在 600ep 内无法收敛（SR=0%），
        # 说明 0.25 使特征信号太弱，网络学习困难。保持 0.5 兼顾稳定性与路径质量。
        # PSO 的"退出"通过关闭在线PRE（主因）和降低批次比例（次因）实现，而非压缩特征权重。
        self.late_pso_feature_weight_min = 0.5
        self.late_pso_batch_fraction_min = 0.10
        # 后期 PSO shaping 保留极弱引力：防止完全断开后智能体偶发失败（成功率下跌）
        # 0.01 既消除走廊锚定，又保持足够的碰撞回避记忆，维持后期 SR≈100%
        self.late_lambda_pso_min = 0.01
        # 在线 PRE 是当前路径偏长的主因（A5 消融：182 vs REF 214，-15%）。
        # 在线 PRE 把"沿 PSO waypoint 前进"的样本实时注入回放池，
        # 使 DQN 学会跟随 PSO 路线而非自主找短路。全阶段归零。
        self.use_online_pre = False
        self.late_online_pre_prob_min = 0.0
        self.late_aux_bc_weight_min = 0.01
        self.late_guidance_base_prob_min = 0.0
        self.late_guidance_min_prob_min = 0.0
        self.late_fail_pre_inject_min = 4.0
