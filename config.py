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
        self.lambda_pso = 0.08
        self.corridor_radius = 5.0
        self.use_pso_reward = True
        self.use_pso_state = True
        self.online_pre_prob = 0.005
        self.pso_batch_fraction = 0.10
        self.aux_bc_weight = 0.03
        self.use_fusion_net = True
        self.guidance_epsilon_threshold = 0.55
        self.guidance_base_prob = 0.35
        self.guidance_min_prob = 0.02
        self.guidance_decay_frames = 12000
        self.warmup_pure_rl_steps = 800
        self.guidance_risk_only = False
        self.fail_pre_inject = 6
        self.pso_confidence = 1.0
        self.keep_best_partial_path = True
        self.stage_boundaries = (0.30, 0.70)
        self.current_stage = "early"
        # 单回合步数上限：降低可减轻超时坏轨迹对回放池的污染
        self.max_steps_per_episode = 1000
        # 轨迹平滑奖励（Env.step 内使用）
        self.turn_penalty_weight = 0.08
        self.reverse_penalty = 0.12
        # 成功回合重放增强：提升成功轨迹在 PER 中的被采样概率
        self.success_replay_boost = 1.25
        self.success_replay_tail_boost = 1.60
        # P0: Polyak 软更新系数 (τ)；P3: 梯度裁剪上限
        self.soft_update_tau = 0.005
        self.grad_clip = 10.0
        # 多尺度动作：步数效率奖励（scale>1 时额外给正向奖励，进一步激励大步长）
        self.step_efficiency_bonus = 0.02
        # PSO 特征权重：由 apply_stage_schedule 按阶段写入；late 下界见 late_pso_feature_weight_min
        self.pso_feature_weight = 1.0
        # —— Late 阶段下界（抗遗忘：保留弱 PSO 通道，仅减弱导引而非切断）——
        # PSO 特征代表几何信息（走廊距离/目标方向），是网络输入语言的一部分。
        # 中期末 pso_feature_weight ≈ 0.5，后期保持同一尺度，防止输入分布偏移导致 Q 值崩溃。
        self.late_pso_feature_weight_min = 0.5
        self.late_pso_batch_fraction_min = 0.10
        # 后期 PSO shaping 接近零：允许 DQN 在 late stage 自由寻优，避免势函数拉力
        # 引发"大步-小步矫正"锯齿行为导致累计转向角（smoothness）虚高。
        self.late_lambda_pso_min = 0.005
        self.late_online_pre_prob_min = 0.005
        self.late_aux_bc_weight_min = 0.01
        self.late_guidance_base_prob_min = 0.08
        self.late_guidance_min_prob_min = 0.02
        self.late_fail_pre_inject_min = 4.0
