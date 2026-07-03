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
        # 基线训练总开关（默认关闭）：0/false/off/no/空字符串 表示跳过 baseDQN 阶段
        _run_base_env = os.environ.get("ADWPSO_RUN_BASE_DQN", "1").strip().lower()
        if _run_base_env in ("0", "false", "off", "no", ""):
            self.run_base_dqn = False
        elif _run_base_env in ("1", "true", "on", "yes"):
            self.run_base_dqn = True
        else:
            print(
                f"[Config] 忽略无效 ADWPSO_RUN_BASE_DQN={_run_base_env!r}，"
                f"使用 run_base_dqn=False"
            )
            self.run_base_dqn = False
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
        self.epsilon_end = 0.02  # 保留 2% 随机探索底线，防止 late 阶段贪心策略遇到偶发错误无法恢复
        # epsilon 衰减时间尺度（帧数）：8000 在 ~80ep 就衰到最小值；40000 让探索持续到 ~ep400，
        # 使 DQN 在充分探索期间学到稳定策略，减少后期纯贪心阶段的收敛震荡。
        self.epsilon_decay = 40000

        # —— ADW-PSO / DQN 三融合（ACOG-DQN 单通道原则重构）——
        self.pso_feature_dim = PSO_FEATURE_DIM
        # [Rec 3] 单通道设计：PSO 仅通过动作选择引导，不进入状态空间
        # 参照 ACOG-DQN 论文：ACO 仅影响 action selection，不污染 state/reward/replay buffer。
        # 退出时无需任何额外适应（网络从未依赖 PSO 特征），可做到零代价退出。
        self.use_pso_state = False
        # state_dim=6：[x,y,z]/100 + [(tx-x),(ty-y),(tz-z)]/100 归一化方向向量
        # 相比 state_dim=3（纯位置），增加到目标的方向信息，
        # 使网络无需从零学习"哪个方向是目标"，收敛速度更快，泛化更好
        self.state_dim = 6
        self.lambda_pso = 0.0
        # 走廊半径（保留，供 guidance / PRE 路径逻辑使用）
        self.corridor_radius = 8.0
        # [Rec 3] 关闭 PSO 势函数奖励 shaping：消除 DQN 对 PSO 路线的奖励锚定
        self.use_pso_reward = False
        self.online_pre_prob = 0.005
        # PSO 样本比例：仅用于冷启动预填充，训练中逐步降至 0
        self.pso_batch_fraction = 0.10
        # [Rec 3] 关闭 BC 辅助损失：消除梯度层面对 PSO 动作的强制模仿
        self.use_aux_bc = False
        self.aux_bc_weight = 0.0
        self.use_fusion_net = True
        self.guidance_epsilon_threshold = 0.55
        # [Rec 2+3] Guidance 以低概率启用：PSO 提供方向提示，但 DQN 保留主动权
        # 注意：若 PSO 路径比 DQN 最优路径更长，guidance 会阻碍 DQN 学习短路径。
        # guidance_base_prob=0.30 仅在 DQN 完全无方向时做轻量引导；
        # guidance_stage_boundary=0.40 让引导更早退出，避免 DQN 产生对 PSO 路线的依赖。
        # train() 循环中会额外检查：当 DQN BestIter < PSO 路径步数时自动归零。
        self.guidance_base_prob = 0.55
        self.guidance_min_prob = 0.20
        # guidance 调度起点上限（折中：比 0.75 低避免依赖，比 0.30 高保证路径形状）
        self.guidance_init_base_prob = 0.55
        self.guidance_init_min_prob = 0.20
        self.guidance_stage_boundary = 0.50   # 引导在 50% 处完全退出（延长 PSO 对角路由教学）
        self.guidance_decay_frames = 12000
        self.warmup_pure_rl_steps = 800
        self.guidance_risk_only = False
        # 近终点禁用 guidance：防止 PSO waypoint 末端拐弯（已验证有效）
        # 扩大到 25 单位：之前 15 单位时盘旋仍在保护圈外发生
        self.guidance_goal_cutoff = 25.0
        self.fail_pre_inject = 6
        self.pso_confidence = 1.0
        self.keep_best_partial_path = True
        self.stage_boundaries = (0.30, 0.70)
        self.current_stage = "early"
        # 单回合步数上限：500 步强制效率，减少超时坏样本污染回放池
        self.max_steps_per_episode = 500
        # 轨迹平滑奖励（Env.step 内使用）
        # turn_penalty 0.10→0.15：DQN 平滑度 10.7 vs PSO 5.3，差 2 倍；
        # 加大转向惩罚使 agent 更倾向于保持一致方向，减少大角度转弯
        self.turn_penalty_weight = 0.15
        self.reverse_penalty = 0.20
        # 多尺度动作平滑：惩罚连续动作中尺度频繁切换，抑制“跳跃-回拉”锯齿
        self.scale_switch_penalty = 0.03
        # 动态 reward 调度已关闭：late 阶段递增惩罚会持续压低 Q 值导致收敛退化
        # 评估平滑度 (4.363 < PSO 5.345) 无需动态调度即已达标
        self.use_dynamic_reward_schedule = False
        # 动作选择阶段的平滑偏置（agent.action_selection 内对Q值做轻量校正）
        # action_smooth_bias 0.02→0.05：在 Q 值上叠加方向一致性偏置，
        # 进一步抑制 Q 选择与当前方向大角度偏转的动作，配合 turn_penalty 提升路径平滑度
        self.action_smooth_bias = 0.05
        # 成功回合重放增强：提升成功轨迹在 PER 中的被采样概率
        self.success_replay_boost = 1.25
        self.success_replay_tail_boost = 1.60
        # P0: Polyak 软更新系数 (τ)；P3: 梯度裁剪上限
        self.soft_update_tau = 0.005
        self.grad_clip = 10.0
        # N-step return：n=3 比 n=5 更保守，减少多步自举放大 Q 值的效应
        # n=5 时 Q 持续单调上涨（3→45 over 2000ep），因为 5 步 target 对未来过度乐观；
        # n=3 让每次目标更接近真实 1 步 TD，减缓 Q 值发散
        self.n_step = 3
        # 多尺度动作：步数效率奖励（scale>1 时额外给正向奖励，进一步激励大步长）
        # 从 0.015 降至 0.008，避免过强激励导致"先飞高空、绕行再降落"
        self.step_efficiency_bonus = 0.008
        # 改进 PER：priority_t = (1-rho)*|td| + rho*priority_{t-1} + eps
        self.per_priority_rho = 0.35
        self.per_priority_eps = 1e-3
        # Z 进度偏差惩罚：超出 XY 进度对应期望 Z + 12 单位时触发，按超出量扣分
        # 直接抑制"先飞高空再水平绕行"策略；weight=0.005 ≈ 每超出 1 单位扣 0.005
        self.z_progress_penalty_weight = 0.005
        # PSO 特征权重：use_pso_state=False 时无效，但保留供调试
        self.pso_feature_weight = 1.0
        # —— Late 阶段下界 ——
        self.late_pso_feature_weight_min = 1.0   # use_pso_state=False 时不生效
        # late 阶段保留 3% PSO 样本作为质量锚点，防止 replay 全被近期次优 RL 样本覆盖
        self.late_pso_batch_fraction_min = 0.03
        # [Rec 3] PSO shaping 完全关闭（use_pso_reward=False 时已归零）
        self.late_lambda_pso_min = 0.0
        # 在线 PRE 全局关闭（上一版实验已确认是路径偏长主因）
        self.use_online_pre = False
        self.late_online_pre_prob_min = 0.0
        # [Rec 3] BC 完全关闭（use_aux_bc=False 时已归零）
        self.late_aux_bc_weight_min = 0.0
        # [Rec 2] 引导在 guidance_stage_boundary 处硬截断，late_min 无需设值
        self.late_guidance_base_prob_min = 0.0
        self.late_guidance_min_prob_min = 0.0
        self.late_fail_pre_inject_min = 4.0
        # [Rec 1] 经验筛选百分位：early/middle 阶段筛选低质样本
        # 0.75 = 保留 TD error 最高的 75%（比 0.5 更保守，避免过度筛除有效样本）
        # late 阶段由 apply_stage_schedule 自动置为 1.0（全量）
        self.td_filter_percentile = 0.75
        # LR 余弦退火下界比例：0.10 → eta_min=3e-5
        # 0.05 导致 Q 单调下降（LR 太低无法修正误差），0.20 导致 Q 单调上涨（LR 太高持续自举）
        # 0.10 是中间点：允许 late 阶段 Q 值向真实值收敛而不发散
        self.lr_min_factor = 0.10
        # 训练稳定性：保存最佳模型并可提前停止，防止后期性能回落
        self.best_model_window = 100
        self.best_model_min_episodes = 400
        # 禁用 early stop：让训练跑满 train_eps，由 checkpoint 机制恢复最佳权重
        self.enable_early_stop = False
        self.early_stop_min_episodes = 1200
        self.early_stop_patience = 600
