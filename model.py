#!/usr/bin/env python
# coding=utf-8
"""
值网络结构：MLP、Dueling 分解以及 PSO 特征条件的融合残差头。

功能概述
--------
- ``MLP`` / ``Dueling`` / ``DuelingWithFusion``：输出 Q 值或优势–价值分解；融合版在
  ``FusionResidual`` 中用 PSO 特征对 logits 做轻量残差修正。
- ``QWithFusion``：兼容旧版接口的 Q 网络封装。

实现说明
--------
- 模块仅定义 ``torch.nn`` 子类与 ``forward``；训练步、目标网络与优化器在 ``agent.DQN`` 中组装。
- 随机种子在模块导入时固定，便于复现实验（与 ``agent`` 中种子配合）。

依赖：PyTorch。
"""

import torch
import torch.nn as nn

torch.manual_seed(0)


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim):
        super(MLP, self).__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc1_relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2_relu = nn.ReLU(inplace=True)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, y):
        y = self.relu(self.linear(y))
        y = self.fc1_relu(self.fc1(y))
        y = self.fc2_relu(self.fc2(y))
        y = self.fc3(y)
        return y, self.softmax(y)


class FusionResidual(nn.Module):
    """对 Q logits 做 PSO 特征条件的残差修正（轻量融合网络）。"""

    def __init__(self, action_dim: int, pso_feat_dim: int, hidden_dim: int = 64):
        super().__init__()
        in_dim = action_dim + pso_feat_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, q_logits: torch.Tensor, pso_feat: torch.Tensor) -> torch.Tensor:
        x = torch.cat([q_logits, pso_feat], dim=-1)
        return q_logits + self.net(x)


class QWithFusion(nn.Module):
    """MLP Q 网络 + FusionResidual；state 前 3 维为 xyz，其后为 PSO 特征。"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int, pso_feat_dim: int):
        super().__init__()
        self.pso_feat_dim = int(pso_feat_dim)
        self.base = MLP(state_dim, action_dim, hidden_dim)
        self.fusion = FusionResidual(action_dim, self.pso_feat_dim, hidden_dim=64)

    def forward(self, x: torch.Tensor):
        q, soft = self.base(x)
        if x.size(-1) > 3:
            q = self.fusion(q, x[:, 3: 3 + self.pso_feat_dim])
        return q, soft


class DuelingBase(nn.Module):
    """
    共享特征提取层，供 Dueling 与 DuelingWithFusion 共用。
    输出 (advantage, value, shared_feature)。
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.advantage = nn.Linear(hidden_dim, output_dim)
        self.value = nn.Linear(hidden_dim, 1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor):
        feat = self.feature(x)
        A = self.advantage(feat)
        V = self.value(feat)
        # Wang et al. 2016 均值中心化，消除 Q 可辨识度问题
        Q = V + (A - A.mean(dim=1, keepdim=True))
        return Q, self.softmax(Q), feat


class Dueling(nn.Module):
    """独立使用的 Dueling DQN，接口与 MLP 保持一致（返回 Q, softmax）。"""

    def __init__(self, input_dim, output_dim, hidden_dim):
        super().__init__()
        self._base = DuelingBase(input_dim, output_dim, hidden_dim)

    def forward(self, y):
        Q, soft, _ = self._base(y)
        return Q, soft


class DuelingWithFusion(nn.Module):
    """
    Dueling DQN + FusionResidual (P5)。
    融合 PSO 特征对 advantage 流做条件残差修正。
    接口与 QWithFusion 完全相同，可直接替换。
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int, pso_feat_dim: int):
        super().__init__()
        self.pso_feat_dim = int(pso_feat_dim)
        self.base = DuelingBase(state_dim, action_dim, hidden_dim)
        self.fusion = FusionResidual(action_dim, self.pso_feat_dim, hidden_dim=64)

    def forward(self, x: torch.Tensor):
        Q, soft, _ = self.base(x)
        if x.size(-1) > 3:
            Q = self.fusion(Q, x[:, 3: 3 + self.pso_feat_dim])
            soft = torch.softmax(Q, dim=1)
        return Q, soft
