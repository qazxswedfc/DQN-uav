#!/usr/bin/env python
# coding=utf-8
"""
教科书式 Vanilla DQN（Mnih et al., 2015 风格）实现，用作 ADWPSO-DQN 的对比基线。

与 ``agent.DQN`` 的差异（刻意保持“基础”）
----------------------------------------
- 均匀随机经验回放（无 PER / 无混合示范 batch）
- 标准 DQN  bootstrap：y = r + γ max_{a'} Q_target(s', a')（非 Double DQN）
- MSE TD 损失（非 Huber + IS 权重）
- 目标网络周期性**硬拷贝**（非 Polyak 软更新）
- 普通 MLP Q 网络（无 Dueling / 无 FusionResidual）
- 状态仅为 (x, y, z)，无 PSO 特征、无示范预填充、无在线 PRE、无 BC 辅助损失

环境相关说明
------------
动作选择时对**碰撞/越界非法动作**做 mask，否则在本 3D 柱体环境中几乎无法学习。
这属于任务约束，不属于 DQN 论文中的算法扩展；若需完全无 mask 的纯理论版，可设
``mask_illegal_actions=False``（不推荐用于本仓库对比实验）。
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from Env import Env
from config import Config
from fusion_schedule import unpack_step_result
from path_metrics import is_discrete_continuous_path


class UniformReplayBuffer:
    """定长环形缓冲区 + 均匀随机采样（无优先级）。"""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.buffer: List[dict] = []
        self.position = 0

    def push(self, state, action, reward, next_state, done) -> None:
        transition = {
            "state": list(state),
            "action": int(action),
            "reward": float(reward),
            "next_state": list(next_state),
            "done": bool(done),
        }
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int):
        if len(self.buffer) < batch_size:
            raise ValueError("Not enough samples in UniformReplayBuffer")
        batch = random.sample(self.buffer, batch_size)
        states = [b["state"] for b in batch]
        actions = [b["action"] for b in batch]
        rewards = [b["reward"] for b in batch]
        next_states = [b["next_state"] for b in batch]
        dones = [b["done"] for b in batch]
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


class VanillaQNet(nn.Module):
    """两层隐藏层的 MLP，直接输出每个动作的 Q 值。"""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BaseDQN:
    """Vanilla DQN 智能体。"""

    def __init__(self, state_dim: int, action_dim: int, cfg: Config, *, mask_illegal_actions: bool = True):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.device = cfg.device
        self.gamma = float(cfg.gamma)
        self.batch_size = int(cfg.batch_size)
        self.cfg = cfg
        self.mask_illegal_actions = bool(mask_illegal_actions)

        hidden = int(cfg.hidden_dim)
        self.policy_net = VanillaQNet(self.state_dim, self.action_dim, hidden).to(self.device)
        self.target_net = VanillaQNet(self.state_dim, self.action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=float(cfg.lr))
        self.memory = UniformReplayBuffer(cfg.memory_capacity)
        self.frame_idx = 0
        self._update_steps = 0
        self._ep_q_vals: List[float] = []

        self.epsilon_fn = lambda frame_idx: cfg.epsilon_end + (
            cfg.epsilon_start - cfg.epsilon_end
        ) * math.exp(-1.0 * frame_idx / max(float(cfg.epsilon_decay), 1.0))

    def hard_update_target(self) -> None:
        """θ_target ← θ_policy（周期性硬拷贝）。"""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    @staticmethod
    def _state_xyz(state) -> Tuple[float, float, float]:
        return float(state[0]), float(state[1]), float(state[2])

    def _valid_actions(self, env: Env, state) -> List[int]:
        x, y, z = self._state_xyz(state)
        valid = [a for a in range(env.action_dim) if not env.if_action_collides(x, y, z, a)]
        return valid if valid else list(range(env.action_dim))

    @staticmethod
    def _legal_action_mask_batch(env: Env, next_states_t: torch.Tensor) -> torch.Tensor:
        """复用与增强 DQN 相同的多尺度合法动作掩码逻辑。"""
        from agent import DQN as _EnhancedDQN

        xyz_np = next_states_t[:, :3].detach().cpu().numpy()
        legal_np = _EnhancedDQN._legal_action_mask_batch_numpy(env, xyz_np)
        return torch.from_numpy(legal_np).to(device=next_states_t.device, dtype=torch.bool)

    def _mask_q(self, q: torch.Tensor, valid_actions: List[int]) -> torch.Tensor:
        masked = torch.full_like(q, -1e9)
        masked[valid_actions] = q[valid_actions]
        return masked

    def greedy_action(self, state, env: Env) -> int:
        with torch.no_grad():
            st = torch.tensor([state], device=self.device, dtype=torch.float32)
            q = self.policy_net(st).squeeze(0)
            if self.mask_illegal_actions:
                q = self._mask_q(q, self._valid_actions(env, state))
            return int(torch.argmax(q).item())

    def action_selection(self, state, env: Env) -> int:
        self.frame_idx += 1
        valid = self._valid_actions(env, state)
        if random.random() < self.epsilon_fn(self.frame_idx):
            return random.choice(valid)
        return self.greedy_action(state, env)

    def update_net(self, env: Env) -> None:
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        state_t = torch.tensor(states, device=self.device, dtype=torch.float32)
        action_t = torch.tensor(actions, device=self.device, dtype=torch.long).unsqueeze(1)
        reward_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        next_state_t = torch.tensor(next_states, device=self.device, dtype=torch.float32)
        done_t = torch.tensor(np.float32(dones), device=self.device)

        q_sa = self.policy_net(state_t).gather(1, action_t).squeeze(1)
        self._ep_q_vals.append(float(q_sa.detach().mean().item()))

        with torch.no_grad():
            next_q = self.target_net(next_state_t)
            if self.mask_illegal_actions:
                legal = self._legal_action_mask_batch(env, next_state_t)
                next_q = next_q.masked_fill(~legal, -1e9)
            max_next_q = next_q.max(dim=1)[0]
            target = reward_t + self.gamma * max_next_q * (1.0 - done_t)

        loss = F.mse_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._update_steps += 1

    def flush_episode_q(self) -> float:
        if not self._ep_q_vals:
            return float("nan")
        v = float(np.mean(self._ep_q_vals))
        self._ep_q_vals.clear()
        return v


def setup_env_for_vanilla(env: Env) -> None:
    """关闭 PSO 相关奖励与路径，保证纯 RL。"""
    env.pso_path = None
    env.lambda_pso = 0.0
    env.use_pso_reward = False
    env.corridor_radius = 0.0


def vanilla_config_from(template: Config) -> Config:
    """从主实验 Config 派生 Vanilla DQN 专用配置（独立 train_eps，其余超参与主实验对齐）。"""
    cfg = Config()
    cfg.train_eps = int(getattr(template, "base_dqn_train_eps", template.train_eps))
    # 训练轮次增加时，同步拉长 ε 衰减时间尺度，避免过早停止探索
    _main_eps = max(int(template.train_eps), 1)
    _scale = float(cfg.train_eps) / float(_main_eps)
    cfg.device = template.device
    cfg.batch_size = int(template.batch_size)
    cfg.hidden_dim = int(template.hidden_dim)
    cfg.gamma = float(template.gamma)
    cfg.lr = float(template.lr)
    cfg.memory_capacity = int(template.memory_capacity)
    cfg.epsilon_start = float(template.epsilon_start)
    cfg.epsilon_end = float(template.epsilon_end)
    cfg.epsilon_decay = float(template.epsilon_decay) * _scale
    cfg.target_update = int(template.target_update)
    cfg.max_steps_per_episode = int(getattr(template, "max_steps_per_episode", 1500))
    cfg.keep_best_partial_path = bool(getattr(template, "keep_best_partial_path", True))
    cfg.state_dim = 3
    cfg.use_pso_state = False
    cfg.use_pso_reward = False
    cfg.lambda_pso = 0.0
    cfg.use_fusion_net = False
    return cfg


def _raw_state(raw) -> List[float]:
    return [float(raw[0]), float(raw[1]), float(raw[2])]


def train_base_dqn(cfg: Config, env: Env, agent: BaseDQN) -> dict:
    """
    Vanilla DQN 训练主循环（无 PSO 融合、无阶段调度）。
    返回 rewards / success_log / q_val_log 供可选绘图。
    """
    setup_env_for_vanilla(env)
    rewards = []
    success_log = []
    q_val_log = []
    best_goal_dist = float("inf")
    best_success_steps = math.inf
    target_every = max(int(getattr(cfg, "target_update", 10)), 1)

    for i_episode in range(cfg.train_eps):
        raw = env.reset()
        state = _raw_state(raw)
        done = False
        ep_reward = 0.0
        steps = 0

        while not done:
            action = agent.action_selection(state, env)
            raw_next, reward, done = unpack_step_result(env.step(action))
            next_state = _raw_state(raw_next)
            agent.memory.push(state, action, reward, next_state, done)
            state = next_state
            ep_reward += float(reward)
            steps += 1

            if steps >= int(getattr(cfg, "max_steps_per_episode", 1500)):
                done = True
                ep_reward -= 20.0
                break

            if steps % 8 == 0:
                agent.update_net(env)

        reached_goal = (
            (env.x, env.y, env.z) == (env.target_x, env.target_y, env.target_z)
            and len(env.x_g) > 0
        )
        if reached_goal:
            success_log.append(1)
            # 记录“成功到达且步数最少”的路径，避免可视化误选失败轨迹
            if is_discrete_continuous_path(env.x_g, env.y_g, env.z_g) and steps < best_success_steps:
                best_success_steps = int(steps)
                env.best_x = env.x_g.copy()
                env.best_y = env.y_g.copy()
                env.best_z = env.z_g.copy()
        else:
            success_log.append(0)
            if bool(getattr(cfg, "keep_best_partial_path", True)) and len(env.x_g) > 1:
                tail = env.distance3(
                    env.x_g[-1], env.y_g[-1], env.z_g[-1],
                    env.target_x, env.target_y, env.target_z,
                )
                if is_discrete_continuous_path(env.x_g, env.y_g, env.z_g) and tail < best_goal_dist:
                    best_goal_dist = float(tail)
                    env.best_x = env.x_g.copy()
                    env.best_y = env.y_g.copy()
                    env.best_z = env.z_g.copy()

        if (i_episode + 1) % target_every == 0:
            agent.hard_update_target()

        if (i_episode + 1) % 50 == 0 or i_episode == 0:
            print(
                f"[BaseDQN] episode {i_episode + 1}/{cfg.train_eps}, "
                f"reward={ep_reward:.1f}, steps={steps}, "
                f"buffer={len(agent.memory)}, success={success_log[-1]}"
            )

        rewards.append([ep_reward, steps])
        q_val_log.append(agent.flush_episode_q())

    print("[BaseDQN] training complete.")
    return {"rewards": rewards, "success_log": success_log, "q_val_log": q_val_log}


def rollout_base_greedy(agent: BaseDQN, env: Env, max_steps: int = 1200) -> np.ndarray:
    """贪心 rollout，返回 (T, 3) 路径点。"""
    setup_env_for_vanilla(env)
    raw = env.reset()
    state = _raw_state(raw)
    path = [np.array(state, dtype=float)]
    for _ in range(max_steps):
        action = agent.greedy_action(state, env)
        raw_next, reward, done = unpack_step_result(env.step(action))
        state = _raw_state(raw_next)
        path.append(np.array(state, dtype=float))
        if done:
            break
    return np.asarray(path, dtype=float)


def extract_base_dqn_path(train_env: Env, agent: BaseDQN, max_steps: int = 800) -> Tuple[List[float], List[float], List[float]]:
    """从训练环境记录或贪心 rollout 提取用于可视化的 xyz 列表。"""
    # 优先使用训练过程中保存的“成功到达终点”的最佳轨迹
    if (
        len(train_env.best_x) > 0
        and (train_env.best_x[-1], train_env.best_y[-1], train_env.best_z[-1])
        == (train_env.target_x, train_env.target_y, train_env.target_z)
        and is_discrete_continuous_path(train_env.best_x, train_env.best_y, train_env.best_z)
    ):
        return train_env.best_x, train_env.best_y, train_env.best_z

    # 若训练轨迹中没有成功样本，使用贪心 rollout 作为模型代表路径
    greedy = rollout_base_greedy(agent, Env(), max_steps=max_steps)
    if greedy is not None and len(greedy) > 1:
        return greedy[:, 0].tolist(), greedy[:, 1].tolist(), greedy[:, 2].tolist()

    # 最后才回退到“最接近目标”的失败轨迹
    if len(train_env.best_x) > 1:
        return train_env.best_x, train_env.best_y, train_env.best_z
    return [], [], []
