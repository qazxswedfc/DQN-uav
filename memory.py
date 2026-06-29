#!/usr/bin/env python
# coding=utf-8
"""
优先经验回放缓冲区（PER 风格）与混合来源转移。

功能概述
--------
- 以定长循环数组存储转移，每条记录携带 ``source``（如 rl / pso / pso_online）、
  ``quality_score``、``priority`` 与可选 ``guide_action``，供 DQN 混合采样与 BC 辅助损失。
- 支持按 episode 批量更新优先级（成功轨迹尾部加权）。

实现说明
--------
- ``push``：写满后环形覆盖；默认按 ``source`` 赋予不同初始 priority。
- 采样与权重归一化逻辑由 ``agent.DQN.update_net`` 调用方组合使用本缓冲区的字段。

依赖：``numpy``、``random``。
"""

import random
from typing import List

import numpy as np


class ReplayBuffer:

    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.priority_rho = 0.35
        self.priority_eps = 1e-3

    def set_priority_blend(self, rho: float = 0.35, eps: float = 1e-3):
        self.priority_rho = float(np.clip(rho, 0.0, 1.0))
        self.priority_eps = float(max(eps, 0.0))

    def push(self, state_linear, action, reward, next_state_linear, done,
             source="rl", guide_action=None, quality_score=0.0, priority=None):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)

        if priority is None:
            priority = 1.0 if source == "pso" else 0.5

        transition = {
            "state": state_linear,
            "action": int(action),
            "reward": float(reward),
            "next_state": next_state_linear,
            "done": bool(done),
            "source": source,
            "guide_action": guide_action,
            "quality_score": float(quality_score),
            "priority": float(max(priority, 1e-6)),
        }
        write_idx = int(self.position)
        self.buffer[write_idx] = transition
        self.position = (self.position + 1) % self.capacity
        return write_idx

    def _compute_is_weights(self, indices: np.ndarray, prob: np.ndarray, beta: float) -> np.ndarray:
        """
        重要性采样修正权重 (Schaul et al. 2015)。
        w_i = (N * P(i))^{-beta}，归一化到 max(w)=1 防止梯度放大。
        beta=0 时退化为无修正；beta=1 时完全补偿分布偏差。
        """
        n = len(self.buffer)
        w = (n * prob[indices]) ** (-beta)
        w = w / (w.max() + 1e-12)
        return w.astype(np.float32)

    def sample(self, batch_size: int, beta: float = 1.0):
        if len(self.buffer) < batch_size:
            raise ValueError("Not enough samples in ReplayBuffer")

        priorities = np.array([item["priority"] for item in self.buffer], dtype=np.float64)
        prob = priorities / (priorities.sum() + 1e-12)
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False, p=prob)
        weights = self._compute_is_weights(indices, prob, beta)
        return self._pack_batch(indices, weights)

    def sample_mixed(self, batch_size: int, pso_fraction: float = 0.25, beta: float = 1.0):
        """
        混合 batch：约 pso_fraction 来自 source 以 'pso' 开头（优先回放），
        其余按全局 priority 抽样；若 PSO 样本不足则回退为均匀 priority 抽样。
        返回 IS 修正权重 'is_weights'。
        """
        if len(self.buffer) < batch_size:
            raise ValueError("Not enough samples in ReplayBuffer")

        n_pso = int(round(batch_size * float(np.clip(pso_fraction, 0.0, 1.0))))
        n_pso = min(max(n_pso, 0), batch_size)

        pso_idx = [i for i, it in enumerate(self.buffer) if str(it["source"]).startswith("pso")]
        chosen: List[int] = []

        if n_pso > 0 and len(pso_idx) > 0:
            take = min(n_pso, len(pso_idx))
            pr = np.array([self.buffer[i]["priority"] for i in pso_idx], dtype=np.float64)
            pr = pr / (pr.sum() + 1e-12)
            picked = np.random.choice(pso_idx, size=take, replace=False, p=pr)
            chosen.extend(picked.tolist())

        remain = batch_size - len(chosen)
        if remain > 0:
            all_idx = np.arange(len(self.buffer))
            mask = np.ones(len(self.buffer), dtype=bool)
            for c in chosen:
                mask[int(c)] = False
            pool = all_idx[mask]
            if len(pool) < remain:
                pool = all_idx
            priorities = np.array([self.buffer[i]["priority"] for i in pool], dtype=np.float64)
            prob_pool = priorities / (priorities.sum() + 1e-12)
            extra = np.random.choice(pool, size=remain, replace=False, p=prob_pool)
            chosen.extend(extra.tolist())

        indices = np.array(chosen[:batch_size], dtype=np.int64)

        # 构造全局概率向量用于 IS 权重
        all_prio = np.array([item["priority"] for item in self.buffer], dtype=np.float64)
        global_prob = all_prio / (all_prio.sum() + 1e-12)
        weights = self._compute_is_weights(indices, global_prob, beta)
        return self._pack_batch(indices, weights)

    def _pack_batch(self, indices, is_weights=None):
        if isinstance(indices, np.ndarray):
            idx_list = indices.tolist()
        else:
            idx_list = list(indices)
        batch = [self.buffer[i] for i in idx_list]
        if is_weights is None:
            is_weights = np.ones(len(idx_list), dtype=np.float32)
        return {
            "state": [b["state"] for b in batch],
            "action": [b["action"] for b in batch],
            "reward": [b["reward"] for b in batch],
            "next_state": [b["next_state"] for b in batch],
            "done": [b["done"] for b in batch],
            "source": [b["source"] for b in batch],
            "guide_action": [b["guide_action"] for b in batch],
            "quality_score": [b["quality_score"] for b in batch],
            "indices": idx_list,
            "is_weights": is_weights.tolist(),
        }

    def update_priorities(self, indices, new_priorities):
        for idx, pr in zip(indices, new_priorities):
            if 0 <= int(idx) < len(self.buffer):
                old_pr = float(self.buffer[int(idx)]["priority"])
                td_pr = float(max(pr, 1e-6))
                blended = (1.0 - self.priority_rho) * td_pr + self.priority_rho * old_pr + self.priority_eps
                self.buffer[int(idx)]["priority"] = float(max(blended, 1e-6))

    def __len__(self):
        return len(self.buffer)
