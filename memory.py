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
    """
    优先经验回放缓冲区。

    性能优化：维护单独的 ``_prio`` numpy 数组与 ``_source_pso`` bool 数组，
    避免每次采样时对 buffer dict 列表做 O(n) Python 循环提取优先级。
    优先级的读写通过 ``_prio[idx]`` 直接索引，速度比字典列表快 10-50x。
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.priority_rho = 0.35
        self.priority_eps = 1e-3
        # 单独的优先级数组：避免每次采样都从 dict 中提取 O(n) 次
        self._prio = np.zeros(capacity, dtype=np.float64)
        # PSO 来源掩码：避免每次 sample_mixed 都遍历 source 字符串
        self._source_pso = np.zeros(capacity, dtype=bool)
        self._size = 0   # 当前有效条目数（≤ capacity）
        # percentile 缓存：避免每次 sample_filtered 都对 300k 样本做排序（O(n) 但常数大）
        # 每 _filter_cache_interval 次调用才重算一次阈值
        self._filter_threshold = 0.0
        self._filter_threshold_pct = -1.0
        self._filter_cache_countdown = 0
        self._filter_cache_interval = 50   # 每个 episode ~62 次调用 → 仅重算 1-2 次

    def set_priority_blend(self, rho: float = 0.35, eps: float = 1e-3):
        self.priority_rho = float(np.clip(rho, 0.0, 1.0))
        self.priority_eps = float(max(eps, 0.0))

    def push(self, state_linear, action, reward, next_state_linear, done,
             source="rl", guide_action=None, quality_score=0.0, priority=None):
        if self._size < self.capacity:
            self.buffer.append(None)
            self._size += 1

        if priority is None:
            priority = 1.0 if source == "pso" else 0.5

        p = float(max(priority, 1e-6))
        transition = {
            "state": state_linear,
            "action": int(action),
            "reward": float(reward),
            "next_state": next_state_linear,
            "done": bool(done),
            "source": source,
            "guide_action": guide_action,
            "quality_score": float(quality_score),
            "priority": p,
        }
        write_idx = int(self.position)
        self.buffer[write_idx] = transition
        self._prio[write_idx] = p
        self._source_pso[write_idx] = str(source).startswith("pso")
        self.position = (self.position + 1) % self.capacity
        return write_idx

    def _get_priorities(self) -> np.ndarray:
        """返回当前有效区间的优先级视图（零拷贝切片）。"""
        return self._prio[:self._size]

    def _compute_is_weights(self, indices: np.ndarray, prob: np.ndarray, beta: float) -> np.ndarray:
        """
        重要性采样修正权重 (Schaul et al. 2015)。
        w_i = (N * P(i))^{-beta}，归一化到 max(w)=1 防止梯度放大。
        """
        n = self._size
        w = (n * prob[indices]) ** (-beta)
        w = w / (w.max() + 1e-12)
        return w.astype(np.float32)

    def sample(self, batch_size: int, beta: float = 1.0):
        if self._size < batch_size:
            raise ValueError("Not enough samples in ReplayBuffer")

        priorities = self._get_priorities()
        prob = priorities / (priorities.sum() + 1e-12)
        indices = np.random.choice(self._size, size=batch_size, replace=False, p=prob)
        weights = self._compute_is_weights(indices, prob, beta)
        return self._pack_batch(indices, weights)

    def sample_mixed(self, batch_size: int, pso_fraction: float = 0.25, beta: float = 1.0):
        """
        混合 batch：约 pso_fraction 来自 PSO 来源（优先回放），
        其余按全局 priority 抽样；PSO 样本不足时回退为纯 priority 抽样。
        """
        if self._size < batch_size:
            raise ValueError("Not enough samples in ReplayBuffer")

        priorities = self._get_priorities()   # O(1) numpy 切片，无 Python 循环
        global_prob = priorities / (priorities.sum() + 1e-12)

        n_pso = int(round(batch_size * float(np.clip(pso_fraction, 0.0, 1.0))))
        n_pso = min(max(n_pso, 0), batch_size)

        chosen: List[int] = []

        if n_pso > 0:
            pso_idx = np.where(self._source_pso[:self._size])[0]
            if len(pso_idx) > 0:
                take = min(n_pso, len(pso_idx))
                pr = priorities[pso_idx]
                pr = pr / (pr.sum() + 1e-12)
                picked = np.random.choice(pso_idx, size=take, replace=False, p=pr)
                chosen.extend(picked.tolist())

        remain = batch_size - len(chosen)
        if remain > 0:
            pool = np.arange(self._size)
            if chosen:
                mask = np.ones(self._size, dtype=bool)
                mask[chosen] = False
                pool = pool[mask]
            if len(pool) < remain:
                pool = np.arange(self._size)
            prob_pool = priorities[pool]
            prob_pool = prob_pool / (prob_pool.sum() + 1e-12)
            extra = np.random.choice(pool, size=remain, replace=False, p=prob_pool)
            chosen.extend(extra.tolist())

        indices = np.array(chosen[:batch_size], dtype=np.int64)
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

    def sample_filtered(self, batch_size: int, pso_fraction: float = 0.0,
                        beta: float = 1.0, filter_percentile: float = 0.5):
        """
        ACOG-DQN 经验筛选机制：仅从 priority 排名前 filter_percentile 的样本中采样。

        在 early/middle 阶段设 filter_percentile=0.5，只使用 TD error 最高的 50% 样本，
        排除信息增益低的低质量转移；late 阶段设 filter_percentile=1.0 退化为全量采样。

        原理（对应论文 §2.3.3）：TD_error 越大说明该样本改进空间越大，能提供更多信息增益。
        由 update_priorities 实时更新 priority，此处用 priority 作 TD_error 的代理指标。
        """
        if filter_percentile >= 1.0 or len(self.buffer) < batch_size:
            return self.sample_mixed(batch_size, pso_fraction, beta)

        priorities = self._get_priorities()   # O(1) 切片，无 Python 循环
        threshold_pct = (1.0 - min(float(filter_percentile), 1.0)) * 100.0
        # 缓存 percentile 阈值：np.percentile 对 300k 数组需 ~6ms，62次/ep = 390ms
        # 每 _filter_cache_interval 次重算一次，其余直接使用缓存值
        if self._filter_cache_countdown <= 0 or abs(self._filter_threshold_pct - threshold_pct) > 1e-6:
            self._filter_threshold = float(np.percentile(priorities, threshold_pct))
            self._filter_threshold_pct = threshold_pct
            self._filter_cache_countdown = self._filter_cache_interval
        self._filter_cache_countdown -= 1
        threshold = self._filter_threshold
        # 全 numpy 向量化：无 Python 层循环
        eligible_np = np.where(priorities >= threshold)[0]

        # 兜底：若合格样本不足，退回全量池
        if len(eligible_np) < batch_size:
            eligible_np = np.arange(self._size, dtype=np.int64)

        elig_prio = priorities[eligible_np]
        elig_prob = elig_prio / (elig_prio.sum() + 1e-12)

        chosen = np.random.choice(eligible_np, size=min(batch_size, len(eligible_np)),
                                  replace=False, p=elig_prob)

        global_prob = priorities / (priorities.sum() + 1e-12)
        weights = self._compute_is_weights(chosen, global_prob, beta)
        return self._pack_batch(chosen, weights)

    def update_priorities(self, indices, new_priorities):
        for idx, pr in zip(indices, new_priorities):
            i = int(idx)
            if 0 <= i < self._size:
                old_pr = self._prio[i]
                td_pr = float(max(pr, 1e-6))
                blended = float(max(
                    (1.0 - self.priority_rho) * td_pr + self.priority_rho * old_pr + self.priority_eps,
                    1e-6,
                ))
                self._prio[i] = blended
                self.buffer[i]["priority"] = blended   # 保持 dict 同步（供外部日志读取）

    def __len__(self):
        return self._size
