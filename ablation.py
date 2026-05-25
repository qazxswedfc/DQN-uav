#!/usr/bin/env python
# coding=utf-8
"""
消融实验：对比不同 PSO–DQN 融合配置下的训练效果与路径指标。

功能概述
--------
- 在受控设置下依次运行 K1（纯 DQN）、K2（全融合）、K3（仅 PRE 预填充）等配置，
  训练后 rollout 路径并与 PSO 基线做长度、平滑度、碰撞等对比。
- ``Config``、路径对比与 RDP 简化从 ``config`` / ``path_metrics`` 直接导入；``train``、
  ``rollout_dqn_greedy``、``prefill_replay_with_pso`` 仍从 ``main`` 解析，避免与 ``main`` 顶层导入形成环。

实现说明
--------
- ``_resolve_main_namespace()``：优先使用已加载的 ``__main__``（脚本直接运行时），否则
  ``importlib.import_module("main")``，保证同一套 ``train`` 实现被复用。
- 各消融臂内部新建独立 ``Config`` 与 ``DQN``，互不污染用户传入的模板配置（模板参数在入口被丢弃）。

调用方式：在 ``main`` 的 ``if __name__ == "__main__"`` 中取消注释 ``run_ablation_experiments`` 即可。
"""
from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np

from Env import Env
from agent import DQN
from config import Config
from path_metrics import compare_paths_quality, rdp_simplify_path
from visualization import plot_compare_3d


def _resolve_main_namespace():
    """返回包含 train、rollout_dqn_greedy、prefill_replay_with_pso 等的 main 模块对象。"""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "train"):
        return main_mod
    return importlib.import_module("main")


def run_ablation_experiments(
    cfg: Any,
    env: Env,
    pso_path: np.ndarray,
    pso_stats: Any,
    *,
    train_eps: int = 500,
    _ns: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    四臂消融实验（诊断 PSO 融合各组件的贡献与副作用）：
    K1: 纯 DQN（无任何 PSO 融合，基线）
    K2: 全融合 DQN（增广状态 + shaping + PRE + FusionResidual）
    K3: 仅 PRE（PSO 示范预填充，无状态扩充/无 shaping/无 FusionResidual）

    Parameters
    ----------
    cfg : Config
        模板配置（当前仅用于保持签名一致；各臂内部新建 Config）
    env, pso_path, pso_stats
        与原先 main 中调用方式一致。
    train_eps
        每条消融臂的训练 episode 数。
    _ns
        可选，注入含 train / Config / compare_paths_quality 等的模块（测试用）。
    """
    del cfg  # 各臂使用独立 Config，避免误改传入模板

    m = _ns if _ns is not None else _resolve_main_namespace()
    train = m.train
    rollout_dqn_greedy = m.rollout_dqn_greedy
    prefill_replay_with_pso = m.prefill_replay_with_pso

    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║  消融实验: K1(纯DQN) | K2(全融合) | K3(仅PRE示范)            ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

    pso_x = pso_path[:, 0].tolist()
    pso_y = pso_path[:, 1].tolist()
    pso_z = pso_path[:, 2].tolist()
    pso_baseline = compare_paths_quality(
        env, pso_x, pso_y, pso_z, pso_x, pso_y, pso_z, "PSO (baseline)"
    )

    def _get_path(
        agent: DQN, train_env: Env, train_cfg: Any, use_pso_path: bool
    ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """训练后取路径：优先 best_x，否则 greedy rollout，最后 RDP 简化。"""
        if len(train_env.best_x) > 0:
            x_, y_, z_ = train_env.best_x, train_env.best_y, train_env.best_z
        else:
            gp = rollout_dqn_greedy(
                agent,
                Env(),
                train_cfg,
                pso_path=(pso_path if use_pso_path else None),
                max_steps=800,
            )
            if gp is not None and len(gp) > 1:
                x_ = gp[:, 0].tolist()
                y_ = gp[:, 1].tolist()
                z_ = gp[:, 2].tolist()
            else:
                return None, None
        xs, ys, zs = rdp_simplify_path(x_, y_, z_, epsilon=1.5)
        arr = np.stack([xs, ys, zs], axis=1)
        name = getattr(train_cfg, "_ablation_name", "DQN")
        return arr, compare_paths_quality(env, xs, ys, zs, pso_x, pso_y, pso_z, name)

    # ── K1: 纯 DQN（基线）────────────────────────────────────────
    print(f"\n[K1] 纯 DQN（无任何 PSO 融合），train_eps={train_eps}...")
    k1_env = Env()
    k1_cfg = Config()
    k1_cfg.train_eps = train_eps
    k1_cfg.state_dim = 3
    k1_cfg.use_pso_state = False
    k1_cfg.use_pso_reward = False
    k1_cfg.lambda_pso = 0.0
    k1_cfg.use_fusion_net = False
    k1_cfg.online_pre_prob = 0.0
    k1_cfg.pso_batch_fraction = 0.0
    k1_cfg.aux_bc_weight = 0.0
    k1_cfg.pso_feature_weight = 0.0
    k1_cfg._ablation_name = "K1-DQN (pure RL)"
    k1_agent = DQN(3, k1_env.action_dim, k1_cfg)
    k1_path_arr = None
    k1_result = None
    try:
        train(k1_cfg, k1_env, k1_agent, pso_path=None)
        k1_path_arr, k1_result = _get_path(k1_agent, k1_env, k1_cfg, False)
        if k1_result:
            print(
                f"[K1] Length={k1_result['length']:.2f}, "
                f"Smooth={k1_result['smooth']:.3f}"
            )
    except (RuntimeError, ValueError, ArithmeticError) as e:
        print(f"[WARN] K1 failed: {e}")

    # ── K2: 全融合 DQN ───────────────────────────────────────────
    print(f"\n[K2] 全融合 DQN（状态+shaping+PRE+Fusion），train_eps={train_eps}...")
    k2_env = Env()
    k2_cfg = Config()
    k2_cfg.train_eps = train_eps
    k2_cfg._ablation_name = "K2-DQN (full fusion)"
    k2_agent = DQN(k2_cfg.state_dim, k2_env.action_dim, k2_cfg)
    k2_path_arr = None
    k2_result = None
    try:
        demo2 = prefill_replay_with_pso(
            k2_agent, Env(), pso_path, k2_cfg, pso_stats=pso_stats, repeat=3
        )
        print(
            f"[K2] PRE: added={demo2['added']}, collisions={demo2['collisions']}"
        )
        train(k2_cfg, k2_env, k2_agent, pso_path=pso_path)
        k2_path_arr, k2_result = _get_path(k2_agent, k2_env, k2_cfg, True)
        if k2_result:
            print(
                f"[K2] Length={k2_result['length']:.2f}, "
                f"Smooth={k2_result['smooth']:.3f}"
            )
    except (RuntimeError, ValueError, ArithmeticError) as e:
        print(f"[WARN] K2 failed: {e}")

    # ── K3: 仅 PRE 示范 ───────────────────────────────────────────
    print(
        f"\n[K3] 仅 PRE 示范（无增广状态/无 shaping/无 FusionResidual），"
        f"train_eps={train_eps}..."
    )
    k3_env = Env()
    k3_cfg = Config()
    k3_cfg.train_eps = train_eps
    k3_cfg.state_dim = 3
    k3_cfg.use_pso_state = False
    k3_cfg.use_pso_reward = False
    k3_cfg.lambda_pso = 0.0
    k3_cfg.use_fusion_net = False
    k3_cfg.online_pre_prob = 0.005
    k3_cfg.pso_batch_fraction = 0.15
    k3_cfg.aux_bc_weight = 0.0
    k3_cfg.pso_feature_weight = 0.0
    k3_cfg._ablation_name = "K3-DQN (PRE-only)"
    k3_agent = DQN(3, k3_env.action_dim, k3_cfg)
    k3_path_arr = None
    k3_result = None
    try:
        demo3 = prefill_replay_with_pso(
            k3_agent, Env(), pso_path, k3_cfg, pso_stats=pso_stats, repeat=3
        )
        print(
            f"[K3] PRE: added={demo3['added']}, collisions={demo3['collisions']}"
        )
        train(k3_cfg, k3_env, k3_agent, pso_path=None)
        k3_path_arr, k3_result = _get_path(k3_agent, k3_env, k3_cfg, False)
        if k3_result:
            print(
                f"[K3] Length={k3_result['length']:.2f}, "
                f"Smooth={k3_result['smooth']:.3f}"
            )
    except (RuntimeError, ValueError, ArithmeticError) as e:
        print(f"[WARN] K3 failed: {e}")

    def _fmt(d: Optional[Dict], key: str) -> str:
        return f"{d[key]:.3f}" if d and key in d else "N/A"

    def _diagnose() -> str:
        if not (k1_result and k2_result and k3_result):
            return "部分臂训练失败，无法得出完整结论"
        l1 = k1_result["length"]
        l2 = k2_result["length"]
        l3 = k3_result["length"]
        lines = []
        if l3 < l1:
            lines.append(
                f"✓ K3({l3:.1f}) < K1({l1:.1f}): PSO 示范样本(PRE)有正收益"
            )
        else:
            lines.append(
                f"✗ K3({l3:.1f}) ≥ K1({l1:.1f}): PSO 示范样本单独未带来收益"
            )
        if l2 < l3:
            lines.append(
                f"✓ K2({l2:.1f}) < K3({l3:.1f}): 状态增广+shaping+FusionResidual 有增量收益"
            )
        elif l2 > l3 * 1.02:
            lines.append(
                f"✗ K2({l2:.1f}) > K3({l3:.1f}): FusionResidual/shaping 引入路径锚定，建议禁用"
            )
        else:
            lines.append("≈ K2 ≈ K3: 融合网络/shaping 无显著影响")
        return "; ".join(lines)

    print(f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║  消融实验总结                                                ║
    ╚══════════════════════════════════════════════════════════════╝
    PSO 基线:        Length={_fmt(pso_baseline, "length")}, Smooth={_fmt(pso_baseline, "smooth")}
    K1 纯DQN:        Length={_fmt(k1_result, "length")}, Smooth={_fmt(k1_result, "smooth")}
    K2 全融合DQN:    Length={_fmt(k2_result, "length")}, Smooth={_fmt(k2_result, "smooth")}
    K3 仅PRE示范:    Length={_fmt(k3_result, "length")}, Smooth={_fmt(k3_result, "smooth")}
    ─────────────────────────────────────────────────────────
    诊断：{_diagnose()}
    """)

    try:

        def _mdict(
            res: Optional[Dict], arr: Optional[np.ndarray]
        ) -> Optional[Dict[str, Any]]:
            if res is None or arr is None:
                return None
            return {
                "Length": float(res["length"]),
                "Smooth": float(res["smooth"]),
                "Steps": int(len(arr)),
                "Collision": int(res["collision"]),
            }

        plot_compare_3d(
            env,
            pso_path=pso_path,
            pso_metrics=pso_baseline,
            dqn_path=k2_path_arr,
            dqn_metrics=_mdict(k2_result, k2_path_arr),
            baseline_dqn_path=k1_path_arr,
            baseline_dqn_metrics=_mdict(k1_result, k1_path_arr),
        )
    except Exception as _ve:
        print(f"[WARN] Ablation visualization failed: {_ve}")

    return {
        "pso": pso_baseline,
        "k1_dqn": k1_result,
        "k2_dqn": k2_result,
        "k3_dqn": k3_result,
        "k1_path": k1_path_arr,
        "k2_path": k2_path_arr,
        "k3_path": k3_path_arr,
    }
