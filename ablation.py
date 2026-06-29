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


# ─────────────────────────────────────────────────────────────────
# A1 / A2 定向诊断消融：找出 ADWPSO-DQN 性能劣化的具体模块
# ─────────────────────────────────────────────────────────────────
def run_diagnosis_ablation(
    env: Env,
    pso_path: np.ndarray,
    ref_metrics: Dict[str, Any],
    *,
    train_eps: int = 1000,
    n_eval: int = 100,
    _ns: Optional[Any] = None,
) -> None:
    """
    针对 ADWPSO-DQN 指标劣于 base DQN 的情况，定向运行两臂消融：

    A1: 关闭 PSO 奖励塑形（lambda_pso=0, use_pso_reward=False），
        保留状态增广 / PRE / 引导动作 —— 排查"PSO 走廊奖励拉偏路径"
    A2: 关闭状态增广（use_pso_state=False, state_dim=3），
        保留 PSO 奖励 / PRE / 引导动作 —— 排查"PSO 特征误导网络"

    每臂训练 train_eps 轮后用 n_eval 次评估取统计指标，
    与传入的 ref_metrics（原始 ADWPSO-DQN 结果）对比打印结论。

    Parameters
    ----------
    env          : 共享环境（仅用于读取起终点、障碍物配置）
    pso_path     : PSO 输出路径
    ref_metrics  : 原始完整 ADWPSO-DQN 的 evaluate_n_rollouts 结果字典
    train_eps    : 每条消融臂训练轮次（建议 800-1200，与主实验保持可比）
    n_eval       : 评估轮次（100 轮已足够统计稳定）
    """
    from pso_features import FULL_STATE_DIM

    m = _ns if _ns is not None else _resolve_main_namespace()
    train_fn = m.train
    prefill_fn = m.prefill_replay_with_pso
    rollout_fn = m.rollout_dqn_greedy
    eval_fn = m.evaluate_n_rollouts

    print("""
╔═══════════════════════════════════════════════════════════════╗
║  A1/A2 定向诊断消融：定位 ADWPSO-DQN 性能劣化原因              ║
╚═══════════════════════════════════════════════════════════════╝""")

    ref_len = float(ref_metrics.get("AvgLength", ref_metrics.get("Length", 0)))
    ref_smo = float(ref_metrics.get("AvgSmooth", ref_metrics.get("Smooth", 0)))
    ref_stp = float(ref_metrics.get("AvgStep",   ref_metrics.get("Steps",  0)))
    print(f"  [REF] 完整 ADWPSO-DQN: Length={ref_len:.2f}  Smooth={ref_smo:.3f}  Steps={ref_stp:.1f}")

    def _train_and_eval(
        arm_name: str,
        cfg_mod_fn,
        *,
        use_pso_state: bool = True,
        pass_pso_to_train: bool = True,
        prefill_repeat: int = 8,
    ) -> Dict[str, Any]:
        """
        创建独立 Config / DQN，训练后评估，返回 metrics 字典。

        Parameters
        ----------
        use_pso_state     : True = 11维状态（含 PSO 特征），False = 3维纯坐标
        pass_pso_to_train : True = 训练时传入 pso_path（启用 PSO 奖励塑形 + sync）
                            False = 传入 None（彻底关闭奖励塑形）
                            注意：两者可以独立组合，实现精确隔离。
        """
        print(f"\n[{arm_name}] 开始训练 (train_eps={train_eps})...", flush=True)
        a_cfg = Config()
        a_cfg.train_eps = train_eps
        cfg_mod_fn(a_cfg)

        a_env = Env()
        s_dim = FULL_STATE_DIM if use_pso_state else 3
        a_cfg.state_dim = s_dim
        a_agent = DQN(s_dim, a_env.action_dim, a_cfg)

        if prefill_repeat > 0:
            try:
                prefill_fn(a_agent, Env(), pso_path, a_cfg, repeat=prefill_repeat)
            except Exception as _e:
                print(f"[{arm_name}] PRE 预填充异常（忽略）: {_e}")
        else:
            print(f"[{arm_name}] 跳过 PSO PRE 预填充")

        train_pso_arg = pso_path if pass_pso_to_train else None
        try:
            train_fn(a_cfg, a_env, a_agent, pso_path=train_pso_arg)
        except Exception as _e:
            print(f"[{arm_name}] 训练失败: {_e}")
            return {}

        print(f"[{arm_name}] 训练完成，开始评估 {n_eval} 轮...", flush=True)
        eval_pso_arg = pso_path if use_pso_state else None
        try:
            mets, _ = eval_fn(
                rollout_fn=lambda e: rollout_fn(
                    a_agent, e, a_cfg,
                    pso_path=eval_pso_arg,
                    max_steps=a_cfg.max_steps_per_episode,
                ),
                n_eval=n_eval,
                max_steps=a_cfg.max_steps_per_episode,
            )
            return mets
        except Exception as _e:
            print(f"[{arm_name}] 评估失败: {_e}")
            return {}

    # ── A1：关闭 PSO 奖励塑形，保留 PSO 状态特征 ─────────────────
    # 隔离"奖励 shaping 是否在拉长路径"
    def _a1_mod(c: Config) -> None:
        c.lambda_pso          = 0.0
        c.use_pso_reward      = False
        c.late_lambda_pso_min = 0.0
        c.ablate_no_pso_reward = True

    a1_metrics = _train_and_eval(
        "A1(no-PSO-reward)", _a1_mod,
        use_pso_state=True, pass_pso_to_train=True,
    )

    # ── A2：关闭 PSO 状态特征，保留 PSO 奖励塑形 ─────────────────
    # 【已修复】之前 pass_pso_to_train=False 导致奖励也被关闭，无法单独测试状态特征。
    # 现在 pass_pso_to_train=True：env.pso_path 有值，奖励仍然计算；
    # use_pso_state=False：augment_state 只返回 [x,y,z]（3维）。
    def _a2_mod(c: Config) -> None:
        c.use_pso_state      = False
        c.pso_feature_weight = 0.0

    a2_metrics = _train_and_eval(
        "A2(no-PSO-state)", _a2_mod,
        use_pso_state=False, pass_pso_to_train=True,
    )

    # ── A3：缩小走廊半径（corridor_radius: 8→2），保留全部融合 ────
    # 测试"PSO走廊势函数吸引半径过大是否迫使DQN绕远"
    # 原始 corridor_radius=8.0 意味着距 PSO 路径 8 单位内都有正向势能
    # 缩小到 2.0 后，走廊势仅在紧贴路径时才起作用
    def _a3_mod(c: Config) -> None:
        c.corridor_radius = 2.0

    a3_metrics = _train_and_eval(
        "A3(narrow-corridor)", _a3_mod,
        use_pso_state=True, pass_pso_to_train=True,
    )

    # ── A4：关闭引导探索（guidance_prob=0），保留全部其他融合 ────
    # 测试"中期/后期引导动作是否影响路径效率"
    # guidance_base_prob 控制 DQN 训练时以一定概率接受 PSO 动作建议
    # 若 A4 改善则说明 PSO 引导动作在误导 DQN 偏向 PSO 路线
    def _a4_mod(c: Config) -> None:
        c.ablate_no_guidance         = True
        c.guidance_base_prob          = 0.0
        c.guidance_min_prob           = 0.0
        c.late_guidance_base_prob_min = 0.0
        c.late_guidance_min_prob_min  = 0.0

    a4_metrics = _train_and_eval(
        "A4(no-guidance)", _a4_mod,
        use_pso_state=True, pass_pso_to_train=True,
    )

    # ── A5：关闭在线PRE注入（online_pre_prob=0），保留全部其他融合 ─
    # 测试"在线将PSO片段补充进经验池是否引入错误示范"
    # 在中后期训练中，每步以 online_pre_prob 概率把当前 PSO 动作存入 buffer
    # 若 A5 改善则说明在线 PRE 注入了偏离最优路径的示范
    def _a5_mod(c: Config) -> None:
        c.ablate_no_online_pre        = True
        c.online_pre_prob             = 0.0
        c.late_online_pre_prob_min    = 0.0

    a5_metrics = _train_and_eval(
        "A5(no-online-PRE)", _a5_mod,
        use_pso_state=True, pass_pso_to_train=True,
    )

    # ── A6：关闭行为克隆辅助损失（aux_bc=0），保留全部其他融合 ────
    # 测试"BC loss 是否强迫 DQN 模仿 PSO 动作分布，从而走更长路"
    # aux_bc_weight 在早期训练中对 PSO 示范动作加权交叉熵损失
    def _a6_mod(c: Config) -> None:
        c.ablate_no_aux_bc            = True
        c.aux_bc_weight               = 0.0
        c.late_aux_bc_weight_min      = 0.0

    a6_metrics = _train_and_eval(
        "A6(no-aux-BC)", _a6_mod,
        use_pso_state=True, pass_pso_to_train=True,
    )

    # ── A7：关闭初始 PSO 示范预填充 + PSO 回放采样 ───────────────
    # 测试"PSO demonstration 是否把策略锚定到较长的 PSO 路线"。
    # 这是当前图中最可疑的模块：ADWPSO-DQN 路线明显贴近 PSO，但 base DQN 已能走更短直路。
    def _a7_mod(c: Config) -> None:
        c.ablate_no_pso_replay        = True
        c.pso_batch_fraction          = 0.0
        c.late_pso_batch_fraction_min = 0.0

    a7_metrics = _train_and_eval(
        "A7(no-PRE-replay)", _a7_mod,
        use_pso_state=True, pass_pso_to_train=True, prefill_repeat=0,
    )

    # ── 汇总对比 ────────────────────────────────────────────────────
    def _get_sr(m: Dict) -> float:
        """安全获取成功率，返回 [0,1]。"""
        return float(m.get("SuccessRate", 0)) if m else 0.0

    def _get_len(m: Dict, fallback: float = 999.0) -> float:
        """SR>5% 才返回有效长度，否则返回 fallback（避免 0.0 被误判为最短）。"""
        if not m or _get_sr(m) < 0.05:
            return fallback
        return float(m.get("AvgLength", m.get("Length", fallback)))

    def _fmt_m(m: Dict) -> str:
        if not m:
            return "训练失败"
        sr = _get_sr(m) * 100
        if sr < 5.0:
            return f"SR={sr:.1f}% (未收敛，路径指标无效)"
        l  = float(m.get("AvgLength", m.get("Length", 0)))
        s  = float(m.get("AvgSmooth", m.get("Smooth", 0)))
        t  = float(m.get("AvgStep",   m.get("Steps",  0)))
        return f"Length={l:.2f}  Smooth={s:.3f}  Steps={t:.1f}  SR={sr:.1f}%"

    a1_len = _get_len(a1_metrics)
    a2_len = _get_len(a2_metrics)
    a3_len = _get_len(a3_metrics)
    a4_len = _get_len(a4_metrics)
    a5_len = _get_len(a5_metrics)
    a6_len = _get_len(a6_metrics)
    a7_len = _get_len(a7_metrics)

    print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║  全量诊断消融结果汇总（A1-A7）                                        ║
╠══════════════════════════════════════════════════════════════════════╣
║  对照组         被关闭的模块              测试目标                    ║
║  A1             PSO奖励塑形               lambda_pso是否拉长路径       ║
║  A2             PSO状态特征（保留奖励）   状态特征是否误导网络          ║
║  A3             走廊半径8→2              走廊势过宽是否导致绕行         ║
║  A4             引导探索(guidance_prob)  PSO引导动作是否拉偏策略        ║
║  A5             在线PRE注入              在线PSO片段是否引入噪声示范     ║
║  A6             行为克隆辅助损失(BC)     BC loss是否迫使模仿PSO路线     ║
║  A7             初始PRE+PSO回放采样       PSO示范是否锚定长路径          ║
╚══════════════════════════════════════════════════════════════════════╝
  [base DQN]               Length=161.19  (目标基准)
  [REF 完整融合]            {_fmt_m(ref_metrics)}
  [A1 无PSO奖励]            {_fmt_m(a1_metrics)}
  [A2 无PSO状态+保留奖励]   {_fmt_m(a2_metrics)}
  [A3 走廊半径=2]           {_fmt_m(a3_metrics)}
  [A4 无引导探索]           {_fmt_m(a4_metrics)}
  [A5 无在线PRE]            {_fmt_m(a5_metrics)}
  [A6 无BC辅助损失]         {_fmt_m(a6_metrics)}
  [A7 无PRE/PSO回放]        {_fmt_m(a7_metrics)}
──────────────────────────────────────────────────────────────────────""")

    # ── 自动诊断（仅在 SR>5% 时比较长度）──────────────────────────
    diag_lines = []

    def _cmp(name: str, arm_len: float, arm_metrics: Dict) -> str:
        sr = _get_sr(arm_metrics) * 100
        if sr < 5.0:
            return f"✗ {name}: SR={sr:.1f}%，未收敛，结果无效"
        diff_pct = (arm_len - ref_len) / (ref_len + 1e-6) * 100
        if arm_len < ref_len * 0.97:
            return (f"✓ {name}({arm_len:.1f}) 比 REF({ref_len:.1f}) 短 {-diff_pct:.1f}%"
                    "  ← 该模块有负贡献，去除后显著改善")
        elif arm_len < ref_len:
            return f"≈ {name}({arm_len:.1f}) 比 REF({ref_len:.1f}) 略短 {-diff_pct:.1f}%，轻微负面"
        else:
            return f"✗ {name}({arm_len:.1f}) ≥ REF({ref_len:.1f})，该模块不是主因"

    diag_lines.append(_cmp("A1 无PSO奖励",     a1_len, a1_metrics))
    diag_lines.append(_cmp("A2 无PSO状态",     a2_len, a2_metrics))
    diag_lines.append(_cmp("A3 走廊半径=2",    a3_len, a3_metrics))
    diag_lines.append(_cmp("A4 无引导探索",    a4_len, a4_metrics))
    diag_lines.append(_cmp("A5 无在线PRE",     a5_len, a5_metrics))
    diag_lines.append(_cmp("A6 无BC辅助损失",  a6_len, a6_metrics))
    diag_lines.append(_cmp("A7 无PRE/PSO回放", a7_len, a7_metrics))

    all_arms = [
        ("REF", ref_len), ("A1", a1_len), ("A2", a2_len),
        ("A3", a3_len),   ("A4", a4_len), ("A5", a5_len), ("A6", a6_len),
        ("A7", a7_len),
    ]
    valid_arms = [(nm, ln) for nm, ln in all_arms if ln < 990]
    if valid_arms:
        best_arm = min(valid_arms, key=lambda x: x[1])
        diag_lines.append(f"\n★ 有效臂中路径最短：{best_arm[0]}（Length={best_arm[1]:.2f}）")
        suggestions = {
            "A1": "  → 建议：config.py 中将 lambda_pso 从 0.04 降为 0 或 0.01",
            "A2": "  → 建议：检查 pso_features.py 特征计算或降低 pso_feature_weight",
            "A3": "  → 建议：config.py 中将 corridor_radius 从 8.0 降至 2.0",
            "A4": "  → 建议：fusion_schedule.py 中将 guidance_prob 全程设为 0",
            "A5": "  → 建议：config.py 中将 online_pre_prob 设为 0",
            "A6": "  → 建议：agent.py / fusion_schedule.py 中将 aux_bc 系数设为 0",
            "A7": "  → 建议：降低或取消 PSO PRE 预填充与 pso_batch_fraction，用成功RL轨迹替代示范回放",
        }
        if best_arm[0] in suggestions:
            diag_lines.append(suggestions[best_arm[0]])

    for line in diag_lines:
        print(f"  {line}")
    print()
