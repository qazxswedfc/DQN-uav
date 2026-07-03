#!/usr/bin/env python
# coding=utf-8
"""
ADWPSO-DQN 程序入口与训练主循环。

功能概述
--------
- 组装 PSO3D 规划路径、可选 DQN 训练、训练曲线与 3D 路径对比可视化。
- 将「配置 / 路径指标 / 融合调度 / 示范回放」拆至独立模块，本文件聚焦训练循环与脚本流程。

实现说明
--------
- ``train``：按 episode 驱动环境交互，调用 ``fusion_schedule`` 中的阶段调度、状态增广、
  导引决策与在线 PRE 链式注入；回合末软更新目标网络。
- ``rollout_dqn_greedy``：固定贪心策略 rollout，供未成功到达终点时的可视化备选路径。
- ``if __name__ == "__main__"``：设置随机种子、运行 PSO、可选 DQN 预填充与训练、指标汇总后绘图。

相关模块：``config``、``path_metrics``、``fusion_schedule``、``replay_demo``、``visualization``、``ablation``。
"""
import math
import os
import random
from collections import deque

import numpy as np
import torch

from Env import Env
from agent import DQN
from baseDQN import (
    BaseDQN,
    rollout_base_greedy,
    train_base_dqn,
    vanilla_config_from,
)
from ablation import run_ablation_experiments, run_diagnosis_ablation
from config import Config
from fusion_schedule import (
    apply_stage_schedule,
    augment_state,
    guidance_on,
    push_online_pre_chain,
    replay_source_ratio,
    sync_env_pso,
    unpack_step_result,
)
from path_metrics import (
    check_path_collision,
    is_discrete_continuous_path,
    path_length_3d,
    path_smoothness_3d,
)
from pso3D import PSO3D
from replay_demo import compute_trajectory_quality_score, prefill_replay_with_pso
from visualization import plot_compare_3d, plot_iteration_curves, plot_training_curves, print_iteration_summary, plot_metrics_dashboard


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"#针对macOs

'''''
DQN训练函数,
'''
def train(cfg, env, agent, pso_path: np.ndarray = None):
    """
    Training with PSO state/reward fusion, mixed replay, online PRE injection.
    """
    rewards = []
    # 论文口径成功：到达终点 + 无碰撞 + 未超时
    success_log = []
    collision_log = []  # 每个 episode 是否发生过碰撞（1/0）
    q_val_log = []  # 每个 episode 的平均 Q 值
    path_length_log = []  # 每个成功 episode 的路径长度（失败时为 None）
    smooth_log = []       # 每个成功 episode 的平滑度（失败时为 None）
    step_log = []         # 每个 episode 的步数（含失败/超时）
    BestIters = math.inf
    best_goal_dist = float("inf")
    count = 0
    visit = []
    best_episode = -1
    online_pre_total = 0
    collision_eps = 0
    timeout_eps = 0
    guidance_considered = 0
    guidance_applied = 0
    prev_stage = None
    n_step = max(1, int(getattr(cfg, "n_step", 1)))
    best_model_window = max(20, int(getattr(cfg, "best_model_window", 100)))
    best_model_min_episodes = max(1, int(getattr(cfg, "best_model_min_episodes", 300)))
    enable_early_stop = bool(getattr(cfg, "enable_early_stop", True))
    early_stop_min_episodes = max(
        best_model_min_episodes, int(getattr(cfg, "early_stop_min_episodes", 900))
    )
    early_stop_patience = max(50, int(getattr(cfg, "early_stop_patience", 450)))
    best_score = -float("inf")
    best_score_episode = -1
    best_ckpt = None
    no_improve_count = 0
    trained_episodes = 0

    def _clone_state_dict(m):
        # 保留在原设备上克隆，避免 MPS/CUDA → CPU 时 load_state_dict 触发 device mismatch
        return {k: v.detach().clone() for k, v in m.state_dict().items()}

    sync_env_pso(env, pso_path, cfg)

    pso_ref_length = (
        path_length_3d(
            pso_path[:, 0].tolist(), pso_path[:, 1].tolist(), pso_path[:, 2].tolist()
        )
        if pso_path is not None
        else 200.0
    )
    pso_ref_smooth = (
        path_smoothness_3d(
            pso_path[:, 0].tolist(), pso_path[:, 1].tolist(), pso_path[:, 2].tolist()
        )
        if pso_path is not None
        else 5.0
    )
    # DQN 几何路径长度最优记录（欧氏距离，与 PSO 路径长度同口径比较）
    best_ep_length = float("inf")

    for i_episode in range(cfg.train_eps):
        # IS beta 从 0.4 线性退火到 1.0（随训练进度修正 PER 偏差）
        _is_beta = 0.4 + 0.6 * float(i_episode) / max(float(cfg.train_eps) - 1, 1)
        stage = apply_stage_schedule(cfg, env, i_episode)

        # 当 DQN 几何路径长度已超越 PSO 时关闭 guidance（按欧氏长度比较，避免步长尺度混淆）
        # 原逻辑比较 step 数会在第一次成功时误触发（DQN scale-5 步数远少于 PSO scale-1 步数）
        if best_ep_length < pso_ref_length and cfg.guidance_base_prob > 0.0:
            cfg.guidance_base_prob = 0.0
            cfg.guidance_min_prob  = 0.0

        if stage != prev_stage:
            print(
                "[Stage] {} @episode {}: lambda_pso={:.3f}, online_pre_prob={:.3f}, "
                "pso_batch_fraction={:.2f}, aux_bc={:.3f}, guidance_prob=[{:.2f}->{:.2f}], risk_only={}".format(
                    stage,
                    i_episode + 1,
                    cfg.lambda_pso,
                    cfg.online_pre_prob,
                    cfg.pso_batch_fraction,
                    cfg.aux_bc_weight,
                    cfg.guidance_base_prob,
                    cfg.guidance_min_prob,
                    cfg.guidance_risk_only,
                )
            )
            prev_stage = stage

        raw = env.reset()
        state = augment_state(env, pso_path, raw, cfg)
        done = False
        timed_out = False
        episode_collision = False
        ep_reward = 0
        iter = 1
        episode_indices = []
        nstep_queue = deque()

        def _push_nstep_ready(force_flush: bool = False):
            pushed = []
            while nstep_queue and (force_flush or len(nstep_queue) >= n_step):
                horizon = min(n_step, len(nstep_queue))
                R = 0.0
                done_n = False
                next_s_n = nstep_queue[horizon - 1][3]
                for k in range(horizon):
                    _, _, r_k, next_s_k, d_k = nstep_queue[k]
                    R += (cfg.gamma ** k) * float(r_k)
                    next_s_n = next_s_k
                    if bool(d_k):
                        done_n = True
                        horizon = k + 1
                        break
                s0, a0, _, _, _ = nstep_queue[0]
                idx = agent.memory.push(
                    s0,
                    int(a0),
                    float(R),
                    next_s_n,
                    bool(done_n),
                    source="rl",
                    guide_action=None,
                    quality_score=0.0,
                    priority=0.5,
                )
                pushed.append(int(idx))
                nstep_queue.popleft()
                if (not force_flush) and len(nstep_queue) < n_step:
                    break
            return pushed

        while not done:
            visit.append([env.x, env.y])

            use_guide = guidance_on(agent, cfg, env)
            # ACOG-DQN 核心：探索分支 PSO 引导（与 greedy 分支引导用不同条件控制）
            # guidance_base_prob 由 apply_stage_schedule 按 episode 数衰减（不受帧数影响）
            # 因此在大量 timeout episode 快速消耗帧数时，探索引导仍可有效覆盖 ep 0-800
            _d_goal = math.sqrt(
                (env.x - env.target_x) ** 2
                + (env.y - env.target_y) ** 2
                + (env.z - env.target_z) ** 2
            )
            _use_pso_explore = (
                float(getattr(cfg, "guidance_base_prob", 0.0)) > 0.0
                and _d_goal > float(getattr(cfg, "guidance_goal_cutoff", 15.0))
            )
            action = agent.action_selection(
                state.tolist(), env, use_pso_guidance=use_guide,
                use_pso_exploration=_use_pso_explore
            )
            meta = getattr(agent, "last_action_meta", {})
            if bool(meta.get("guidance_considered", False)):
                guidance_considered += 1
            if bool(meta.get("guidance_applied", False)):
                guidance_applied += 1

            raw1, reward, done = unpack_step_result(env.step(action))
            state1 = augment_state(env, pso_path, raw1, cfg)
            if bool(getattr(env, "last_step_collision", False)) or float(reward) == float(env.collision_penalty):
                episode_collision = True

            if iter > int(getattr(cfg, "max_steps_per_episode", 1500)):
                # 仅终止当前回合，继续后续训练；避免提前结束整个训练流程
                timed_out = True
                timeout_eps += 1
                done = True
                ep_reward -= 20.0
                break

            count += 1
            ep_reward += reward

            nstep_queue.append(
                (
                    state.tolist(),
                    int(action),
                    float(reward),
                    state1.tolist(),
                    bool(done),
                )
            )
            episode_indices.extend(_push_nstep_ready(force_flush=False))

            if pso_path is not None and random.random() < float(getattr(cfg, "online_pre_prob", 0.0)):
                online_pre_total += push_online_pre_chain(
                    agent,
                    env,
                    pso_path,
                    cfg,
                    (float(env.x), float(env.y), float(env.z)),
                    n_steps=1,
                )

            state = state1
            if iter % 8 == 0:
                agent.update_net(env, is_beta=_is_beta)
            iter += 1

        episode_indices.extend(_push_nstep_ready(force_flush=True))

        visit.append([env.target_x, env.target_y])

        # 记录最优轨迹：优先到达目标；否则保留“离目标最近且无碰撞”的轨迹
        cur_goal_dist = env.distance3(env.x, env.y, env.z, env.target_x, env.target_y, env.target_z)
        reached_goal = done and (env.x, env.y, env.z) == (env.target_x, env.target_y, env.target_z)
        collided = bool(episode_collision)
        if collided:
            collision_eps += 1
        success = bool(reached_goal and (not collided) and (not timed_out))

        if success:
            ep_length = path_length_3d(env.x_g, env.y_g, env.z_g)
            ep_smooth = path_smoothness_3d(env.x_g, env.y_g, env.z_g)
            quality = compute_trajectory_quality_score(ep_length, ep_smooth, 0, pso_ref_length, pso_ref_smooth)
            ep_continuous = is_discrete_continuous_path(env.x_g, env.y_g, env.z_g)
            path_length_log.append(float(ep_length))
            smooth_log.append(float(ep_smooth))

            if ep_continuous and iter < BestIters:
                BestIters = iter
                best_episode = i_episode
                env.best_x = env.x_g.copy()
                env.best_y = env.y_g.copy()
                env.best_z = env.z_g.copy()
                best_goal_dist = 0.0
            # 同步更新几何路径长度最优记录（用于 guidance 关闭判断，与 PSO 同口径）
            if ep_continuous and float(ep_length) < best_ep_length:
                best_ep_length = float(ep_length)
            if episode_indices and hasattr(agent.memory, "update_priorities"):
                n = len(episode_indices)
                tail_scale = float(getattr(cfg, "success_replay_tail_boost", 1.60))
                head_boost = float(getattr(cfg, "success_replay_boost", 1.25))
                # F: 路径长度优于PSO参考时给额外优先级加成，强化"短路径"样本的复用
                if ep_length < pso_ref_length:
                    length_ratio = float(np.clip(pso_ref_length / (ep_length + 1e-6), 1.0, 1.5))
                    head_boost = head_boost * length_ratio
                ramp = np.linspace(1.0, max(tail_scale, 1.0), n, dtype=float)
                new_pr = (head_boost * ramp).tolist()
                agent.memory.update_priorities(episode_indices, new_pr)
        else:
            # 没到终点时也保留“当前最接近目标”的连续轨迹，避免无 DQN 路线可视化
            if bool(getattr(cfg, "keep_best_partial_path", True)) and len(env.x_g) > 1:
                tail_x, tail_y, tail_z = env.x_g[-1], env.y_g[-1], env.z_g[-1]
                tail_goal_dist = env.distance3(
                    tail_x, tail_y, tail_z, env.target_x, env.target_y, env.target_z
                )
                ep_continuous = is_discrete_continuous_path(env.x_g, env.y_g, env.z_g)
                if ep_continuous and tail_goal_dist < best_goal_dist:
                    best_goal_dist = float(tail_goal_dist)
                    best_episode = i_episode
                    env.best_x = env.x_g.copy()
                    env.best_y = env.y_g.copy()
                    env.best_z = env.z_g.copy()

            if pso_path is not None:
                online_pre_total += push_online_pre_chain(
                    agent,
                    env,
                    pso_path,
                    cfg,
                    (float(env.x), float(env.y), float(env.z)),
                    n_steps=int(getattr(cfg, "fail_pre_inject", 6)),
                )

        # P0: 每个 episode 末执行目标网络更新 + 学习率余弦退火
        # 硬更新（每 target_update 步完全复制）：与 ACOG-DQN/PSO-DQN 论文一致，
        # 比软更新（每步微量更新）更稳定，两次更新间 target 保持固定不随 policy 漂移
        if (i_episode + 1) % cfg.target_update == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
        agent.step_lr_scheduler()

        if (i_episode + 1) % 50 == 0 or i_episode == 0:
            guide_rate = (
                float(guidance_applied) / float(guidance_considered)
                if guidance_considered > 0
                else 0.0
            )
            print(
                "episode:{}/{}, stage:{}, Reward:{:.1f}, iters:{}, timeout:{}, BestIter:{}, guide_accept:{:.2f}, replay:{}".format(
                    i_episode + 1,
                    cfg.train_eps,
                    cfg.current_stage,
                    ep_reward,
                    iter,
                    timed_out,
                    BestIters if BestIters != math.inf else "N/A",
                    guide_rate,
                    replay_source_ratio(agent),
                )
            )
        rewards.append([ep_reward, iter])
        success_log.append(1 if success else 0)
        collision_log.append(1 if collided else 0)
        q_val_log.append(agent.flush_episode_q())
        step_log.append(iter - 1)
        if not success:
            path_length_log.append(None)
            smooth_log.append(None)

        trained_episodes = i_episode + 1
        if trained_episodes >= best_model_min_episodes and len(success_log) >= best_model_window:
            win_success = float(np.mean(success_log[-best_model_window:]))
            win_collision = float(np.mean(collision_log[-best_model_window:]))
            win_success_steps = [
                float(s)
                for s, ok in zip(step_log[-best_model_window:], success_log[-best_model_window:])
                if int(ok) == 1
            ]
            win_step = (
                float(np.mean(win_success_steps))
                if win_success_steps
                else float(getattr(cfg, "max_steps_per_episode", 500))
            )
            # score 越大越好：优先成功率，其次碰撞率和成功步数效率
            score = 100.0 * win_success - 20.0 * win_collision - 0.05 * win_step
            if score > best_score + 1e-6:
                best_score = score
                best_score_episode = i_episode
                best_ckpt = {
                    "policy": _clone_state_dict(agent.policy_net),
                    "target": _clone_state_dict(agent.target_net),
                }
                no_improve_count = 0
            else:
                no_improve_count += 1

            if (
                enable_early_stop
                and trained_episodes >= early_stop_min_episodes
                and no_improve_count >= early_stop_patience
            ):
                print(
                    f"[EarlyStop] episode={trained_episodes}, "
                    f"best_window_score={best_score:.3f} @episode {best_score_episode + 1}, "
                    f"patience={early_stop_patience}"
                )
                break

    print("Complete training！")
    if best_ckpt is not None:
        try:
            agent.policy_net.load_state_dict(best_ckpt["policy"])
            agent.target_net.load_state_dict(best_ckpt["target"])
            print(
                f"[Checkpoint] restored best model from episode {best_score_episode + 1} "
                f"(window={best_model_window}, score={best_score:.3f})"
            )
        except Exception as _ckpt_err:
            print(f"[Checkpoint] restore failed (model kept as-is): {_ckpt_err}")
    print(
        f"Best episode: {best_episode}, Best iterations: {BestIters}, Best goal distance: {best_goal_dist:.3f}"
    )
    print(f"[Train] collision episodes: {collision_eps}/{trained_episodes}")
    print(f"[Train] timeout episodes: {timeout_eps}/{trained_episodes}")
    print(f"[Fusion] Online PRE transitions (approx): {online_pre_total}")
    np.save("T.npy", visit)
    return {
        "rewards": rewards,
        "success_log": success_log,
        "collision_log": collision_log,
        "q_val_log": q_val_log,
        "path_length_log": path_length_log,
        "smooth_log": smooth_log,
        "step_log": step_log,
        "pso_ref_length": pso_ref_length,
        "pso_ref_smooth": pso_ref_smooth,
        "trained_episodes": trained_episodes,
        "best_score_episode": best_score_episode + 1 if best_score_episode >= 0 else None,
    }




def rollout_dqn_greedy(
    agent: DQN,
    env: Env,
    cfg: Config,
    pso_path: np.ndarray = None,
    max_steps: int = 1200,
) -> np.ndarray:
    """贪心 rollout；返回路径点 (T,3) 仅 xyz，供可视化。"""
    sync_env_pso(env, pso_path, cfg)#同步环境与PSO路径
    raw = env.reset()
    state = augment_state(env, pso_path, raw, cfg)#状态增广
    path = [np.array(state[:3], dtype=float)]
    for _ in range(max_steps):
        action = agent.greedy_action(state.tolist(), env)#贪心动作选择，选择Q值最大的动作
        raw_next, reward, done = unpack_step_result(env.step(action))
        state = augment_state(env, pso_path, raw_next, cfg)
        path.append(np.array(state[:3], dtype=float))
        if done:
            break
    return np.asarray(path, dtype=float)


def evaluate_n_rollouts(
    rollout_fn,
    n_eval: int = 300,
    max_steps: int = 500,
):
    """
    标准评估函数 —— 对齐论文口径指标：
      - Number of Success    : n_eval 次中无碰撞、未超时、到达目标的次数
      - Average Moving Step  : 仅成功回合的步数均值（步数越少路径越短）
      - Average Path Length  : 仅成功回合的欧氏路径长度均值
      - Average Smoothness   : 仅成功回合的平滑度均值（越小越平滑）

    Parameters
    ----------
    rollout_fn : callable(env) -> np.ndarray
        接受一个已重置的 Env，返回路径点数组 (T, 3)；由调用方闭包注入 agent/cfg/pso_path。
    n_eval : int
        评估总轮次，论文常用 300。
    max_steps : int
        单次 rollout 最大步数上限，与 max_steps_per_episode 对齐。

    Returns
    -------
    metrics : dict
        包含 SuccessCount / SuccessRate / AvgStep / AvgLength / AvgSmooth /
        Steps / Length / Smooth（兼容旧字段名）以及 Collision 字段。
    rep_path_arr : np.ndarray | None
        代表路径（成功中步数最少的一条）。
    """
    success_steps, success_lengths, success_smooths = [], [], []
    all_steps = []
    n_success = 0
    n_collision = 0
    best_steps = math.inf
    rep_path_arr = None
    n_eval = max(1, int(n_eval))

    print(f"[Eval] 开始评估 {n_eval} 轮...", flush=True)
    for i in range(n_eval):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"[Eval] {i+1}/{n_eval}  success={n_success}  collision={n_collision}", flush=True)
        eval_env = Env()
        try:
            path_arr = rollout_fn(eval_env)
        except Exception:
            continue
        if path_arr is None or len(path_arr) <= 1:
            continue

        x = path_arr[:, 0].tolist()
        y = path_arr[:, 1].tolist()
        z = path_arr[:, 2].tolist()
        cur_steps = int(max(len(x) - 1, 0))
        all_steps.append(cur_steps)

        reached = (
            abs(float(x[-1]) - eval_env.target_x) < 1e-6
            and abs(float(y[-1]) - eval_env.target_y) < 1e-6
            and abs(float(z[-1]) - eval_env.target_z) < 1e-6
        )
        collided, _ = check_path_collision(eval_env, x, y, z)
        timed_out = cur_steps >= max_steps

        if collided:
            n_collision += 1

        if reached and not collided and not timed_out:
            n_success += 1
            ln = float(path_length_3d(x, y, z))
            sm = float(path_smoothness_3d(x, y, z))
            success_steps.append(cur_steps)
            success_lengths.append(ln)
            success_smooths.append(sm)
            if cur_steps < best_steps:
                best_steps = cur_steps
                rep_path_arr = path_arr

    avg_step   = float(np.mean(success_steps))   if success_steps   else 0.0
    avg_length = float(np.mean(success_lengths)) if success_lengths else 0.0
    avg_smooth = float(np.mean(success_smooths)) if success_smooths else 0.0

    print(f"[Eval] 完成 {n_eval} 轮评估 → success={n_success}/{n_eval}  "
          f"SR={n_success/n_eval*100:.1f}%  AvgStep={avg_step:.1f}  "
          f"AvgLen={avg_length:.2f}  Collision={n_collision}", flush=True)
    metrics = {
        "SuccessCount":  n_success,
        "SuccessRate":   float(n_success) / max(n_eval, 1),
        "AvgStep":       avg_step,
        "AvgLength":     avg_length,
        "AvgSmooth":     avg_smooth,
        "Collision":     n_collision,
        # 兼容旧字段名
        "Steps":         int(round(avg_step)),
        "Length":        avg_length,
        "Smooth":        avg_smooth,
    }
    return metrics, rep_path_arr


def _evaluate_greedy_rollouts(
    rollout_fn,
    n_eval: int = 20,
):
    """向后兼容包装，内部直接调用 evaluate_n_rollouts。"""
    metrics, rep_path_arr = evaluate_n_rollouts(rollout_fn, n_eval=n_eval)
    return metrics, rep_path_arr


if __name__ == "__main__":
    cfg = Config()
    # _mps_ok = bool(
    #     getattr(torch.backends, "mps", None)
    #     and torch.backends.mps.is_available()
    # )
    # print(
    #     f"[Torch] DQN 网络 device={cfg.device} | CUDA={torch.cuda.is_available()} | "
    #     f"MPS={_mps_ok}\n"
    # )
    print(f"开始训练PSO-DQN算法.....")

    random.seed(1)#设置随机种子，固定随机性，提高复线实验能力，主要用于PSO路径生成
    np.random.seed(1)#设置随机种子
    torch.manual_seed(1)#设置随机种子
    env = Env()

    # n_waypoints=None：按起终点距离自适应估计 waypoint 数量。
    # 为了让展示指标与适应度统计口径一致，这里关闭输出阶段的额外简化。
    pso = PSO3D(env, num_particles=40, n_waypoints=None)
    pso_path, pso_stats = pso.optimize(max_iter=500, simplify_output=False)#最大迭代次数150
    # pso_path: np.ndarray, shape (n_waypoints, 3)

    # ── 迭代过程：控制台摘要 + 曲线图 ────────────────────────────
    # print_iteration_summary(pso_stats, print_every=10)
    # plot_iteration_curves(pso_stats, title="PSO Optimization Progress")

    # ── 把 PSO 路径拆成列表（供 check_path_collision 使用）────────
    pso_x = pso_path[:, 0].tolist()
    pso_y = pso_path[:, 1].tolist()
    pso_z = pso_path[:, 2].tolist()

    #检查PSO路径是否碰撞、长度、平滑度
    pso_collision, _ = check_path_collision(env, pso_x, pso_y, pso_z)
    pso_metrics = {
        "Length": float(path_length_3d(pso_x, pso_y, pso_z)),
        "Smooth": float(path_smoothness_3d(pso_x, pso_y, pso_z)),
        "Steps": int(max(len(pso_path) - 1, 0)),
        "Collision": int(pso_collision),
    }

    # 2) 教科书 Vanilla DQN 基线（无 PSO 融合）
    # ADWPSO_RUN_BASE_DQN=0 可完全跳过基线阶段（不训练、不评估）
    # ADWPSO_SKIP_BASEDQN=1 则在启用基线阶段时优先尝试读取缓存
    import json as _json
    _BASE_CACHE = os.path.join(os.path.dirname(__file__), "basedqn_cache.json")
    _SKIP_BASE  = os.environ.get("ADWPSO_SKIP_BASEDQN", "0").strip() == "1"
    RUN_BASE_DQN = bool(getattr(cfg, "run_base_dqn", True))

    base_path_arr = None
    base_metrics = {"Length": 0.0, "Smooth": 0.0, "Steps": 0, "Collision": 0}

    _cache_loaded = False
    if RUN_BASE_DQN and _SKIP_BASE and os.path.isfile(_BASE_CACHE):
        try:
            _cached = _json.loads(open(_BASE_CACHE).read())
            base_metrics  = _cached.get("metrics", base_metrics)
            _path_list = _cached.get("path", None)
            base_path_arr  = np.array(_path_list) if _path_list else None
            _cache_loaded  = True
            print(
                f"\n[BaseDQN] 已加载缓存结果（跳过训练）：{_BASE_CACHE}\n"
                f"[BaseDQN][Cache] AvgLength={base_metrics.get('AvgLength', 0):.2f}  "
                f"SR={base_metrics.get('SuccessRate', 0)*100:.1f}%"
            )
        except Exception as _ce:
            print(f"[BaseDQN] 缓存读取失败（将重新训练）: {_ce}")

    if RUN_BASE_DQN and (not _cache_loaded):
        try:
            print(f"\n{'=' * 6}训练 Vanilla DQN 基线（baseDQN.py）{'=' * 6}")
            base_cfg = vanilla_config_from(cfg)
            print(
                f"[BaseDQN] train_eps={base_cfg.train_eps} "
                f"(ADWPSO-DQN train_eps={cfg.train_eps}), "
                f"epsilon_decay={base_cfg.epsilon_decay:.0f}"
            )
            base_env = Env()
            base_agent = BaseDQN(cfg.state_dim, base_env.action_dim, base_cfg)
            train_base_dqn(base_cfg, base_env, base_agent)

            _EVAL_N = 300
            base_metrics, base_path_arr = evaluate_n_rollouts(
                rollout_fn=lambda e: rollout_base_greedy(base_agent, e, max_steps=cfg.max_steps_per_episode),
                n_eval=_EVAL_N,
                max_steps=cfg.max_steps_per_episode,
            )
            if base_path_arr is not None and len(base_path_arr) > 1:
                print(
                    f"[BaseDQN][Eval-{_EVAL_N}] "
                    f"SuccessCount={base_metrics['SuccessCount']}/{_EVAL_N}  "
                    f"SuccessRate={base_metrics['SuccessRate']*100:.1f}%  "
                    f"AvgStep(success)={base_metrics['AvgStep']:.1f}  "
                    f"AvgLength={base_metrics['AvgLength']:.2f}  "
                    f"Collision={base_metrics['Collision']}"
                )
                # 保存缓存，下次可用 ADWPSO_SKIP_BASEDQN=1 跳过
                try:
                    _json.dump(
                        {"metrics": {k: (v.item() if hasattr(v, "item") else v)
                                     for k, v in base_metrics.items()},
                         "path": base_path_arr.tolist()},
                        open(_BASE_CACHE, "w"),
                    )
                    print(f"[BaseDQN] 结果已缓存至 {_BASE_CACHE}")
                except Exception as _se:
                    print(f"[BaseDQN] 缓存写入失败（忽略）: {_se}")
            else:
                print("[BaseDQN] no valid greedy rollout path for visualization.")
        except Exception as e:
            print(f"[WARN] Base DQN stage failed: {e}")
    elif not RUN_BASE_DQN:
        print("[BaseDQN] 已关闭（ADWPSO_RUN_BASE_DQN=0），跳过基线训练与评估。")

    # 3) ADWPSO-DQN（创新融合算法）
    RUN_DQN = True  # ← 改为 True：使用 PSO demonstration 引导 DQN

    dqn_path_arr = None  # DQN路径数组
    dqn_metrics = {"Length": 0.0, "Smooth": 0.0, "Steps": 0, "Collision": 0}

    if RUN_DQN:
        try:
            dqn_env = Env()
            agent = DQN(cfg.state_dim, dqn_env.action_dim, cfg)
            # _p0 = next(agent.policy_net.parameters(), None)#获取策略网络参数
            # if _p0 is not None:
            #     print(f"[Torch] policy_net 参数所在设备: {_p0.device}（应与 {cfg.device} 一致）")

            demo_stats = prefill_replay_with_pso(agent, Env(), pso_path, cfg, repeat=8)#预填充经验回放池，repeat=8增强PSO示范样本占比
            print(
                f"{'=' * 6}将PSO路径填入经验回放池{'=' * 6}\n"
                f"[PSO->Replay] actions={demo_stats['actions']} added={demo_stats['added']} "
                f"collisions={demo_stats['collisions']} buffer={len(agent.memory)}",
                sep="",
            )
            
            #执行train函数，训练DQN，返回奖励、成功率、Q值
            train_result = train(cfg, dqn_env, agent, pso_path=pso_path)
            _train_rewards = train_result["rewards"]
            _train_success = train_result["success_log"]
            _train_collision = train_result["collision_log"]
            _train_q = train_result["q_val_log"]
            _train_path_len = train_result.get("path_length_log", [])
            _train_smooth = train_result.get("smooth_log", [])
            _train_steps = train_result.get("step_log", [])
            _pso_ref_len = train_result.get("pso_ref_length", None)
            _pso_ref_smooth = train_result.get("pso_ref_smooth", None)

            _EVAL_N = 300
            dqn_metrics, dqn_path_arr = evaluate_n_rollouts(
                rollout_fn=lambda e: rollout_dqn_greedy(agent, e, cfg, pso_path=pso_path,
                                                        max_steps=cfg.max_steps_per_episode),
                n_eval=_EVAL_N,
                max_steps=cfg.max_steps_per_episode,
            )
            if dqn_path_arr is not None and len(dqn_path_arr) > 1:
                print(
                    f"[ADWPSO-DQN][Eval-{_EVAL_N}] "
                    f"SuccessCount={dqn_metrics['SuccessCount']}/{_EVAL_N}  "
                    f"SuccessRate={dqn_metrics['SuccessRate']*100:.1f}%  "
                    f"AvgStep(success)={dqn_metrics['AvgStep']:.1f}  "
                    f"AvgLength={dqn_metrics['AvgLength']:.2f}  "
                    f"Collision={dqn_metrics['Collision']}"
                )
            else:
                print("[DQN] No valid greedy rollout path for visualization.")
        except Exception as e:
            # DQN 失败时不中断，仍然展示 PSO 路径图。
            print(f"[WARN] DQN stage failed, fallback to PSO-only visualization: {e}")

    import datetime as _dt
    _ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    if RUN_DQN and "train_result" in dir():
        try:
            _base_compare = None
            if RUN_BASE_DQN and "base_agent" in dir():
                try:
                    _base_compare = {
                        "base DQN": {
                            "q": getattr(base_agent, "_ep_q_history", []),
                            "sr": getattr(base_agent, "_ep_success_history", []),
                        }
                    }
                except Exception:
                    _base_compare = None

            _tc_path = f"training_curves_{_ts}.png"
            print(f"[Plot] 正在生成训练曲线图 → {_tc_path}", flush=True)
            plot_training_curves(
                _train_rewards,
                q_val_log=_train_q,
                success_log=_train_success,
                algorithm_name="ADWPSO-DQN",
                smooth_window=max(10, cfg.train_eps // 50),
                save_path=_tc_path,
            )
        except Exception as _e:
            print(f"[WARN] plot_training_curves failed: {_e}")

        try:
            _dash_path = f"metrics_dashboard_{_ts}.png"
            print(f"[Plot] 正在生成指标面板图 → {_dash_path}", flush=True)
            plot_metrics_dashboard(
                path_length_log=_train_path_len,
                smooth_log=_train_smooth,
                step_log=_train_steps,
                success_log=_train_success,
                pso_ref_length=_pso_ref_len,
                pso_ref_smooth=_pso_ref_smooth,
                pso_metrics=pso_metrics,
                dqn_metrics=dqn_metrics,
                base_metrics=base_metrics if RUN_BASE_DQN else None,
                smooth_window=max(10, cfg.train_eps // 50),
                save_path=_dash_path,
            )
        except Exception as _e:
            print(f"[WARN] plot_metrics_dashboard failed: {_e}")

        # run_ablation_experiments(cfg, env, pso_path, pso_stats)

    _cmp_path = f"path_compare_{_ts}.png"
    print(f"[Plot] 正在生成路径对比图（正视图+俯视图）→ {_cmp_path}", flush=True)
    plot_compare_3d(
        env,
        pso_path=pso_path,
        pso_metrics=pso_metrics,
        dqn_path=dqn_path_arr,
        dqn_metrics=dqn_metrics,
        baseline_dqn_path=base_path_arr,
        baseline_dqn_metrics=base_metrics if RUN_BASE_DQN else None,
        save_path=_cmp_path,
    )
    print(f"[Plot] 所有图已保存至当前目录，时间戳: {_ts}", flush=True)

    # ── A1/A2 定向消融：诊断 ADWPSO-DQN 性能劣化原因 ──────────────
    # 仅在 ADWPSO-DQN 指标劣于 base DQN 时自动触发（AvgLength 更长视为劣化）
    _dqn_avg_len  = float(dqn_metrics.get("AvgLength",  dqn_metrics.get("Length",  0)))
    _base_avg_len = float(base_metrics.get("AvgLength", base_metrics.get("Length", 0)))
    if RUN_DQN and _dqn_avg_len > 0 and _base_avg_len > 0 and _dqn_avg_len > _base_avg_len:
        print(
            f"\n[Ablation] 检测到 ADWPSO-DQN(Length={_dqn_avg_len:.2f}) > "
            f"base DQN(Length={_base_avg_len:.2f})，自动启动 A1/A2 消融诊断...",
            flush=True,
        )
        try:
            # ADWPSO_ABLATION_TRAIN_EPS 可控制消融轮次（默认 600，收敛快可设更低）
            _ablation_eps_env = os.environ.get("ADWPSO_ABLATION_TRAIN_EPS", "").strip()
            _ablation_eps = 600
            if _ablation_eps_env:
                try:
                    _ablation_eps = max(200, int(_ablation_eps_env))
                except ValueError:
                    pass
            run_diagnosis_ablation(
                env=env,
                pso_path=pso_path,
                ref_metrics=dqn_metrics,
                train_eps=_ablation_eps,
                n_eval=50,
            )
        except Exception as _ae:
            print(f"[WARN] 消融诊断失败: {_ae}")
