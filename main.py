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

import numpy as np
import torch

from Env import Env
from agent import DQN
from baseDQN import (
    BaseDQN,
    extract_base_dqn_path,
    train_base_dqn,
    vanilla_config_from,
)
from ablation import run_ablation_experiments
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
    rdp_simplify_path,
)
from pso3D import PSO3D
from replay_demo import compute_trajectory_quality_score, prefill_replay_with_pso
from visualization import plot_compare_3d, plot_iteration_curves, plot_training_curves, print_iteration_summary


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"#针对macOs

'''''
DQN训练函数,
'''
def train(cfg, env, agent, pso_path: np.ndarray = None):
    """
    Training with PSO state/reward fusion, mixed replay, online PRE injection.
    """
    rewards = []
    success_log = []  # 每个 episode 是否到达终点（1/0）
    q_val_log = []  # 每个 episode 的平均 Q 值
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

    for i_episode in range(cfg.train_eps):
        # IS beta 从 0.4 线性退火到 1.0（随训练进度修正 PER 偏差）
        _is_beta = 0.4 + 0.6 * float(i_episode) / max(float(cfg.train_eps) - 1, 1)
        stage = apply_stage_schedule(cfg, env, i_episode)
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
        ep_reward = 0
        iter = 1
        episode_indices = []

        while not done:
            visit.append([env.x, env.y])

            use_guide = guidance_on(agent, cfg)
            action = agent.action_selection(
                state.tolist(), env, use_pso_guidance=use_guide
            )
            meta = getattr(agent, "last_action_meta", {})
            if bool(meta.get("guidance_considered", False)):
                guidance_considered += 1
            if bool(meta.get("guidance_applied", False)):
                guidance_applied += 1

            raw1, reward, done = unpack_step_result(env.step(action))
            state1 = augment_state(env, pso_path, raw1, cfg)

            if iter > int(getattr(cfg, "max_steps_per_episode", 1500)):
                # 仅终止当前回合，继续后续训练；避免提前结束整个训练流程
                timed_out = True
                timeout_eps += 1
                done = True
                ep_reward -= 20.0
                break

            count += 1
            ep_reward += reward

            push_idx = agent.memory.push(
                state.tolist(),
                action,
                reward,
                state1.tolist(),
                done,
                source="rl",
                guide_action=None,
                quality_score=0.0,
                priority=0.5,
            )
            episode_indices.append(int(push_idx))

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

        visit.append([env.target_x, env.target_y])

        # 记录最优轨迹：优先到达目标；否则保留“离目标最近且无碰撞”的轨迹
        cur_goal_dist = env.distance3(env.x, env.y, env.z, env.target_x, env.target_y, env.target_z)
        reached_goal = done and (env.x, env.y, env.z) == (env.target_x, env.target_y, env.target_z)
        collided = bool(getattr(env, "last_step_collision", False))
        if collided:
            collision_eps += 1

        if reached_goal:
            ep_length = path_length_3d(env.x_g, env.y_g, env.z_g)
            ep_smooth = path_smoothness_3d(env.x_g, env.y_g, env.z_g)
            quality = compute_trajectory_quality_score(ep_length, ep_smooth, 0, pso_ref_length, pso_ref_smooth)
            ep_continuous = is_discrete_continuous_path(env.x_g, env.y_g, env.z_g)

            if ep_continuous and iter < BestIters:
                BestIters = iter
                best_episode = i_episode
                env.best_x = env.x_g.copy()
                env.best_y = env.y_g.copy()
                env.best_z = env.z_g.copy()
                best_goal_dist = 0.0
            if episode_indices and hasattr(agent.memory, "update_priorities"):
                n = len(episode_indices)
                tail_scale = float(getattr(cfg, "success_replay_tail_boost", 1.60))
                head_boost = float(getattr(cfg, "success_replay_boost", 1.25))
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

        # P0: 每个 episode 末执行软目标更新（Polyak averaging，τ 在 Config 中设置）
        agent.soft_update_target()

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
        success_log.append(1 if reached_goal else 0)
        q_val_log.append(agent.flush_episode_q())

    print("Complete training！")
    print(
        f"Best episode: {best_episode}, Best iterations: {BestIters}, Best goal distance: {best_goal_dist:.3f}"
    )
    print(f"[Train] collision episodes: {collision_eps}/{cfg.train_eps}")
    print(f"[Train] timeout episodes: {timeout_eps}/{cfg.train_eps}")
    print(f"[Fusion] Online PRE transitions (approx): {online_pre_total}")
    np.save("T.npy", visit)
    return {"rewards": rewards, "success_log": success_log, "q_val_log": q_val_log}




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
        "Steps": int(len(pso_path)),
        "Collision": int(pso_collision),
    }

    # 2) 教科书 Vanilla DQN 基线（无 PSO 融合）
    RUN_BASE_DQN = True

    base_path_arr = None
    base_metrics = {"Length": 0.0, "Smooth": 0.0, "Steps": 0, "Collision": 0}

    if RUN_BASE_DQN:
        try:
            print(f"\n{'=' * 6}训练 Vanilla DQN 基线（baseDQN.py）{'=' * 6}")
            base_cfg = vanilla_config_from(cfg)
            print(
                f"[BaseDQN] train_eps={base_cfg.train_eps} "
                f"(ADWPSO-DQN train_eps={cfg.train_eps}), "
                f"epsilon_decay={base_cfg.epsilon_decay:.0f}"
            )
            base_env = Env()
            base_agent = BaseDQN(3, base_env.action_dim, base_cfg)
            train_base_dqn(base_cfg, base_env, base_agent)

            base_x, base_y, base_z = extract_base_dqn_path(base_env, base_agent, max_steps=800)
            if len(base_x) > 0:
                base_x_s, base_y_s, base_z_s = rdp_simplify_path(
                    base_x, base_y, base_z, epsilon=1.5
                )
                base_collision, _ = check_path_collision(base_env, base_x_s, base_y_s, base_z_s)
                base_metrics = {
                    "Length": path_length_3d(base_x_s, base_y_s, base_z_s),
                    "Smooth": path_smoothness_3d(base_x_s, base_y_s, base_z_s),
                    "Steps": len(base_x_s),
                    "Collision": int(base_collision),
                }
                base_path_arr = np.stack([base_x_s, base_y_s, base_z_s], axis=1)
                print(
                    f"[BaseDQN] path metrics: Length={base_metrics['Length']:.2f}, "
                    f"Steps={base_metrics['Steps']}, Collision={base_metrics['Collision']}"
                )
            else:
                print("[BaseDQN] no valid path for visualization.")
        except Exception as e:
            print(f"[WARN] Base DQN stage failed: {e}")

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

            demo_stats = prefill_replay_with_pso(agent, Env(), pso_path, cfg, repeat=3)#预填充经验回放池，repeat=3表示重复3次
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
            _train_q = train_result["q_val_log"]

            # 仅使用成功到达终点的轨迹，不再使用失败回退轨迹
            reached_goal_path = (
                len(dqn_env.best_x) > 0
                and (dqn_env.best_x[-1], dqn_env.best_y[-1], dqn_env.best_z[-1])
                == (dqn_env.target_x, dqn_env.target_y, dqn_env.target_z)
                and is_discrete_continuous_path(dqn_env.best_x, dqn_env.best_y, dqn_env.best_z)
            )
            if reached_goal_path:
                dqn_x, dqn_y, dqn_z = dqn_env.best_x, dqn_env.best_y, dqn_env.best_z
            else:
                if len(dqn_env.best_x) > 1:
                    dqn_x, dqn_y, dqn_z = dqn_env.best_x, dqn_env.best_y, dqn_env.best_z
                    tail_dist = dqn_env.distance3(
                        dqn_x[-1],
                        dqn_y[-1],
                        dqn_z[-1],
                        dqn_env.target_x,
                        dqn_env.target_y,
                        dqn_env.target_z,
                    )
                    print(
                        "[DQN] 没有到达终点的轨迹，使用最接近目标的轨迹 "
                        f"(tail distance={tail_dist:.2f})."
                    )
                else:
                    greedy_path = rollout_dqn_greedy(agent, Env(), cfg, pso_path=pso_path, max_steps=800)
                    if greedy_path is not None and len(greedy_path) > 1:
                        dqn_x = greedy_path[:, 0].tolist()
                        dqn_y = greedy_path[:, 1].tolist()
                        dqn_z = greedy_path[:, 2].tolist()
                        print("[DQN] Using greedy rollout path for visualization.贪心推理")
                    else:
                        dqn_x, dqn_y, dqn_z = [], [], []
                        print("[DQN] No valid continuous trajectory found in current training run.")

            if len(dqn_x) > 0:
                dqn_collision, _ = check_path_collision(
                    dqn_env,
                    dqn_x,
                    dqn_y,
                    dqn_z,
                )
                # RDP 简化：去除微锯齿，保留障碍绕行关键节点
                dqn_x_s, dqn_y_s, dqn_z_s = rdp_simplify_path(
                    dqn_x, dqn_y, dqn_z, epsilon=1.5
                )
                dqn_metrics = {
                    "Length": path_length_3d(dqn_x_s, dqn_y_s, dqn_z_s),
                    "Smooth": path_smoothness_3d(dqn_x_s, dqn_y_s, dqn_z_s),
                    "Steps": len(dqn_x_s),
                    "Collision": int(dqn_collision),
                }
                dqn_path_arr = np.stack([dqn_x_s, dqn_y_s, dqn_z_s], axis=1)
        except Exception as e:
            # DQN 失败时不中断，仍然展示 PSO 路径图。
            print(f"[WARN] DQN stage failed, fallback to PSO-only visualization: {e}")

    if RUN_DQN and "train_result" in dir():
        try:
            plot_training_curves(
                _train_rewards,
                q_val_log=_train_q,
                success_log=_train_success,
                algorithm_name="ADWPSO-DQN",
                smooth_window=max(10, cfg.train_eps // 50),
            )
        except Exception as _e:
            print(f"[WARN] plot_training_curves failed: {_e}")

        # run_ablation_experiments(cfg, env, pso_path, pso_stats)
    plot_compare_3d(
        env,
        pso_path=pso_path,
        pso_metrics=pso_metrics,
        dqn_path=dqn_path_arr,
        dqn_metrics=dqn_metrics,
        baseline_dqn_path=base_path_arr,
        baseline_dqn_metrics=base_metrics,
        # view_mode="top",
    )
