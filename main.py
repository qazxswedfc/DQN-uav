#!/usr/bin/env python
# coding=utf-8
import matplotlib.pyplot as plt
import torch
import numpy as np
from Env import Env
from agent import DQN
import random
import math
from pso3D import PSO3D, path_length_3d as pso_path_length_3d, smoothness_3d as pso_smoothness_3d
from visualization import plot_compare_3d, plot_iteration_curves, print_iteration_summary
from typing import List, Tuple
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

class Config:
    """
    Initializing parameters，强化学习参数配置
    """
    def __init__(self):
        self.gamma = 0.9     # Discount Factor
        self.lr = 0.0001     # Learning rate of neural networks
        self.memory_capacity = 1000000     # Capacity of memory replay
        self.batch_size = 32
        self.train_eps = 100
        self.target_update = 2     # Frequency of target network updates
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_dim = 256     # Number of neurons in the hidden layers
        self.n_layer=2     # Number of hidden layers
        self.best_x = []
        self.best_y = []
        self.epsilon_start = 1
        self.epsilon_end = 0.01
        self.epsilon_decay = 800     # eplison update delay

# 路径长度
def _xyz_to_path(x, y, z) -> np.ndarray:
    n = min(len(x), len(y), len(z))
    if n <= 0:
        return np.zeros((0, 3), dtype=float)
    return np.column_stack((
        np.asarray(x[:n], dtype=float),
        np.asarray(y[:n], dtype=float),
        np.asarray(z[:n], dtype=float),
    ))


def path_length_3d(x, y, z):
    return float(pso_path_length_3d(_xyz_to_path(x, y, z)))

def path_smoothness_3d(x, y, z):
    return float(pso_smoothness_3d(_xyz_to_path(x, y, z)))


def train(cfg, env, agent):
    """
    Training process，DQN训练过程
    """
    rewards = []
    BestIters=math.inf
    count = 0
    ITER=[]
    visit = []
    for i_episode in range(cfg.train_eps):
        state= env.reset()
        done = False
        ep_reward = 0

        iter=1

        while not done:
            x0=env.x
            y0=env.y
            env.x_g.append(env.x)
            env.y_g.append(env.y)
            env.z_g.append(env.z)
            visit.append([env.x,env.y])
            action = agent.action_selection(state, env)
            state1, reward, done, label,next_label = env.step(action)
            env.x_g.append(env.x)
            env.y_g.append(env.y)
            env.z_g.append(env.z)
            # show(x0,y0,env,visit,i_episode,iter)


            if iter>4000:
                return [],[],[]

            count = count+1
            reward = reward
            ep_reward += reward
            agent.memory.push(state, action, reward,state1, done,label,next_label)
            state = state1
            agent.update_net(env)
            iter=iter+1
        visit.append([env.target_x,env.target_y])

        if done and iter<BestIters:
            BestIters=iter
            env.best_x=env.x_g.copy()
            env.best_y=env.y_g.copy()
            env.best_z = env.z_g.copy()
        if i_episode % cfg.target_update == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())

        print('episode:{}/{}, Reward:{}, iters:{}'.format(i_episode + 1, cfg.train_eps, ep_reward, iter))
        rewards.append([ep_reward,iter])
    print('Complete training！')
    np.save("T.npy",visit)
    return rewards







'DQN和PSO路径对比 11111对比'
# def plot_compare_3d(env: Env, dqn_path: np.ndarray, pso_path: np.ndarray,
#                     dqn_metrics: dict, pso_metrics: dict):
#     fig = plt.figure(figsize=(9, 6))
#     ax = fig.add_subplot(111, projection='3d')
#
#     # 1) 障碍柱体
#     for c in env.cylinders:
#         cx, cy, r = c["cx"], c["cy"], c["r"]
#         z0, z1 = c["z_min"], c["z_max"]
#         theta = np.linspace(0, 2 * np.pi, 40)
#         z = np.linspace(z0, z1, 20)
#         Theta, Z = np.meshgrid(theta, z)
#         X = cx + r * np.cos(Theta)
#         Y = cy + r * np.sin(Theta)
#         ax.plot_surface(X, Y, Z, alpha=0.25, linewidth=0)
#
#     # 2) 路径
#     if pso_path is not None and len(pso_path) > 0:
#         ax.plot(pso_path[:, 0], pso_path[:, 1], pso_path[:, 2], linewidth=2, label="PSO Path")
#
#     if dqn_path is not None and len(dqn_path) > 0:
#         ax.plot(dqn_path[:, 0], dqn_path[:, 1], dqn_path[:, 2], linewidth=2, label="B-APFDQN Path")
#
#     # 3) 起终点
#     sx, sy, sz = env.start
#     gx, gy, gz = env.goal
#     ax.scatter(sx, sy, sz, s=60, label="Start")
#     ax.scatter(gx, gy, gz, s=80, label="Goal")
#
#     ax.set_xlabel("X")
#     ax.set_ylabel("Y")
#     ax.set_zlabel("Z")
#     ax.set_title("Path Comparison in the Same 3D Cylindrical Environment")
#
#     # 4) 指标文本（图右上角）
#     text_dqn = "B-APFDQN\n" + "\n".join([f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
#                                         for k, v in dqn_metrics.items()])
#     text_pso = "PSO\n" + "\n".join([f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
#                                    for k, v in pso_metrics.items()])
#
#     ax.text2D(1.02, 0.95, text_dqn, transform=ax.transAxes)
#     ax.text2D(1.02, 0.70, text_pso, transform=ax.transAxes)
#
#     ax.legend()
#     plt.tight_layout()
#     plt.show()

def check_path_collision(env: Env, x, y, z, steps_per_seg=15):
    """逐段插值检查碰撞（比只检查离散点更严格） 碰撞检测"""
    n = min(len(x), len(y), len(z))
    if n < 2:
        return False, -1

    for i in range(n - 1):
        p1 = np.array([x[i], y[i], z[i]], dtype=float)
        p2 = np.array([x[i + 1], y[i + 1], z[i + 1]], dtype=float)
        t = np.linspace(0, 1, steps_per_seg)[:, None]
        pts = p1 * (1 - t) + p2 * t
        for k, p in enumerate(pts):
            if env.if_in_obs(float(p[0]), float(p[1]), float(p[2])):
                return True, i  # 第 i 段发生碰撞
    return False, -1


def _action_index_from_step(env: Env, step: Tuple[int, int, int]) -> int:
    """把 (dx,dy,dz) in {-1,0,1}^3\{0} 映射到 env.towards 的动作索引。"""
    dx, dy, dz = step
    for i, (tx, ty, tz) in enumerate(env.towards):
        if int(tx) == int(dx) and int(ty) == int(dy) and int(tz) == int(dz):
            return i
    raise ValueError(f"Invalid step {step}, not found in env.towards")


def _pso_path_to_discrete_actions(env: Env, pso_path: np.ndarray) -> List[int]:
    """将 PSO 的连续 3D 路径离散成环境的 26 动作序列。

    环境一步是 (dx,dy,dz) ∈ {-1,0,1}^3 \ {(0,0,0)}。
    这里把 PSO waypoint 四舍五入到整数网格，并把相邻 waypoint 之间的差分分解为若干单位步。
    """
    if pso_path is None or len(pso_path) < 2:
        return []

    pts = np.array(pso_path, dtype=float)
    pts = np.rint(pts).astype(int)

    # 强制起终点一致，避免 rounding 后偏离
    pts[0] = np.array(env.start, dtype=int)
    pts[-1] = np.array(env.goal, dtype=int)

    actions: List[int] = []
    cur = pts[0].copy()
    for target in pts[1:]:
        # 将 cur -> target 的位移拆成若干步，每步各轴取 sign
        while True:
            delta = target - cur
            if delta[0] == 0 and delta[1] == 0 and delta[2] == 0:
                break
            step = (
                int(np.sign(delta[0])),
                int(np.sign(delta[1])),
                int(np.sign(delta[2])),
            )
            if step == (0, 0, 0):
                break
            actions.append(_action_index_from_step(env, step))
            cur = cur + np.array(step, dtype=int)

    return actions


def prefill_replay_with_pso(agent: DQN, env: Env, pso_path: np.ndarray, *,
                            repeat: int = 3, max_steps: int = 6000) -> dict:
    """用 PSO 路径生成 demonstration transitions，并预填充到 DQN 经验回放池。

    原理：DQN 是 off-policy，可直接学习其他策略（PSO 轨迹）产生的转移样本。
    repeat 用于在无优先回放时增强 demo 的采样概率。
    """
    actions = _pso_path_to_discrete_actions(env, pso_path)
    if not actions:
        return {"added": 0, "actions": 0, "collisions": 0}

    added = 0
    collisions = 0
    for _ in range(max(1, int(repeat))):
        state = env.reset()
        steps = 0
        for a in actions:
            if steps >= max_steps:
                break
            next_state, reward, done, label, next_label = env.step(int(a))
            # 若 demonstration 发生碰撞（env.step 会 reset 并返回 collision_penalty），则停止该条 demo，避免污染
            if float(reward) == float(env.collision_penalty):
                collisions += 1
                break
            agent.memory.push(state, int(a), float(reward), next_state, bool(done), int(label), int(next_label))
            added += 1
            state = next_state
            steps += 1
            if done:
                break
    return {"added": added, "actions": len(actions), "collisions": collisions}


if __name__ == "__main__":
    # cfg = Config()
    random.seed(1)
    np.random.seed(1)
    # torch.manual_seed(1)
    env = Env()

    # n_waypoints=None：按起终点距离自适应估计 waypoint 数量。
    # 为了让展示指标与适应度统计口径一致，这里关闭输出阶段的额外简化。
    pso = PSO3D(env, num_particles=40, n_waypoints=None)
    pso_path, pso_stats = pso.optimize(max_iter=500, simplify_output=False)#最大迭代次数150
    # pso_path: np.ndarray, shape (n_waypoints, 3)

    # ── 迭代过程：控制台摘要 + 曲线图 ────────────────────────────
    print_iteration_summary(pso_stats, print_every=10)
    plot_iteration_curves(pso_stats, title="PSO Optimization Progress")

    # ── 把 PSO 路径拆成列表（供 check_path_collision 使用）────────
    pso_x = pso_path[:, 0].tolist()
    pso_y = pso_path[:, 1].tolist()
    pso_z = pso_path[:, 2].tolist()

    pso_collision, _ = check_path_collision(env, pso_x, pso_y, pso_z)
    pso_metrics = {
        "Length":    float(path_length_3d(pso_x, pso_y, pso_z)),
        "Smooth":    float(path_smoothness_3d(pso_x, pso_y, pso_z)),
        "Steps":     int(len(pso_path)),
        "Collision": int(pso_collision),
    }


    # 2) DQN 训练（注释掉则跳过，只展示 PSO）
    RUN_DQN = False   # ← 改为 True：使用 PSO demonstration 引导 DQN

    dqn_path_arr = None
    dqn_metrics  = {"Length": 0.0, "Smooth": 0.0, "Steps": 0, "Collision": 0}

    # if RUN_DQN:
    #     # 使用独立环境做 DQN 训练/演示，避免干扰 PSO 的 env 记录
    #     dqn_env = Env()
    #     agent = DQN(3, 26, cfg)
    #
    #     demo_stats = prefill_replay_with_pso(agent, Env(), pso_path, repeat=3)
    #     print(f"[PSO->Replay] actions={demo_stats['actions']} added={demo_stats['added']} collisions={demo_stats['collisions']} buffer={len(agent.memory)}")
    #
    #     train(cfg, dqn_env, agent)
    #     if len(dqn_env.best_x) == 0:
    #         dqn_env.best_x = dqn_env.x_g.copy()
    #         dqn_env.best_y = dqn_env.y_g.copy()
    #         dqn_env.best_z = dqn_env.z_g.copy()
    #     dqn_collision, _ = check_path_collision(
    #         dqn_env, dqn_env.best_x, dqn_env.best_y, dqn_env.best_z)
    #     dqn_metrics = {
    #         "Length":    path_length_3d(dqn_env.best_x, dqn_env.best_y, dqn_env.best_z),
    #         "Smooth":    path_smoothness_3d(dqn_env.best_x, dqn_env.best_y, dqn_env.best_z),
    #         "Steps":     len(dqn_env.best_x),
    #         "Collision": int(dqn_collision),
    #     }
    #     dqn_path_arr = np.stack(
    #         [dqn_env.best_x, dqn_env.best_y, dqn_env.best_z], axis=1)

    plot_compare_3d(
        env,
        pso_path=pso_path,
        pso_metrics=pso_metrics,
        dqn_path=dqn_path_arr,   # 有DQN结果时取消注释
        dqn_metrics=dqn_metrics,
        # view_mode="top",
    )