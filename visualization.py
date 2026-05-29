"""
训练与路径相关的 Matplotlib 可视化。

功能概述
--------
- ``plot_compare_3d``：在柱体障碍场景中绘制 PSO 与 DQN 路径及指标文本。
- ``plot_training_curves``：回报、成功率与 Q 值等训练过程曲线。
- ``plot_iteration_curves`` / ``print_iteration_summary``：PSO 迭代过程展示（主程序中可选）。

实现说明
--------
- 使用 ``mpl_toolkits.mplot3d`` 绘制障碍帽与路径；部分辅助函数用于圆柱网格与告警标记。

依赖：``numpy``、``matplotlib``。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Rectangle, Circle


# ── 内部辅助（供旧代码兼容性，不在主绘图中调用）────────────────
def _draw_cylinder_3d(ax, c, color):
    cx, cy, r = c["cx"], c["cy"], c["r"]
    z0, z1    = c["z_min"], c["z_max"]
    theta = np.linspace(0, 2 * np.pi, 40)
    z     = np.linspace(z0, z1, 20)
    Theta, Z = np.meshgrid(theta, z)
    X = cx + r * np.cos(Theta)
    Y = cy + r * np.sin(Theta)
    ax.plot_surface(X, Y, Z, color=color, alpha=0.38, linewidth=0)
    for z_cap in [z0, z1]:
        ct  = np.linspace(0, 2 * np.pi, 60)
        cpx = cx + r * np.cos(ct)
        cpy = cy + r * np.sin(ct)
        cpz = np.full_like(cpx, z_cap)
        cap = Poly3DCollection([list(zip(cpx, cpy, cpz))],
                               alpha=0.35, linewidth=0)
        cap.set_facecolor(color)
        ax.add_collection3d(cap)
        ax.plot(cpx, cpy, cpz, color=color, lw=0.8, alpha=0.7)


def _mark_warn_3d(ax, path, cylinders):
    for i, c in enumerate(cylinders):
        cx, cy, r = c["cx"], c["cy"], c["r"]
        z0, z1    = c["z_min"], c["z_max"]
        horiz = np.sqrt((path[:, 0]-cx)**2 + (path[:, 1]-cy)**2)
        in_z  = (path[:, 2] >= z0) & (path[:, 2] <= z1)
        surf  = horiz - r
        mask  = in_z & (surf < 1.5*r) & (surf > 0)
        if not np.any(mask):
            continue
        vi = np.where(mask)[0]
        ci = vi[np.argmin(surf[vi])]
        px_, py_, pz_ = path[ci]
        ax.scatter(px_, py_, pz_, s=100, c='yellow', marker='D',
                   edgecolors='darkorange', linewidths=1.5, zorder=9)
        ax.text(px_, py_, pz_+3, f"⚠Obs{i+1}",
                fontsize=7, color='darkorange',
                ha='center', fontweight='bold')


def _draw_xy_shadow_on_3d(ax3d, path, z_plane, *, color, lw=1.6, alpha=0.35, ls=':'):
    if path is None or len(path) == 0:
        return
    ax3d.plot(path[:, 0], path[:, 1],
              np.full(len(path), float(z_plane)),
              color=color, lw=lw, alpha=alpha, ls=ls, zorder=1)


# ─────────────────────────────────────────────────────────────────
# 路径颜色（与参考论文图风格一致）
# ─────────────────────────────────────────────────────────────────
_CYL_COLOR     = '#7FB3D3'   # 障碍物统一灰蓝
_COL_PSO       = '#1A1A1A'   # PSO：近黑
_COL_DQN       = '#E74C3C'   # ADWPSO-DQN：红色
_COL_BASELINE  = '#0B3D91'   # base DQN 基线：深蓝色（与障碍灰蓝、ADWPSO 红区分）

_PATH_STYLES = {
    "PSO":        dict(color=_COL_PSO,      lw=2.2, ls='-', alpha=0.92),
    "ADWPSO_DQN": dict(color=_COL_DQN,      lw=2.2, ls='-', alpha=0.92),
    "BASELINE_DQN": dict(color=_COL_BASELINE, lw=2.2, ls='-', alpha=0.95),
}


# ─────────────────────────────────────────────────────────────────
# 主绘图函数：单 3D 视图 + 统一障碍色 + 两条实线路径 + 指标表格
# ─────────────────────────────────────────────────────────────────
def plot_compare_3d(env, pso_path: np.ndarray, pso_metrics: dict,
                    dqn_path: np.ndarray = None, dqn_metrics: dict = None,
                    baseline_dqn_path: np.ndarray = None,
                    baseline_dqn_metrics: dict = None,
                    show_xy_shadow: bool = True,
                    ortho: bool = False,
                    view_mode: str = "perspective"):
    """
    三路路径对比图：PSO / ADWPSO-DQN（融合版 K2）/ 基础 DQN（K1 消融臂）。
    baseline_dqn_path / baseline_dqn_metrics：纯 DQN 对比路径，可选。
    """
    sx, sy, sz = env.start
    gx, gy, gz = env.goal
    xmin = getattr(env, 'x_min', 0);  xmax = getattr(env, 'x_max', 100)
    ymin = getattr(env, 'y_min', 0);  ymax = getattr(env, 'y_max', 100)
    zmin = getattr(env, 'z_min', 0);  zmax = getattr(env, 'z_max', 100)

    # ── 画布 ─────────────────────────────────────────────────────
    fig = plt.figure(figsize=(10, 8.5))
    fig.patch.set_facecolor('white')
    ax  = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('white')

    # ── 障碍物：统一灰蓝，和参考图一致 ───────────────────────────
    for idx, c in enumerate(env.cylinders):
        cx, cy, r = c["cx"], c["cy"], c["r"]
        z0, z1    = c["z_min"], c["z_max"]

        theta = np.linspace(0, 2 * np.pi, 50)
        z_    = np.linspace(z0, z1, 20)
        T, Z  = np.meshgrid(theta, z_)
        X = cx + r * np.cos(T)
        Y = cy + r * np.sin(T)
        ax.plot_surface(X, Y, Z, color=_CYL_COLOR, alpha=0.30,
                        linewidth=0, antialiased=True)

        # 顶盖
        ct  = np.linspace(0, 2 * np.pi, 60)
        cpx = cx + r * np.cos(ct)
        cpy = cy + r * np.sin(ct)
        cap = Poly3DCollection(
            [list(zip(cpx, cpy, np.full_like(cpx, z1)))],
            alpha=0.22, linewidth=0, facecolor=_CYL_COLOR)
        ax.add_collection3d(cap)

        # 轮廓线（增强立体感）
        ax.plot(cpx, cpy, np.full_like(cpx, z1),
                color=_CYL_COLOR, lw=0.9, alpha=0.55)
        ax.plot(cpx, cpy, np.full_like(cpx, z0),
                color=_CYL_COLOR, lw=0.9, alpha=0.55)

    # ── 底面投影（浅色参考，可选）────────────────────────────────
    if show_xy_shadow:
        if pso_path is not None and len(pso_path) > 0:
            ax.plot(pso_path[:, 0], pso_path[:, 1],
                    np.full(len(pso_path), float(zmin)),
                    color=_COL_PSO, lw=1.0, alpha=0.18, zorder=1)
        if dqn_path is not None and len(dqn_path) > 0:
            ax.plot(dqn_path[:, 0], dqn_path[:, 1],
                    np.full(len(dqn_path), float(zmin)),
                    color=_COL_DQN, lw=1.0, alpha=0.18, zorder=1)
        if baseline_dqn_path is not None and len(baseline_dqn_path) > 0:
            ax.plot(baseline_dqn_path[:, 0], baseline_dqn_path[:, 1],
                    np.full(len(baseline_dqn_path), float(zmin)),
                    color=_COL_BASELINE, lw=1.0, alpha=0.15, zorder=1)

    # ── PSO 路径：实线 ───────────────────────────────────────────
    if pso_path is not None and len(pso_path) > 0:
        px, py, pz = pso_path[:, 0], pso_path[:, 1], pso_path[:, 2]
        ax.plot(px, py, pz,
                color=_COL_PSO, lw=2.2, ls='-', alpha=0.92,
                label="PSO", zorder=5)
        ax.scatter(px, py, pz,
                   color=_COL_PSO, s=16, zorder=6, alpha=0.65)

    # ── base DQN 基线路径：深蓝色实线 ────────────────────────────
    if baseline_dqn_path is not None and len(baseline_dqn_path) > 0:
        bx, by, bz = baseline_dqn_path[:, 0], baseline_dqn_path[:, 1], baseline_dqn_path[:, 2]
        ax.plot(bx, by, bz,
                color=_COL_BASELINE, lw=2.2, ls='-', alpha=0.95,
                label="base DQN", zorder=5)

    # ── ADWPSO-DQN 路径（K2）：红色实线 ─────────────────────────
    if dqn_path is not None and len(dqn_path) > 0:
        dx_, dy_, dz_ = dqn_path[:, 0], dqn_path[:, 1], dqn_path[:, 2]
        ax.plot(dx_, dy_, dz_,
                color=_COL_DQN, lw=2.2, ls='-', alpha=0.92,
                label="ADWPSO-DQN", zorder=6)

    # ── 起终点 ───────────────────────────────────────────────────
    ax.scatter(sx, sy, sz, s=80,  c='#2ECC71', marker='o',
               zorder=10, label='Start',
               edgecolors='white', linewidths=1.2)
    ax.scatter(gx, gy, gz, s=100, c='#E74C3C', marker='*',
               zorder=10, label='Goal',
               edgecolors='white', linewidths=0.8)

    # ── 坐标轴与外观 ─────────────────────────────────────────────
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_zlim(zmin, zmax)
    ax.set_xlabel("X", fontsize=10, labelpad=6)
    ax.set_ylabel("Y", fontsize=10, labelpad=6)
    ax.set_zlabel("Z", fontsize=10, labelpad=6)
    ax.tick_params(labelsize=8)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('0.82')
    ax.yaxis.pane.set_edgecolor('0.82')
    ax.zaxis.pane.set_edgecolor('0.82')
    ax.grid(True, alpha=0.22, linestyle='-', linewidth=0.5)

    # 视角
    if isinstance(view_mode, str) and view_mode.lower() in {"top", "topdown", "top-down"}:
        try:
            ax.view_init(elev=90, azim=-90)
        except Exception:
            pass
    else:
        ax.view_init(elev=22, azim=-55)

    if ortho:
        try:
            ax.set_proj_type('ortho')
        except Exception:
            pass

    try:
        ax.set_box_aspect([xmax - xmin, ymax - ymin, zmax - zmin])
    except Exception:
        pass

    ax.legend(loc='upper left', fontsize=10,
              framealpha=0.88, edgecolor='0.72', fancybox=True)

    # ── 指标对比表格（图下方）────────────────────────────────────
    rows, cols_hdr = [], ["Algorithm", "Avg Length", "Avg Smooth", "Avg Steps"]
    if pso_metrics:
        rows.append([
            "PSO",
            f"{pso_metrics.get('Length', 0):.2f}",
            f"{pso_metrics.get('Smooth', 0):.3f}",
            str(pso_metrics.get('Steps', 0)),
        ])
    if baseline_dqn_metrics and baseline_dqn_metrics.get("Steps", 0) > 0:
        rows.append([
            "base DQN",
            f"{baseline_dqn_metrics.get('Length', 0):.2f}",
            f"{baseline_dqn_metrics.get('Smooth', 0):.3f}",
            str(baseline_dqn_metrics.get('Steps', 0)),
        ])
    if dqn_metrics and dqn_metrics.get("Steps", 0) > 0:
        rows.append([
            "ADWPSO-DQN",
            f"{dqn_metrics.get('Length', 0):.2f}",
            f"{dqn_metrics.get('Smooth', 0):.3f}",
            str(dqn_metrics.get('Steps', 0)),
        ])
    if rows:
        n_rows = len(rows) + 1   # +1 for header
        row_h  = 0.065
        tbl_h  = n_rows * row_h
        tbl = plt.table(
            cellText=rows,
            colLabels=cols_hdr,
            cellLoc='center',
            loc='bottom',
            bbox=[0.05, -(0.06 + tbl_h), 0.90, tbl_h],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.5)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor('0.72')
            if r == 0:
                cell.set_facecolor('#D6EAF8')
                cell.set_text_props(fontweight='bold')
            elif rows[r - 1][0] == "PSO":
                cell.set_facecolor('#F4F6F7')
            elif rows[r - 1][0] == "base DQN":
                cell.set_facecolor('#EAF4FB')   # 浅蓝——与路径色一致
            else:
                cell.set_facecolor('#FDEDEC')   # 浅红——ADWPSO-DQN

    fig.suptitle(
        "ADW-PSO & ADWPSO-DQN Path Planning in 3D Cylindrical Environment",
        fontsize=12, fontweight="bold", y=1.005,
    )
    plt.tight_layout(rect=(0.02, 0.12, 0.98, 0.97))
    plt.show()



# ─────────────────────────────────────────────────────────────────
# 训练曲线：奖励散点 + Q值曲线 + 成功率曲线（参考图样式）
# ─────────────────────────────────────────────────────────────────
def _moving_avg(data: np.ndarray, w: int) -> np.ndarray:
    return np.convolve(data, np.ones(w) / w, mode="valid")


def _rolling_std(data: np.ndarray, w: int) -> np.ndarray:
    out = np.empty(len(data) - w + 1)
    for i in range(len(out)):
        out[i] = float(np.std(data[i : i + w], ddof=0))
    return out


def plot_training_curves(
    rewards,
    q_val_log=None,
    success_log=None,
    algorithm_name: str = "ADWPSO-DQN",
    smooth_window: int = 30,
    compare: dict = None,
    save_path: str = None,
):
    """
    绘制训练曲线（对应参考图风格）：
      ① 奖励散点 + 移动平均（参考图3）
      ② Q 值均值 ± std 色带（参考图1）
      ③ 窗口成功率（参考图2）

    Parameters
    ----------
    rewards     : train() 返回的 rewards 列表，每项 [ep_reward, iters]
    q_val_log   : train() 返回的 q_val_log 列表
    success_log : train() 返回的 success_log 列表
    compare     : 可选，格式 {"算法名": {"q": [...], "sr": [...]}, ...}
                  用于在同一图中对比多条曲线（仿参考图1/2中多算法）
    save_path   : 若指定，保存图片到该路径
    """
    ep_rewards = [r[0] for r in rewards] if rewards and isinstance(rewards[0], (list, tuple)) else list(rewards)
    ep_rewards = np.asarray(ep_rewards, dtype=float)
    n_ep = len(ep_rewards)
    episodes = np.arange(1, n_ep + 1)

    # 决定子图数量
    has_q  = q_val_log  is not None and len(q_val_log)  > 0
    has_sr = success_log is not None and len(success_log) > 0
    ncols  = 1 + int(has_q) + int(has_sr)
    _cmap = ["#3498DB", "#E67E22", "#9B59B6", "#E74C3C"]

    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 5))
    if ncols == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")
    ax_idx = 0

    # ── ① 奖励曲线（散点 + 移动平均）─────────────────────────────
    ax = axes[ax_idx]; ax_idx += 1
    ax.scatter(episodes, ep_rewards, s=14, alpha=0.35, color="#5DADE2",
               label="Episode Reward", zorder=2)
    if n_ep >= smooth_window:
        ma_r  = _moving_avg(ep_rewards, smooth_window)
        ep_ma = episodes[smooth_window - 1:]
        ax.plot(ep_ma, ma_r, color="#D4AC0D", lw=2.0,
                label=f"MA-{smooth_window}", zorder=3)
    ax.set_xlabel("Training Episode", fontsize=10)
    ax.set_ylabel("Value", fontsize=10)
    ax.set_title("Reward per Episode", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.22, ls="--")
    ax.set_facecolor("white")

    # ── ② Q 值曲线（均值线 + std 色带）──────────────────────────
    if has_q:
        ax = axes[ax_idx]; ax_idx += 1
        # 主算法
        q_arr = np.asarray([q if not (isinstance(q, float) and q != q) else np.nan
                            for q in q_val_log], dtype=float)
        valid  = ~np.isnan(q_arr)
        q_clean = q_arr[valid]
        ep_q    = episodes[valid]
        if len(q_clean) >= smooth_window:
            q_ma  = _moving_avg(q_clean, smooth_window)
            q_std = _rolling_std(q_clean, smooth_window)
            ep_m  = ep_q[smooth_window - 1:]
            ax.fill_between(ep_m, q_ma - q_std, q_ma + q_std,
                            alpha=0.25, color="#2ECC71")
            ax.plot(ep_m, q_ma, color="#1E8449", lw=2.0, label=algorithm_name)
        else:
            ax.plot(ep_q, q_clean, color="#1E8449", lw=1.5, label=algorithm_name)

        # 额外对比算法
        if compare:
            for ci, (alg, data) in enumerate(compare.items()):
                q_c = np.asarray(data.get("q", []), dtype=float)
                if len(q_c) == 0:
                    continue
                c = _cmap[ci % len(_cmap)]
                if len(q_c) >= smooth_window:
                    qm2 = _moving_avg(q_c, smooth_window)
                    qs2 = _rolling_std(q_c, smooth_window)
                    ep2 = np.arange(smooth_window, len(q_c) + 1)
                    ax.fill_between(ep2, qm2 - qs2, qm2 + qs2, alpha=0.22, color=c)
                    ax.plot(ep2, qm2, color=c, lw=2.0, label=alg)
                else:
                    ax.plot(np.arange(1, len(q_c)+1), q_c, color=c, lw=1.5, label=alg)

        ax.set_xlabel("Episode", fontsize=10)
        ax.set_ylabel("Q-Value", fontsize=10)
        ax.set_title("Q-Value Curve", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.22, ls="--")
        ax.set_facecolor("white")

    # ── ③ 窗口成功率（避免累积指标掩盖训练过程）─────────────────────
    if has_sr:
        ax = axes[ax_idx]; ax_idx += 1
        sr_arr = np.asarray(success_log, dtype=float)
        if len(sr_arr) >= smooth_window:
            sr_ma = _moving_avg(sr_arr, smooth_window)
            ep_sr = episodes[smooth_window - 1 :]
            ax.plot(ep_sr, sr_ma, color="#3498DB",
                    lw=2.2, label=f"{algorithm_name} (SR@{smooth_window})")
        else:
            ax.plot(episodes[:len(sr_arr)], sr_arr, color="#3498DB",
                    lw=1.5, alpha=0.7, label=algorithm_name)

        if compare:
            for ci, (alg, data) in enumerate(compare.items()):
                sr_c = np.asarray(data.get("sr", []), dtype=float)
                if len(sr_c) == 0:
                    continue
                if len(sr_c) >= smooth_window:
                    sr_c_ma = _moving_avg(sr_c, smooth_window)
                    ep_c = np.arange(smooth_window, len(sr_c) + 1)
                    ax.plot(ep_c, sr_c_ma,
                            color=_cmap[ci % len(_cmap)], lw=2.2,
                            label=f"{alg} (SR@{smooth_window})")
                else:
                    ax.plot(np.arange(1, len(sr_c) + 1), sr_c,
                            color=_cmap[ci % len(_cmap)], lw=1.5, alpha=0.7, label=alg)

        ax.set_xlabel("Episode", fontsize=10)
        ax.set_ylabel("Success Rate", fontsize=10)
        ax.set_ylim(-0.02, 1.05)
        ax.set_title("Windowed Success Rate", fontsize=11, fontweight="bold")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.22, ls="--")
        ax.set_facecolor("white")

    fig.suptitle(f"Training Curves — {algorithm_name}",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] 训练曲线已保存至 {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────
# 收敛曲线
# ─────────────────────────────────────────────────────────────────
def plot_iteration_curves(pso_stats, title="PSO Optimization Progress"):
    if not pso_stats:
        print("[Warning] pso_stats is empty.")
        return

    iters  = [s.iteration       for s in pso_stats]
    scores = [s.best_fitness    for s in pso_stats]
    lengths= [s.path_length     for s in pso_stats]
    smooth = [s.smoothness      for s in pso_stats]
    collis = [s.collision_count for s in pso_stats]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    cfg_list = [
        (axes[0, 0], scores,  "Best Fitness",    '#8E44AD', True),
        (axes[0, 1], lengths, "Path Length",      '#2980B9', False),
        (axes[1, 0], smooth,  "Smoothness (rad)", '#E67E22', False),
        (axes[1, 1], collis,  "Collision Count",  '#E74C3C', False),
    ]
    for ax, data, ylabel, color, use_log in cfg_list:
        ax.plot(iters, data, color=color, lw=1.2, alpha=0.40, label='Raw')
        if len(data) > 10:
            win = max(5, len(data) // 15)
            ma  = np.convolve(data, np.ones(win)/win, mode='valid')
            ax.plot(iters[win-1:], ma, color=color, lw=2.2, label=f'MA-{win}')
        bi = int(np.argmin(data))
        ax.scatter(iters[bi], data[bi], s=90, c='red', zorder=8,
                   label=f'Best={data[bi]:.2f} @iter{iters[bi]}')
        conv_x = iters[int(len(iters) * 0.75)]
        ax.axvspan(conv_x, iters[-1], alpha=0.07, color='gray')
        ax.axvline(conv_x, color='gray', lw=0.8, ls=':', alpha=0.5)
        ax.text(conv_x, ax.get_ylim()[0], ' conv\n zone',
                fontsize=7, color='gray', va='bottom')
        if use_log and min(data) > 0:
            ax.set_yscale('log')
        ax.set_xlabel("Iteration", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(ylabel, fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, ls='--')
        ax.set_xlim(left=0)

    plt.tight_layout()
    plt.show()


def print_iteration_summary(pso_stats, print_every: int = 10):
    if not pso_stats:
        return
    header = (f"{'Iter':>6} {'Fitness':>14} {'Length':>10} "
              f"{'Smooth':>10} {'Collision':>10}")
    sep = "─" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for s in pso_stats:
        if (s.iteration % print_every == 0
                or s.iteration == pso_stats[-1].iteration):
            print(f"{s.iteration:>6} {s.best_fitness:>14.3f} "
                  f"{s.path_length:>10.3f} {s.smoothness:>10.4f} "
                  f"{s.collision_count:>10d}")
    print(sep + "\n")
