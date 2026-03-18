import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Rectangle, Circle


"绘制柱状障碍物"
def _draw_cylinder_3d(ax, c, color):
    cx, cy, r = c["cx"], c["cy"], c["r"]
    z0, z1    = c["z_min"], c["z_max"]
    theta = np.linspace(0, 2 * np.pi, 40)
    z     = np.linspace(z0, z1, 20)
    Theta, Z = np.meshgrid(theta, z)
    X = cx + r * np.cos(Theta)
    Y = cy + r * np.sin(Theta)
    ax.plot_surface(X, Y, Z, color=color, alpha=0.38, linewidth=0)

    # 顶/底封盖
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

"标记擦边点"
def _mark_warn_3d(ax, path, cylinders):
    """标注擦边最近点"""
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


def _draw_xy_shadow_on_3d(ax3d, path: np.ndarray, z_plane: float, *,
                          color: str, lw: float = 1.6, alpha: float = 0.35,
                          ls: str = ':'):
    """在 3D 图底面叠加路径的 XY 投影“影子线”。

    目的：让 3D 视图在观感上与 XY 俯视图对齐，减少透视/深度排序造成的误判。
    """
    if path is None or len(path) == 0:
        return
    px = path[:, 0]
    py = path[:, 1]
    pz = np.full_like(px, float(z_plane))
    ax3d.plot(px, py, pz, color=color, lw=lw, alpha=alpha, ls=ls, zorder=1)


# ─────────────────────────────────────────────────────────────────
# 主函数1：三视图对比（基于原可用函数扩展）
# ─────────────────────────────────────────────────────────────────
_CYL_COLORS = ['#E74C3C', '#3498DB', '#F39C12', '#27AE60', '#9B59B6']

_PATH_STYLES = {
    "PSO":      dict(color='#8E44AD', lw=2.2, ls='-',  alpha=0.95),
    "B-APFDQN": dict(color='#C0392B', lw=2.0, ls='--', alpha=0.88),
}
_FALLBACK = ['#2980B9', '#27AE60', '#E67E22', '#D35400']

"绘制路径"
def plot_compare_3d(env, pso_path: np.ndarray, pso_metrics: dict,
                    dqn_path: np.ndarray = None, dqn_metrics: dict = None,
                    show_xy_shadow: bool = True,
                    ortho: bool = False,
                    view_mode: str = "perspective"):
    """
    必传：pso_path (np.ndarray, shape N×3)，pso_metrics (dict)
    可选：dqn_path, dqn_metrics —— 不传则只画PSO
    起终点从 env.start / env.goal 读取（与原函数一致）
    """
    # ── 读取起终点（与原函数完全一致的方式）─────────────────────
    sx, sy, sz = env.start   # 如果原函数能工作，这里就没问题
    gx, gy, gz = env.goal

    # ── 布局：左3D + 右上俯视XY + 右下侧视XZ ────────────────────
    fig = plt.figure(figsize=(17, 7))
    ax3d  = fig.add_subplot(1, 3, 1, projection='3d')
    ax_xy = fig.add_subplot(1, 3, 2)
    ax_xz = fig.add_subplot(1, 3, 3)
    fig.suptitle("Path Comparison in the Same 3D Cylindrical Environment",
                 fontsize=13, fontweight='bold')

    # ══════════════════════════════════════════════════════════════
    # 1) 障碍物
    # ══════════════════════════════════════════════════════════════
    for idx, c in enumerate(env.cylinders):
        col        = _CYL_COLORS[idx % len(_CYL_COLORS)]
        cx, cy, r  = c["cx"], c["cy"], c["r"]
        z0, z1     = c["z_min"], c["z_max"]

        # 3D
        _draw_cylinder_3d(ax3d, c, col)
        ax3d.text(cx, cy, z1+2, f"Obs{idx+1}", fontsize=7,
                  color=col, ha='center', fontweight='bold')

        # 俯视 XY：圆形
        circle = Circle((cx, cy), r, color=col, alpha=0.38, zorder=2)
        ax_xy.add_patch(circle)
        t_ = np.linspace(0, 2*np.pi, 80)
        ax_xy.plot(cx+r*np.cos(t_), cy+r*np.sin(t_),
                   color=col, lw=1.2, alpha=0.85, zorder=3)
        ax_xy.text(cx, cy, f"Obs{idx+1}", ha='center', va='center',
                   fontsize=7, color='white', fontweight='bold', zorder=4)

        # 侧视 XZ：矩形
        rect = Rectangle((cx-r, z0), 2*r, z1-z0,
                          color=col, alpha=0.30, zorder=2)
        ax_xz.add_patch(rect)
        ax_xz.plot([cx-r, cx+r, cx+r, cx-r, cx-r],
                   [z0,   z0,   z1,   z1,   z0],
                   color=col, lw=1.2, alpha=0.85, zorder=3)
        ax_xz.text(cx, (z0+z1)/2, f"Obs{idx+1}", ha='center', va='center',
                   fontsize=7, color='white', fontweight='bold', zorder=4)

    # ══════════════════════════════════════════════════════════════
    # 2) 路径（与原函数相同的索引方式）
    # ══════════════════════════════════════════════════════════════
    # 3D 底面影子线的 z 平面：略高于 z_min，避免与底盖完全重合
    z_shadow = float(getattr(env, 'z_min', 0.0))
    z_shadow = z_shadow + 1e-3 * (float(getattr(env, 'z_max', z_shadow + 1.0)) - z_shadow)

    # ── PSO ──────────────────────────────────────────────────────
    if pso_path is not None and len(pso_path) > 0:
        px, py, pz = pso_path[:, 0], pso_path[:, 1], pso_path[:, 2]

        # 3D渐变色
        n_seg = len(px) - 1
        cmap  = plt.cm.plasma
        norm  = mcolors.Normalize(0, n_seg)
        for i in range(n_seg):
            ax3d.plot(px[i:i+2], py[i:i+2], pz[i:i+2],
                      color=cmap(norm(i)), lw=2.2, alpha=0.95,
                      solid_capstyle='round')
        # 色条
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax3d, shrink=0.30, pad=0.02)
        cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(['Start','Mid','Goal'])
        cb.set_label('PSO Progress', fontsize=7)
        # 图例代理
        from matplotlib.lines import Line2D
        pso_proxy = Line2D([0], [0], color=cmap(0.5), lw=2.2, label='PSO Path')

        # 2D投影（单色）
        col_pso = _PATH_STYLES["PSO"]["color"]
        if show_xy_shadow:
            _draw_xy_shadow_on_3d(ax3d, pso_path, z_shadow, color=col_pso)
        ax_xy.plot(px, py, color=col_pso, lw=2.0, ls='-',
                   alpha=0.90, label='PSO Path', zorder=5)
        ax_xz.plot(px, pz, color=col_pso, lw=2.0, ls='-',
                   alpha=0.90, label='PSO Path', zorder=5)

        # 擦边标注
        _mark_warn_3d(ax3d, pso_path, env.cylinders)

    # ── DQN（可选）──────────────────────────────────────────────��
    if dqn_path is not None and len(dqn_path) > 0:
        dx, dy, dz = dqn_path[:, 0], dqn_path[:, 1], dqn_path[:, 2]
        col_dqn = _PATH_STYLES["B-APFDQN"]["color"]
        if show_xy_shadow:
            _draw_xy_shadow_on_3d(ax3d, dqn_path, z_shadow, color=col_dqn, ls='--', alpha=0.28)
        ax3d.plot(dx, dy, dz, color=col_dqn, lw=2.0, ls='--',
                  alpha=0.88, label='B-APFDQN Path', zorder=5)
        ax_xy.plot(dx, dy, color=col_dqn, lw=2.0, ls='--',
                   alpha=0.88, label='B-APFDQN Path', zorder=5)
        ax_xz.plot(dx, dz, color=col_dqn, lw=2.0, ls='--',
                   alpha=0.88, label='B-APFDQN Path', zorder=5)

    # ══════════════════════════════════════════════════════════════
    # 3) 起终点
    # ══════════════════════════════════════════════════════════════
    # 3D
    ax3d.scatter(sx, sy, sz, s=100, c='#2ECC71', marker='o',
                 zorder=10, label='Start', edgecolors='white', linewidths=1.5)
    ax3d.scatter(gx, gy, gz, s=120, c='#E74C3C', marker='*',
                 zorder=10, label='Goal',  edgecolors='white', linewidths=1.0)
    # 俯视
    ax_xy.scatter(sx, sy, s=100, c='#2ECC71', marker='o',
                  zorder=10, label='Start', edgecolors='white', linewidths=1.5)
    ax_xy.scatter(gx, gy, s=120, c='#E74C3C', marker='*',
                  zorder=10, label='Goal',  edgecolors='white', linewidths=1.0)
    # 侧视
    ax_xz.scatter(sx, sz, s=100, c='#2ECC71', marker='o',
                  zorder=10, label='Start', edgecolors='white', linewidths=1.5)
    ax_xz.scatter(gx, gz, s=120, c='#E74C3C', marker='*',
                  zorder=10, label='Goal',  edgecolors='white', linewidths=1.0)

    # ══════════════════════════════════════════════════════════════
    # 4) 坐标轴装饰
    # ══════════════════════════════════════════════════════════════
    ax3d.set_xlabel("X"); ax3d.set_ylabel("Y"); ax3d.set_zlabel("Z")
    ax3d.set_xlim(getattr(env, 'x_min', 0), getattr(env, 'x_max', 1))
    ax3d.set_ylim(getattr(env, 'y_min', 0), getattr(env, 'y_max', 1))
    ax3d.set_zlim(getattr(env, 'z_min', 0), getattr(env, 'z_max', 1))

    if ortho:
        try:
            ax3d.set_proj_type('ortho')
        except Exception:
            pass

    # 视角模式：兼容 main.py 里传入的 view_mode="top"
    if isinstance(view_mode, str) and view_mode.lower() in {"top", "topdown", "top-down"}:
        # 俯视：看向 XY 平面
        try:
            ax3d.view_init(elev=90, azim=-90)
        except Exception:
            pass

    # 尽量保持 3D 盒体比例一致（matplotlib>=3.3）
    try:
        ax3d.set_box_aspect([
            float(getattr(env, 'x_max', 1)) - float(getattr(env, 'x_min', 0)),
            float(getattr(env, 'y_max', 1)) - float(getattr(env, 'y_min', 0)),
            float(getattr(env, 'z_max', 1)) - float(getattr(env, 'z_min', 0)),
        ])
    except Exception:
        pass


    ax3d.legend(loc='upper left', fontsize=8, framealpha=0.7)

    ax_xy.set_xlim(env.x_min, env.x_max); ax_xy.set_ylim(env.y_min, env.y_max)
    ax_xy.set_xlabel("X"); ax_xy.set_ylabel("Y")
    ax_xy.set_title("Top View — XY Plane\n(obstacle avoidance in horizontal)",
                    fontsize=10)
    ax_xy.set_aspect('equal'); ax_xy.grid(True, alpha=0.3, ls='--')
    ax_xy.legend(fontsize=8, loc='best')

    ax_xz.set_xlim(env.x_min, env.x_max); ax_xz.set_ylim(env.z_min, env.z_max)
    ax_xz.set_xlabel("X"); ax_xz.set_ylabel("Z")
    ax_xz.set_title("Side View — XZ Plane\n(altitude variation vs obstacles)",
                    fontsize=10)
    ax_xz.set_aspect('equal'); ax_xz.grid(True, alpha=0.3, ls='--')
    ax_xz.legend(fontsize=8, loc='best')

    # ══════════════════════════════════════════════════════════════
    # 5) 指标文本（与原函数完全一致的位置）
    # ══════════════════════════════════════════════════════════════
    if dqn_metrics:
        text_dqn = "B-APFDQN\n" + "\n".join(
            [f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
             for k, v in dqn_metrics.items()])
        ax3d.text2D(1.02, 0.95, text_dqn, transform=ax3d.transAxes,
                    fontsize=8, verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.3',
                              facecolor='lightyellow', alpha=0.85))

    if pso_metrics:
        text_pso = "PSO\n" + "\n".join(
            [f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
             for k, v in pso_metrics.items()])
        y_pos = 0.68 if dqn_metrics else 0.95
        ax3d.text2D(1.02, y_pos, text_pso, transform=ax3d.transAxes,
                    fontsize=8, verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.3',
                              facecolor='#EBF5FB', alpha=0.85))

    plt.tight_layout()
    plt.show()

"绘制收敛曲线"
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
        (axes[0, 0], scores,  "Best Fitness",      '#8E44AD', True),
        (axes[0, 1], lengths, "Path Length",        '#2980B9', False),
        (axes[1, 0], smooth,  "Smoothness (rad)",   '#E67E22', False),
        (axes[1, 1], collis,  "Collision Count",    '#E74C3C', False),
    ]
    for ax, data, ylabel, color, use_log in cfg_list:
        # 原始曲线（细、半透明）
        ax.plot(iters, data, color=color, lw=1.2, alpha=0.40, label='Raw')

        # 移动平均（粗线）
        if len(data) > 10:
            win = max(5, len(data) // 15)
            ma  = np.convolve(data, np.ones(win)/win, mode='valid')
            ax.plot(iters[win-1:], ma, color=color, lw=2.2, label=f'MA-{win}')

        # 标注最优点
        bi = int(np.argmin(data))
        ax.scatter(iters[bi], data[bi], s=90, c='red', zorder=8,
                   label=f'Best={data[bi]:.2f} @iter{iters[bi]}')

        # 收敛区阴影
        conv_x = iters[int(len(iters) * 0.75)]
        ax.axvspan(conv_x, iters[-1], alpha=0.07, color='gray')
        ax.axvline(conv_x, color='gray', lw=0.8, ls=':', alpha=0.5)
        ax.text(conv_x, ax.get_ylim()[0], ' conv\n zone',
                fontsize=7, color='gray', va='bottom')

        if use_log and min(data) > 0:
            ax.set_yscale('log')

        ax.set_xlabel("Iteration", fontsize=9)
        ax.set_ylabel(ylabel,      fontsize=9)
        ax.set_title(ylabel,       fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, ls='--')
        ax.set_xlim(left=0)

    plt.tight_layout()
    plt.show()


"打印训练日志"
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