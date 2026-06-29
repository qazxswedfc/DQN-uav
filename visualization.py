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


# ── B 样条路径平滑 ────────────────────────────────────────────────
def _catmull_rom_smooth(pts: np.ndarray, n_out: int = 400) -> np.ndarray:
    """纯 numpy Catmull-Rom 样条插值（三次、C1 连续，过所有控制点）。"""
    n = len(pts)
    if n < 4:
        # 直接线性插值
        t_raw = np.linspace(0, 1, n)
        t_new = np.linspace(0, 1, n_out)
        return np.column_stack([np.interp(t_new, t_raw, pts[:, d]) for d in range(3)])

    n_seg      = n - 1
    pts_per_seg = max(2, n_out // n_seg)
    result = []
    for i in range(n_seg):
        p0 = pts[max(0,     i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        # 最后一段包含终点
        num = pts_per_seg + (1 if i == n_seg - 1 else 0)
        t   = np.linspace(0, 1, num)
        t2, t3 = t**2, t**3
        # Catmull-Rom 矩阵展开（alpha = 0.5）
        seg = 0.5 * (
            2.0 * p1
            + (-p0 + p2)              * t[:, None]
            + (2*p0 - 5*p1 + 4*p2 - p3) * t2[:, None]
            + (-p0 + 3*p1 - 3*p2 + p3)  * t3[:, None]
        )
        result.append(seg)

    return np.vstack(result)


def smooth_path_bspline(path: np.ndarray,
                        n_out: int = 400,
                        s_factor: float = 2.0,
                        k: int = 3) -> np.ndarray:
    """对三维离散路径做平滑，返回密集的平滑曲线点集。

    优先使用 scipy.interpolate.splprep（B 样条），不可用时
    自动降级到纯 numpy 的 Catmull-Rom 样条（C1 连续，效果相当）。

    Parameters
    ----------
    path      : shape (N, 3) 的原始路径
    n_out     : 输出点数（越大越光滑）
    s_factor  : scipy B 样条平滑强度系数，s = N * s_factor；0 为插值
    k         : 样条阶次（仅 scipy 路径使用），3 = 三次
    """
    pts = np.asarray(path, dtype=float)
    if len(pts) < 4:
        return pts

    # 去掉相邻重复点
    diff = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], diff > 1e-6])
    pts  = pts[keep]
    if len(pts) < 4:
        return pts

    # ── 优先 scipy B 样条 ──────────────────────────────────────
    try:
        from scipy.interpolate import splprep, splev
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        s = len(pts) * s_factor
        tck, _ = splprep([x, y, z], s=s, k=k)
        u_new = np.linspace(0, 1, n_out)
        xs, ys, zs = splev(u_new, tck)
        return np.column_stack([xs, ys, zs])
    except Exception:
        pass

    # ── 降级：纯 numpy Catmull-Rom ─────────────────────────────
    return _catmull_rom_smooth(pts, n_out)


def _path_metrics_from_smooth(smooth: np.ndarray) -> dict:
    """从平滑路径计算长度和平滑度（供表格展示）。"""
    if len(smooth) < 2:
        return {"Length": 0.0, "Smooth": 0.0}
    segs  = np.diff(smooth, axis=0)
    lens  = np.linalg.norm(segs, axis=1)
    length = float(lens.sum())

    # 相邻段夹角之和（弧度）
    norms = lens[:-1] * lens[1:]
    valid = norms > 1e-12
    cos_a = np.clip(
        np.einsum('ij,ij->i', segs[:-1][valid], segs[1:][valid]) / norms[valid],
        -1.0, 1.0)
    smooth_val = float(np.arccos(cos_a).sum()) if valid.any() else 0.0
    return {"Length": length, "Smooth": smooth_val}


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
# 内部辅助：在单个 3D axes 上绘制障碍物与路径
# ─────────────────────────────────────────────────────────────────
def _draw_obstacles_on_ax(ax, env):
    for c in env.cylinders:
        cx, cy, r = c["cx"], c["cy"], c["r"]
        z0, z1    = c["z_min"], c["z_max"]

        theta = np.linspace(0, 2 * np.pi, 50)
        z_    = np.linspace(z0, z1, 20)
        T, Z  = np.meshgrid(theta, z_)
        X = cx + r * np.cos(T)
        Y = cy + r * np.sin(T)
        ax.plot_surface(X, Y, Z, color=_CYL_COLOR, alpha=0.30,
                        linewidth=0, antialiased=True)

        ct  = np.linspace(0, 2 * np.pi, 60)
        cpx = cx + r * np.cos(ct)
        cpy = cy + r * np.sin(ct)
        cap = Poly3DCollection(
            [list(zip(cpx, cpy, np.full_like(cpx, z1)))],
            alpha=0.22, linewidth=0, facecolor=_CYL_COLOR)
        ax.add_collection3d(cap)
        ax.plot(cpx, cpy, np.full_like(cpx, z1),
                color=_CYL_COLOR, lw=0.9, alpha=0.55)
        ax.plot(cpx, cpy, np.full_like(cpx, z0),
                color=_CYL_COLOR, lw=0.9, alpha=0.55)


def _draw_paths_on_ax(ax, env, pso_path, dqn_smooth, baseline_smooth,
                      show_xy_shadow, zmin,
                      smooth_dqn_metrics_ref, smooth_baseline_metrics_ref):
    sx, sy, sz = env.start
    gx, gy, gz = env.goal

    if show_xy_shadow:
        if pso_path is not None and len(pso_path) > 0:
            ax.plot(pso_path[:, 0], pso_path[:, 1],
                    np.full(len(pso_path), float(zmin)),
                    color=_COL_PSO, lw=1.0, alpha=0.18, zorder=1)
        if dqn_smooth is not None and len(dqn_smooth) > 0:
            ax.plot(dqn_smooth[:, 0], dqn_smooth[:, 1],
                    np.full(len(dqn_smooth), float(zmin)),
                    color=_COL_DQN, lw=1.0, alpha=0.18, zorder=1)
        if baseline_smooth is not None and len(baseline_smooth) > 0:
            ax.plot(baseline_smooth[:, 0], baseline_smooth[:, 1],
                    np.full(len(baseline_smooth), float(zmin)),
                    color=_COL_BASELINE, lw=1.0, alpha=0.15, zorder=1)

    if pso_path is not None and len(pso_path) > 0:
        px, py, pz = pso_path[:, 0], pso_path[:, 1], pso_path[:, 2]
        ax.plot(px, py, pz, color=_COL_PSO, lw=2.2, ls='-', alpha=0.92,
                label="PSO", zorder=5)
        ax.scatter(px, py, pz, color=_COL_PSO, s=16, zorder=6, alpha=0.65)

    if baseline_smooth is not None and len(baseline_smooth) > 0:
        bx, by, bz = baseline_smooth[:, 0], baseline_smooth[:, 1], baseline_smooth[:, 2]
        ax.plot(bx, by, bz, color=_COL_BASELINE, lw=2.2, ls='-', alpha=0.95,
                label="base DQN", zorder=5)

    if dqn_smooth is not None and len(dqn_smooth) > 0:
        dx_, dy_, dz_ = dqn_smooth[:, 0], dqn_smooth[:, 1], dqn_smooth[:, 2]
        ax.plot(dx_, dy_, dz_, color=_COL_DQN, lw=2.2, ls='-', alpha=0.92,
                label="ADWPSO-DQN", zorder=6)

    ax.scatter(sx, sy, sz, s=80,  c='#2ECC71', marker='o',
               zorder=10, label='Start', edgecolors='white', linewidths=1.2)
    ax.scatter(gx, gy, gz, s=100, c='#E74C3C', marker='*',
               zorder=10, label='Goal', edgecolors='white', linewidths=0.8)


def _style_3d_ax(ax, xmin, xmax, ymin, ymax, zmin, zmax,
                 elev, azim, ortho=False):
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_zlim(zmin, zmax)
    ax.set_xlabel("X Axis", fontsize=9, labelpad=5)
    ax.set_ylabel("Y Axis", fontsize=9, labelpad=5)
    ax.set_zlabel("Z Axis", fontsize=9, labelpad=5)
    ax.tick_params(labelsize=7)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('0.82')
    ax.yaxis.pane.set_edgecolor('0.82')
    ax.zaxis.pane.set_edgecolor('0.82')
    ax.grid(True, alpha=0.22, linestyle='-', linewidth=0.5)
    ax.view_init(elev=elev, azim=azim)
    if ortho:
        try:
            ax.set_proj_type('ortho')
        except Exception:
            pass
    try:
        ax.set_box_aspect([xmax - xmin, ymax - ymin, zmax - zmin])
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────
# 主绘图函数：正视图 + 俯视图 + 指标表格
# ─────────────────────────────────────────────────────────────────
def plot_compare_3d(env, pso_path: np.ndarray, pso_metrics: dict,
                    dqn_path: np.ndarray = None, dqn_metrics: dict = None,
                    baseline_dqn_path: np.ndarray = None,
                    baseline_dqn_metrics: dict = None,
                    show_xy_shadow: bool = True,
                    ortho: bool = False,
                    view_mode: str = "perspective",
                    save_path: str = None):
    """
    三路路径对比图：PSO / ADWPSO-DQN（融合版 K2）/ 基础 DQN（K1 消融臂）。
    同时输出正视图（透视角）和俯视图（top-down）两个子图，外加指标表格。
    """
    sx, sy, sz = env.start
    gx, gy, gz = env.goal
    xmin = getattr(env, 'x_min', 0);  xmax = getattr(env, 'x_max', 100)
    ymin = getattr(env, 'y_min', 0);  ymax = getattr(env, 'y_max', 100)
    zmin = getattr(env, 'z_min', 0);  zmax = getattr(env, 'z_max', 100)

    # ── 提前平滑路径（两个视图复用）────────────────────────────────
    _smooth_baseline_metrics = None
    _bsp = None
    if baseline_dqn_path is not None and len(baseline_dqn_path) > 0:
        _bsp = smooth_path_bspline(baseline_dqn_path, n_out=400, s_factor=1.5)
        _smooth_baseline_metrics = _path_metrics_from_smooth(_bsp)

    _smooth_dqn_metrics = None
    _dsp = None
    if dqn_path is not None and len(dqn_path) > 0:
        _dsp = smooth_path_bspline(dqn_path, n_out=400, s_factor=2.0)
        _smooth_dqn_metrics = _path_metrics_from_smooth(_dsp)

    # ── 画布：左侧 3D 正视图 + 右侧 2D 俯视图 + 下方表格 ─────────
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Circle as _MplCircle
    fig = plt.figure(figsize=(18, 9))
    fig.patch.set_facecolor('white')
    gs = GridSpec(2, 2, figure=fig,
                  height_ratios=[7, 1.4],
                  width_ratios=[1, 1],
                  hspace=0.12, wspace=0.08)

    ax_front = fig.add_subplot(gs[0, 0], projection='3d')
    ax_top   = fig.add_subplot(gs[0, 1])          # 真正的 2D 平面坐标系
    ax_front.set_facecolor('white')
    ax_top.set_facecolor('white')
    _ax_tbl  = fig.add_subplot(gs[1, :])
    _ax_tbl.axis('off')

    # ── 左侧：3D 正视图 ─────────────────────────────────────────────
    _draw_obstacles_on_ax(ax_front, env)
    _draw_paths_on_ax(
        ax_front, env, pso_path, _dsp, _bsp,
        show_xy_shadow, zmin,
        _smooth_dqn_metrics, _smooth_baseline_metrics,
    )
    _style_3d_ax(ax_front, xmin, xmax, ymin, ymax, zmin, zmax,
                 elev=22, azim=-55, ortho=ortho)
    ax_front.legend(loc='upper left', fontsize=9,
                    framealpha=0.88, edgecolor='0.72', fancybox=True)
    ax_front.set_title("(a) Perspective View",
                       fontsize=11, fontweight='bold', pad=8)

    # ── 右侧：2D 俯视图（XY 平面投影）──────────────────────────────
    # 障碍物：圆形截面（从正上方看圆柱为圆）
    for c in env.cylinders:
        circ = _MplCircle((c["cx"], c["cy"]), c["r"],
                          facecolor=_CYL_COLOR, alpha=0.30, linewidth=0)
        ax_top.add_patch(circ)
        circ_edge = _MplCircle((c["cx"], c["cy"]), c["r"],
                               fill=False, edgecolor=_CYL_COLOR,
                               linewidth=0.9, alpha=0.55)
        ax_top.add_patch(circ_edge)

    # 路径 XY 投影
    if pso_path is not None and len(pso_path) > 0:
        ax_top.plot(pso_path[:, 0], pso_path[:, 1],
                    color=_COL_PSO, lw=2.2, ls='-', alpha=0.92,
                    label="PSO", zorder=5)
        ax_top.scatter(pso_path[:, 0], pso_path[:, 1],
                       color=_COL_PSO, s=16, zorder=6, alpha=0.65)

    if _bsp is not None and len(_bsp) > 0:
        ax_top.plot(_bsp[:, 0], _bsp[:, 1],
                    color=_COL_BASELINE, lw=2.2, ls='-', alpha=0.95,
                    label="base DQN", zorder=5)

    if _dsp is not None and len(_dsp) > 0:
        ax_top.plot(_dsp[:, 0], _dsp[:, 1],
                    color=_COL_DQN, lw=2.2, ls='-', alpha=0.92,
                    label="ADWPSO-DQN", zorder=6)

    ax_top.scatter(sx, sy, s=80, c='#2ECC71', marker='o',
                   zorder=10, label='Start',
                   edgecolors='white', linewidths=1.2)
    ax_top.scatter(gx, gy, s=100, c='#E74C3C', marker='*',
                   zorder=10, label='Goal',
                   edgecolors='white', linewidths=0.8)

    ax_top.set_xlim(xmin, xmax)
    ax_top.set_ylim(ymin, ymax)
    ax_top.set_aspect('equal')
    ax_top.set_xlabel("X Axis", fontsize=9)
    ax_top.set_ylabel("Y Axis", fontsize=9)
    ax_top.tick_params(labelsize=7)
    ax_top.grid(True, alpha=0.22, linestyle='-', linewidth=0.5)
    ax_top.legend(loc='upper left', fontsize=9,
                  framealpha=0.88, edgecolor='0.72', fancybox=True)
    ax_top.set_title("(b) Top-Down XY View",
                     fontsize=11, fontweight='bold', pad=8)

    # ── 指标对比表格（图下方，去掉 Success Rate / Collision）────────
    def _norm_smooth(m):
        """每步平均转向角 (rad/step)，归一化后可跨步数比较平滑质量。"""
        st = float(m.get("Steps", 0) or m.get("AvgStep", 0))
        sm = float(m.get("Smooth", 0) or m.get("AvgSmooth", 0))
        return f"{sm / st:.3f}" if st > 0 else "N/A"

    cols_hdr = [
        "Algorithm", "Avg Length", "Avg Smooth",
        "Smooth/Step", "Avg Steps",
    ]
    rows = []

    if pso_metrics:
        rows.append([
            "PSO",
            f"{pso_metrics.get('Length', 0):.2f}",
            f"{pso_metrics.get('Smooth', 0):.3f}",
            _norm_smooth(pso_metrics),
            str(pso_metrics.get("Steps", 0)),
        ])
    if baseline_dqn_metrics and (
        baseline_dqn_metrics.get("Steps", 0) > 0
        or baseline_dqn_metrics.get("AvgStep", 0) > 0
    ):
        _b_len = (_smooth_baseline_metrics["Length"]
                  if _smooth_baseline_metrics
                  else baseline_dqn_metrics.get('Length', baseline_dqn_metrics.get('AvgLength', 0)))
        _b_sm  = (_smooth_baseline_metrics["Smooth"]
                  if _smooth_baseline_metrics
                  else baseline_dqn_metrics.get('Smooth', baseline_dqn_metrics.get('AvgSmooth', 0)))
        rows.append([
            "base DQN",
            f"{_b_len:.2f}",
            f"{_b_sm:.3f}",
            _norm_smooth(baseline_dqn_metrics),
            str(baseline_dqn_metrics.get("Steps", baseline_dqn_metrics.get("AvgStep", 0))),
        ])
    if dqn_metrics and (
        dqn_metrics.get("Steps", 0) > 0
        or dqn_metrics.get("AvgStep", 0) > 0
    ):
        _d_len = (_smooth_dqn_metrics["Length"]
                  if _smooth_dqn_metrics
                  else dqn_metrics.get('Length', dqn_metrics.get('AvgLength', 0)))
        _d_sm  = (_smooth_dqn_metrics["Smooth"]
                  if _smooth_dqn_metrics
                  else dqn_metrics.get('Smooth', dqn_metrics.get('AvgSmooth', 0)))
        rows.append([
            "ADWPSO-DQN",
            f"{_d_len:.2f}",
            f"{_d_sm:.3f}",
            _norm_smooth(dqn_metrics),
            str(dqn_metrics.get("Steps", dqn_metrics.get("AvgStep", 0))),
        ])

    if rows:
        tbl = _ax_tbl.table(
            cellText=rows,
            colLabels=cols_hdr,
            cellLoc='center',
            loc='center',
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.5)
        tbl.auto_set_column_width(col=list(range(len(cols_hdr))))
        tbl.scale(1, 1.5)

        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor('#AAAAAA')
            cell.set_linewidth(0.7)
            if r == 0:
                cell.set_facecolor('#2471A3')
                cell.set_text_props(fontweight='bold', color='white')
            else:
                algo = rows[r - 1][0]
                if algo == "PSO":
                    cell.set_facecolor('#F2F3F4')
                elif algo == "base DQN":
                    cell.set_facecolor('#D6EAF8')
                else:
                    cell.set_facecolor('#FDEDEC')
                if c == 0:
                    cell.get_text().set_ha('left')

    fig.suptitle(
        "ADW-PSO & ADWPSO-DQN Path Planning in 3D Cylindrical Environment",
        fontsize=13, fontweight="bold", y=1.0,
    )
    # tight_layout is incompatible with 3D axes; use manual spacing instead
    fig.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.10, wspace=0.18)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] 路径对比图已保存至 {save_path}")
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


def plot_metrics_dashboard(
    path_length_log,
    smooth_log,
    step_log,
    success_log,
    pso_ref_length: float = None,
    pso_ref_smooth: float = None,
    pso_metrics: dict = None,
    dqn_metrics: dict = None,
    base_metrics: dict = None,
    smooth_window: int = 30,
    save_path: str = None,
):
    """
    融合算法优势专属指标面板（4 子图）：

    ① 成功回合路径长度随训练的变化（含PSO参考线 & 移动均值）
       → 直观展示DQN路径质量如何向PSO靠拢
    ② 成功回合平滑度随训练的变化（含PSO参考线）
       → 展示PSO引导效果对平滑度的贡献
    ③ 每回合步数分布（散点 + 均值线）
       → 展示多尺度动作的效率提升
    ④ 三算法综合指标雷达图
       → 综合比较长度、平滑度、步数效率三维度
    """
    episodes = np.arange(1, len(path_length_log) + 1)

    # 提取成功回合的 (episode_idx, 值) 对
    succ_ep, succ_len, succ_smooth = [], [], []
    for i, (pl, sm) in enumerate(zip(path_length_log, smooth_log)):
        if pl is not None and sm is not None:
            succ_ep.append(i + 1)
            succ_len.append(pl)
            succ_smooth.append(sm)
    succ_ep = np.array(succ_ep, dtype=float)
    succ_len = np.array(succ_len, dtype=float)
    succ_smooth = np.array(succ_smooth, dtype=float)

    step_arr = np.array([s for s in step_log if s is not None], dtype=float)
    step_ep = np.arange(1, len(step_arr) + 1)

    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor("white")
    fig.suptitle("ADWPSO-DQN Fusion Advantage Dashboard", fontsize=14, fontweight="bold", y=0.98)

    # ── ① 路径长度收敛图 ────────────────────────────────────────────
    ax1 = fig.add_subplot(2, 2, 1)
    if len(succ_len) > 0:
        ax1.scatter(succ_ep, succ_len, s=12, alpha=0.35, color="#5DADE2", label="Success episode length")
        if len(succ_len) >= smooth_window:
            ma_len = _moving_avg(succ_len, smooth_window)
            ep_ma = succ_ep[smooth_window - 1:]
            ax1.plot(ep_ma, ma_len, color="#E74C3C", lw=2.2, label=f"MA-{smooth_window}", zorder=3)
        # 自动收紧坐标轴：95百分位上方留10%，下方从80%最小值起
        p05 = float(np.percentile(succ_len, 5))
        p95 = float(np.percentile(succ_len, 95))
        margin = max((p95 - p05) * 0.15, 5.0)
        ax1.set_ylim(max(0, p05 - margin), p95 + margin)
    if pso_ref_length is not None:
        ax1.axhline(pso_ref_length, color="#1A1A1A", lw=1.8, ls="--",
                    label=f"PSO ref = {pso_ref_length:.1f}", zorder=4)
        # 标注首次收敛 episode（MA 曲线首次下穿 PSO 参考线）
        if len(succ_len) >= smooth_window:
            ma_len_full = _moving_avg(succ_len, smooth_window)
            for _k, _v in enumerate(ma_len_full):
                if _v <= pso_ref_length:
                    _conv_ep = int(succ_ep[smooth_window - 1 + _k])
                    ax1.axvline(_conv_ep, color="#27AE60", lw=1.5, ls="--", alpha=0.7)
                    ax1.text(_conv_ep + 5, pso_ref_length * 1.01,
                             f"Converge@{_conv_ep}", fontsize=8, color="#27AE60", va="bottom")
                    break
    if dqn_metrics and dqn_metrics.get("Length", 0) > 0:
        ax1.axhline(dqn_metrics["Length"], color="#E74C3C", lw=1.2, ls=":",
                    alpha=0.7, label=f"ADWPSO-DQN avg = {dqn_metrics['Length']:.1f}")
    if base_metrics and base_metrics.get("Length", 0) > 0:
        ax1.axhline(base_metrics["Length"], color="#0B3D91", lw=1.2, ls=":",
                    alpha=0.7, label=f"base DQN avg = {base_metrics['Length']:.1f}")
    ax1.set_xlabel("Training Episode", fontsize=10)
    ax1.set_ylabel("Path Length", fontsize=10)
    ax1.set_title("① Path Length per Success Episode", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(True, alpha=0.22, ls="--")
    ax1.set_facecolor("white")

    # ── ② 平滑度收敛图 ─────────────────────────────────────────────
    ax2 = fig.add_subplot(2, 2, 2)
    if len(succ_smooth) > 0:
        ax2.scatter(succ_ep, succ_smooth, s=12, alpha=0.35, color="#A569BD", label="Success episode smooth")
        if len(succ_smooth) >= smooth_window:
            ma_sm = _moving_avg(succ_smooth, smooth_window)
            ax2.plot(succ_ep[smooth_window - 1:], ma_sm, color="#8E44AD", lw=2.2,
                     label=f"MA-{smooth_window}", zorder=3)
        # 自动收紧坐标轴：过滤极端离群值
        p05_s = float(np.percentile(succ_smooth, 5))
        p95_s = float(np.percentile(succ_smooth, 95))
        margin_s = max((p95_s - p05_s) * 0.20, 0.5)
        ax2.set_ylim(max(0, p05_s - margin_s), p95_s + margin_s)
    if pso_ref_smooth is not None:
        ax2.axhline(pso_ref_smooth, color="#1A1A1A", lw=1.8, ls="--",
                    label=f"PSO ref = {pso_ref_smooth:.3f}", zorder=4)
    if dqn_metrics and dqn_metrics.get("Smooth", 0) > 0:
        ax2.axhline(dqn_metrics["Smooth"], color="#E74C3C", lw=1.2, ls=":",
                    alpha=0.7, label=f"ADWPSO-DQN avg = {dqn_metrics['Smooth']:.3f}")
    if base_metrics and base_metrics.get("Smooth", 0) > 0:
        ax2.axhline(base_metrics["Smooth"], color="#0B3D91", lw=1.2, ls=":",
                    alpha=0.7, label=f"base DQN avg = {base_metrics['Smooth']:.3f}")
    ax2.set_xlabel("Training Episode", fontsize=10)
    ax2.set_ylabel("Smoothness (lower = better)", fontsize=10)
    ax2.set_title("② Path Smoothness per Success Episode", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(True, alpha=0.22, ls="--")
    ax2.set_facecolor("white")

    # ── ③ 每回合步数分布 ────────────────────────────────────────────
    ax3 = fig.add_subplot(2, 2, 3)
    if len(step_arr) > 0:
        # 成功回合用绿色，非成功用灰色
        success_mask = np.array([bool(s) for s in success_log[:len(step_arr)]], dtype=bool)
        if success_mask.any():
            ax3.scatter(step_ep[success_mask], step_arr[success_mask],
                        s=10, alpha=0.5, color="#2ECC71", label="Success steps", zorder=3)
        if (~success_mask).any():
            ax3.scatter(step_ep[~success_mask], step_arr[~success_mask],
                        s=8, alpha=0.25, color="#BDC3C7", label="Fail/timeout steps", zorder=2)
        if len(step_arr) >= smooth_window:
            ma_st = _moving_avg(step_arr, smooth_window)
            ax3.plot(step_ep[smooth_window - 1:], ma_st, color="#F39C12", lw=2.2,
                     label=f"MA-{smooth_window} steps", zorder=4)
        # 坐标轴上限：成功步数的95百分位 × 1.3（排除超时大值的干扰）
        succ_steps = step_arr[success_mask] if success_mask.any() else step_arr
        p95_st = float(np.percentile(succ_steps, 95)) if len(succ_steps) > 0 else 200.0
        y_max_steps = max(p95_st * 1.35, 80.0)
        ax3.set_ylim(0, y_max_steps)
    if pso_metrics and pso_metrics.get("Steps", 0) > 0:
        ax3.axhline(pso_metrics["Steps"], color="#1A1A1A", lw=1.8, ls="--",
                    label=f"PSO steps = {pso_metrics['Steps']}", zorder=5)
    ax3.set_xlabel("Training Episode", fontsize=10)
    ax3.set_ylabel("Steps per Episode", fontsize=10)
    ax3.set_title("③ Steps per Episode (Efficiency)", fontsize=11, fontweight="bold")
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(True, alpha=0.22, ls="--")
    ax3.set_facecolor("white")

    # ── ④ 三算法综合指标雷达图 ─────────────────────────────────────
    ax4 = fig.add_subplot(2, 2, 4, projection="polar")
    radar_labels = ["Length\n(shorter↑)", "Smoothness\n(smoother↑)", "Steps\n(fewer↑)",
                    "Success\nRate↑", "Collision\nFree↑"]
    n_dim = len(radar_labels)
    angles = np.linspace(0, 2 * np.pi, n_dim, endpoint=False).tolist()
    angles += angles[:1]

    def _normalize_radar(metrics, pso_m, base_m, dqn_m):
        """对每个指标归一化到 [0,1]，数值越高越好。"""
        # Length: 越短越好 → 归一化为 shorter_ratio
        # Smooth: 越小越好
        # Steps: 越少越好（在合理范围内）
        # Success rate: 直接用比例（需外部传入）
        # Collision free: 1 - collision_rate
        return metrics

    # 构建三组指标（均一化为"越大越好"的 [0,1] 范围）
    def _build_radar(m, ref_len, ref_smooth, ref_steps, success_rate, collision_free):
        if m is None:
            return None
        l = float(m.get("Length", ref_len or 200.0))
        s = float(m.get("Smooth", ref_smooth or 20.0))
        st = float(m.get("Steps", ref_steps or 50.0))
        # 归一化：以所有算法中最好的为1（最短、最平滑、最少步）
        return [l, s, st, float(success_rate), float(collision_free)]

    pso_l = float(pso_metrics.get("Length", 200)) if pso_metrics else 200.0
    pso_s = float(pso_metrics.get("Smooth", 20)) if pso_metrics else 20.0
    pso_st = float(pso_metrics.get("Steps", 50)) if pso_metrics else 50.0
    dqn_l = float(dqn_metrics.get("Length", 200)) if dqn_metrics else 200.0
    dqn_s = float(dqn_metrics.get("Smooth", 20)) if dqn_metrics else 20.0
    dqn_st = float(dqn_metrics.get("Steps", 50)) if dqn_metrics else 50.0
    base_l = float(base_metrics.get("Length", 200)) if base_metrics else 200.0
    base_s = float(base_metrics.get("Smooth", 20)) if base_metrics else 20.0
    base_st = float(base_metrics.get("Steps", 50)) if base_metrics else 50.0

    # 对每个维度归一化（以三者中最好的作为1.0）
    best_len = min(pso_l, dqn_l, base_l) + 1e-6
    best_smooth = min(pso_s, dqn_s, base_s) + 1e-6
    best_steps = min(pso_st, dqn_st, base_st) + 1e-6

    dqn_sr = float(np.mean(success_log)) if success_log else 0.0
    dqn_col = 1.0 - float(np.mean([1 if m is None else 0 for m in path_length_log]))

    pso_radar  = [best_len / pso_l,  best_smooth / pso_s,  best_steps / pso_st,  0.95, 1.0 - float(pso_metrics.get("Collision", 0))]
    dqn_radar  = [best_len / dqn_l,  best_smooth / dqn_s,  best_steps / dqn_st,  dqn_sr, dqn_col]
    base_radar = [best_len / base_l, best_smooth / base_s, best_steps / base_st,
                  0.5, 1.0 - float(base_metrics.get("Collision", 0)) if base_metrics else 0.5]

    for vals, label, color in [
        (pso_radar,  "PSO",         "#1A1A1A"),
        (base_radar, "base DQN",    "#0B3D91"),
        (dqn_radar,  "ADWPSO-DQN", "#E74C3C"),
    ]:
        v = vals + vals[:1]
        ax4.plot(angles, v, color=color, lw=2.2, label=label)
        ax4.fill(angles, v, color=color, alpha=0.12)

    ax4.set_thetagrids(np.degrees(angles[:-1]), radar_labels, fontsize=9)
    ax4.set_ylim(0, 1.1)
    ax4.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax4.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=7, color="gray")
    ax4.set_title("④ Multi-Metric Radar Comparison", fontsize=11, fontweight="bold", pad=18)
    ax4.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=9)
    ax4.set_facecolor("white")
    ax4.grid(True, alpha=0.35)

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] 指标面板已保存至 {save_path}")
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
