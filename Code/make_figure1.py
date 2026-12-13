"""Draw Figure 1 from the published source tables."""

from artwork import new_figure, open_data, save_figure
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, FancyArrowPatch, PathPatch
from matplotlib.path import Path


def load_csv_section(filepath, header_line):
    rows = []
    reading = False
    with open_data(filepath) as f:
        for line in f:
            s = line.strip()
            if not reading:
                if s == header_line:
                    reading = True
                continue
            if not s or s.startswith("#"):
                if rows:
                    break
                continue
            parts = s.split(",")
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                if rows:
                    break
    return np.array(rows)


fig1c = load_csv_section("Figure_1.txt", "x,m2,m3,m5")
fig1d = load_csv_section("Figure_1.txt", "m,alpha_m,a_m_times_alpha_m")

# Palette directly inspired by Reference Fig. 6 (Hypergraphs) & Ref Fig. 4
C_BLUE = "#2B7BB9"  # Strategy C (Nature steel blue)
C_RED = "#A63A2B"  # Strategy D (Nature brick red)
C_SAND = "#DFC48F"  # 2-candidate pool envelope (warm sand)
C_SAND_DARK = "#886427"  # 2-candidate accent / dashed arrow
C_TEAL = "#7BC8C4"  # 3-candidate pool envelope (soft translucent teal)
C_TEAL_DARK = "#267774"  # 3-candidate accent / dashed arrow
C_WAVE = "#F29F4B"  # Warm orange stochastic wave (Ref Fig. 4 style)
C_INK = "#1D242B"  # Crisp dark charcoal
C_MUTED = "#64707D"  # Muted slate for subtle labels

fig = new_figure(178, 136)


def draw_capsule(ax, p1, p2, r, color, alpha=0.45, zorder=1):
    """Smooth 2-hyperedge dumbbell/capsule enclosing p1 and p2 (Ref Fig. 6 style)."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    v = p2 - p1
    ang = np.arctan2(v[1], v[0])
    t1 = np.linspace(ang + np.pi / 2, ang + 3 * np.pi / 2, 32)
    t2 = np.linspace(ang - np.pi / 2, ang + np.pi / 2, 32)
    arc1 = p1 + r * np.column_stack([np.cos(t1), np.sin(t1)])
    arc2 = p2 + r * np.column_stack([np.cos(t2), np.sin(t2)])
    perp = np.array([-np.sin(ang), np.cos(ang)])
    mid = 0.5 * (p1 + p2)
    m_bot = mid - (0.76 * r) * perp
    m_top = mid + (0.76 * r) * perp

    verts, codes = [arc1[0]], [Path.MOVETO]
    for pt in arc1[1:]:
        verts.append(pt)
        codes.append(Path.LINETO)
    verts.extend([m_bot, arc2[0]])
    codes.extend([Path.CURVE3, Path.CURVE3])
    for pt in arc2[1:]:
        verts.append(pt)
        codes.append(Path.LINETO)
    verts.extend([m_top, arc1[0]])
    codes.extend([Path.CURVE3, Path.CURVE3])
    verts.append(arc1[0])
    codes.append(Path.CLOSEPOLY)

    ax.add_patch(
        PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder)
    )


def draw_tri_blob(ax, pts, r, color, alpha=0.38, pinch=0.72, zorder=1):
    """Smooth 3-hyperedge organic trefoil/triangle blob (Ref Fig. 6 style)."""
    pts = [np.asarray(p, float) for p in pts]
    center = np.mean(pts, axis=0)
    angles = [np.arctan2(p[1] - center[1], p[0] - center[0]) for p in pts]
    pts = [pts[i] for i in np.argsort(angles)]

    verts, codes = [], []
    arc_starts, arc_ends = [], []
    n = len(pts)
    for i in range(n):
        p_prev, p_curr, p_next = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
        a_in = np.arctan2(p_curr[1] - p_prev[1], p_curr[0] - p_prev[0]) - np.pi / 2
        a_out = np.arctan2(p_next[1] - p_curr[1], p_next[0] - p_curr[0]) - np.pi / 2
        while a_out < a_in:
            a_out += 2 * np.pi
        ts = np.linspace(a_in, a_out, 24)
        arc = p_curr + r * np.column_stack([np.cos(ts), np.sin(ts)])
        arc_starts.append(arc[0])
        arc_ends.append(arc[-1])
        if i == 0:
            verts.append(arc[0])
            codes.append(Path.MOVETO)
        else:
            mid = 0.5 * (arc_ends[i - 1] + arc[0])
            ctrl = mid + (1.0 - pinch) * (center - mid)
            verts.extend([ctrl, arc[0]])
            codes.extend([Path.CURVE3, Path.CURVE3])
        for pt in arc[1:]:
            verts.append(pt)
            codes.append(Path.LINETO)

    mid = 0.5 * (arc_ends[-1] + arc_starts[0])
    ctrl = mid + (1.0 - pinch) * (center - mid)
    verts.extend([ctrl, arc_starts[0]])
    codes.extend([Path.CURVE3, Path.CURVE3])
    verts.append(arc_starts[0])
    codes.append(Path.CLOSEPOLY)

    ax.add_patch(
        PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder)
    )


def draw_node(ax, x, y, r, color, label=None, zorder=5):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=C_INK, lw=0.95, zorder=zorder))
    if label:
        ax.text(
            x,
            y - 0.002,
            label,
            fontsize=6.0,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=zorder + 1,
        )


# TOP HALF: Isotropic vector illustration canvas (Panels a and b)

ax_top = fig.add_axes([0.02, 0.44, 0.96, 0.54], frameon=False)
ax_top.set_xlim(0, 2.313)
ax_top.set_ylim(0, 1.0)
ax_top.set_aspect("equal")
ax_top.axis("off")

# Panel labels
ax_top.text(0.01, 0.975, "a", fontsize=9.5, fontweight="bold", color=C_INK, va="top", ha="left")
ax_top.text(0.96, 0.975, "b", fontsize=9.5, fontweight="bold", color=C_INK, va="top", ha="left")

# ------------------------------------------------------------------------------
# PANEL A: Well-mixed population with organic 2-candidate & 3-candidate pools
# ------------------------------------------------------------------------------
ax_top.text(
    0.43, 0.970, "Finite competition pools", fontsize=7.5, color=C_INK, ha="center", va="top"
)

pop_ring = Circle(
    (0.43, 0.545), 0.365, facecolor="none", edgecolor="#D8E0E8", lw=0.85, ls=(0, (3, 3)), zorder=0
)
ax_top.add_patch(pop_ring)

p2_C = (0.30, 0.705)
p2_D = (0.53, 0.745)
p3_C1 = (0.29, 0.43)
p3_C2 = (0.48, 0.31)
p3_D = (0.59, 0.49)

# Ambient nodes positioned cleanly away from all text labels
ambient_C = [(0.155, 0.58), (0.695, 0.65), (0.23, 0.295), (0.665, 0.345)]
ambient_D = [(0.195, 0.79), (0.17, 0.42), (0.41, 0.585), (0.58, 0.24)]

draw_capsule(ax_top, p2_C, p2_D, r=0.070, color=C_SAND, alpha=0.52, zorder=1)
draw_tri_blob(ax_top, [p3_C1, p3_C2, p3_D], r=0.072, color=C_TEAL, alpha=0.40, pinch=0.72, zorder=1)

for nx, ny in ambient_C:
    ax_top.add_patch(
        Circle((nx, ny), 0.030, facecolor=C_BLUE, edgecolor=C_INK, lw=0.65, alpha=0.35, zorder=2)
    )
for nx, ny in ambient_D:
    ax_top.add_patch(
        Circle((nx, ny), 0.030, facecolor=C_RED, edgecolor=C_INK, lw=0.65, alpha=0.35, zorder=2)
    )

draw_node(ax_top, *p2_C, 0.038, C_BLUE, "C", zorder=5)
draw_node(ax_top, *p2_D, 0.038, C_RED, "D", zorder=5)
draw_node(ax_top, *p3_C1, 0.038, C_BLUE, "C", zorder=5)
draw_node(ax_top, *p3_C2, 0.038, C_BLUE, "C", zorder=5)
draw_node(ax_top, *p3_D, 0.038, C_RED, "D", zorder=5)

arc_g = FancyArrowPatch(
    (p3_C1[0] + 0.025, p3_C1[1] - 0.028),
    (p3_C2[0] - 0.028, p3_C2[1] + 0.024),
    connectionstyle="arc3,rad=0.25",
    arrowstyle="<->",
    mutation_scale=5.5,
    color=C_INK,
    lw=0.75,
    ls="--",
    zorder=6,
)
ax_top.add_patch(arc_g)
ax_top.text(
    0.34, 0.315, r"$\Gamma_{CC}$", fontsize=6.8, color=C_INK, ha="center", va="center", zorder=7
)

ax_top.text(
    0.415,
    0.818,
    r"$m=2$",
    fontsize=7.0,
    fontweight="bold",
    color=C_SAND_DARK,
    ha="center",
    va="bottom",
)
ax_top.text(
    0.678,
    0.455,
    r"$m=3$",
    fontsize=7.0,
    fontweight="bold",
    color=C_TEAL_DARK,
    ha="left",
    va="center",
)

# Clean floating model weight formula at bottom of Panel a
ax_top.text(
    0.43,
    0.105,
    r"Weight  $F_a = \exp(\beta\pi_{s_a} + \sigma z_a)$",
    fontsize=6.7,
    color=C_INK,
    ha="center",
    va="center",
)
ax_top.text(
    0.43,
    0.045,
    r"Selection  $p_a = F_a / \sum_b F_b$",
    fontsize=6.7,
    color=C_MUTED,
    ha="center",
    va="center",
)

# Dashed curved callout arrows (Ref Fig. 6 style)
ax_top.add_patch(
    FancyArrowPatch(
        (0.60, 0.755),
        (1.01, 0.79),
        connectionstyle="arc3,rad=-0.15",
        arrowstyle="-|>",
        mutation_scale=8.0,
        color=C_SAND_DARK,
        lw=1.05,
        ls=(0, (3, 2.2)),
        zorder=4,
    )
)
ax_top.add_patch(
    FancyArrowPatch(
        (0.665, 0.41),
        (1.01, 0.34),
        connectionstyle="arc3,rad=0.14",
        arrowstyle="-|>",
        mutation_scale=8.0,
        color=C_TEAL_DARK,
        lw=1.05,
        ls=(0, (3, 2.2)),
        zorder=4,
    )
)

# ------------------------------------------------------------------------------
# PANEL B: Minimalist mechanism comparison (Top: m=2 matched law; Bottom: m=3 lottery)
# ------------------------------------------------------------------------------
# Upper box: Pairwise (m = 2) — generous top breathing room for header
frame_m2 = FancyBboxPatch(
    (1.02, 0.645),
    1.26,
    0.315,
    boxstyle="round,pad=0.0,rounding_size=0.035",
    facecolor="white",
    edgecolor=C_SAND_DARK,
    lw=0.85,
    zorder=1,
)
ax_top.add_patch(frame_m2)
ax_top.text(
    1.055, 0.935, r"$m=2$", fontsize=7.0, fontweight="bold", color=C_SAND_DARK, ha="left", va="top"
)
ax_top.text(2.245, 0.935, r"$CD$", fontsize=6.1, color=C_MUTED, ha="right", va="top")


def draw_joint_contour(ax, cx, cy, label_top):
    ax.annotate(
        "",
        xy=(cx + 0.115, cy - 0.055),
        xytext=(cx - 0.085, cy - 0.055),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=5.2, color=C_INK, lw=0.65),
    )
    ax.annotate(
        "",
        xy=(cx - 0.085, cy + 0.075),
        xytext=(cx - 0.085, cy - 0.055),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=5.2, color=C_INK, lw=0.65),
    )
    ax.text(cx + 0.122, cy - 0.057, r"$z_C$", fontsize=6.2, color=C_BLUE, ha="left", va="center")
    ax.text(cx - 0.095, cy + 0.070, r"$z_D$", fontsize=6.2, color=C_RED, ha="right", va="center")
    for w, h, a in [(0.118, 0.058, 0.25), (0.078, 0.038, 0.45), (0.038, 0.019, 0.72)]:
        ax.add_patch(
            Ellipse(
                (cx + 0.01, cy + 0.006),
                width=w,
                height=h,
                angle=35,
                facecolor=C_SAND,
                edgecolor=C_SAND_DARK,
                lw=0.45,
                alpha=a,
                zorder=2,
            )
        )
    ax.text(
        cx + 0.015, cy + 0.086, label_top, fontsize=6.2, color=C_MUTED, ha="center", va="bottom"
    )


draw_joint_contour(ax_top, 1.19, 0.735, "Strategy-shared")
ax_top.text(
    1.385, 0.742, "=", fontsize=10.0, fontweight="bold", color=C_INK, ha="center", va="center"
)
draw_joint_contour(ax_top, 1.56, 0.735, "Mixed")

ax_top.annotate(
    "",
    xy=(1.86, 0.742),
    xytext=(1.74, 0.742),
    arrowprops=dict(arrowstyle="-|>", mutation_scale=7.0, color=C_MUTED, lw=0.85),
)
ax_top.text(
    2.07,
    0.772,
    r"$P_2^{\mathrm{M}} = P_2^{\mathrm{SS}}$",
    fontsize=8.2,
    fontweight="bold",
    color=C_INK,
    ha="center",
    va="center",
)

# Lower box: Multi-candidate (m >= 3)
frame_m3 = FancyBboxPatch(
    (1.02, 0.035),
    1.26,
    0.560,
    boxstyle="round,pad=0.0,rounding_size=0.035",
    facecolor="white",
    edgecolor=C_TEAL_DARK,
    lw=0.85,
    zorder=1,
)
ax_top.add_patch(frame_m3)
ax_top.text(
    1.055, 0.570, r"$m=3$", fontsize=7.0, fontweight="bold", color=C_TEAL_DARK, ha="left", va="top"
)
ax_top.text(2.245, 0.570, r"$CCD$", fontsize=6.1, color=C_MUTED, ha="right", va="top")

ax_top.plot([1.65, 1.65], [0.075, 0.515], color="#DCE3EA", lw=0.7, ls="--")


def draw_wave(ax, x0, x1, y0, amp, phase, color, lw=1.35):
    xs = np.linspace(x0, x1, 80)
    t = (xs - x0) / (x1 - x0)
    ys = y0 + amp * (
        0.65 * np.sin(2.5 * np.pi * t + phase) + 0.35 * np.cos(4.2 * np.pi * t - phase)
    )
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=3)


# --- Left side of m=3: Strategy-shared (Locked fluctuations) ---
ax_top.text(
    1.335,
    0.512,
    r"$\Gamma_{CC}^{\mathrm{SS}}=v$",
    fontsize=6.35,
    fontweight="bold",
    color=C_INK,
    ha="center",
    va="top",
)
draw_wave(ax_top, 1.11, 1.41, 0.388, 0.025, 0.6, C_WAVE, lw=1.45)

base_y = 0.135
bar_w = 0.066
xs_ss = [1.16, 1.29, 1.46]
hs_ss = [0.052, 0.052, 0.148]
cols_ss = [C_BLUE, C_BLUE, C_RED]
labs_ss = ["C", "C", "D"]

ax_top.plot([1.09, 1.56], [base_y, base_y], color=C_INK, lw=0.75, zorder=2)
ax_top.annotate(
    "",
    xy=(1.16, 0.240),
    xytext=(1.23, 0.352),
    arrowprops=dict(arrowstyle="-|>", mutation_scale=5.5, color=C_WAVE, lw=0.85),
)
ax_top.annotate(
    "",
    xy=(1.29, 0.240),
    xytext=(1.27, 0.352),
    arrowprops=dict(arrowstyle="-|>", mutation_scale=5.5, color=C_WAVE, lw=0.85),
)

for bx, bh, bc, bl in zip(xs_ss, hs_ss, cols_ss, labs_ss):
    ax_top.add_patch(
        FancyBboxPatch(
            (bx - bar_w / 2, base_y),
            bar_w,
            bh,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor=bc,
            edgecolor=C_INK,
            lw=0.75,
            alpha=0.88,
            zorder=4,
        )
    )
    ax_top.text(
        bx, base_y - 0.018, bl, fontsize=6.2, fontweight="bold", color=bc, ha="center", va="top"
    )

ax_top.text(1.335, 0.065, r"$F_a$", fontsize=6.3, color=C_MUTED, ha="center", va="center")

# --- Right side of m=3: Mixed (Partly independent / hedged) ---
ax_top.text(
    1.965,
    0.512,
    r"$\Gamma_{CC}^{\mathrm{M}}<v$",
    fontsize=6.35,
    fontweight="bold",
    color=C_TEAL_DARK,
    ha="center",
    va="top",
)
draw_wave(ax_top, 1.72, 1.88, 0.388, 0.023, 0.5, C_WAVE, lw=1.35)
draw_wave(ax_top, 1.91, 2.07, 0.388, 0.023, 3.1, C_TEAL_DARK, lw=1.35)

xs_m = [1.80, 1.95, 2.12]
hs_m = [0.052, 0.168, 0.148]
cols_m = [C_BLUE, C_BLUE, C_RED]
labs_m = ["C", "C", "D"]

ax_top.plot([1.73, 2.21], [base_y, base_y], color=C_INK, lw=0.75, zorder=2)
ax_top.annotate(
    "",
    xy=(1.80, 0.240),
    xytext=(1.80, 0.352),
    arrowprops=dict(arrowstyle="-|>", mutation_scale=5.5, color=C_WAVE, lw=0.85),
)
ax_top.annotate(
    "",
    xy=(1.95, 0.312),
    xytext=(1.97, 0.356),
    arrowprops=dict(arrowstyle="-|>", mutation_scale=5.5, color=C_TEAL_DARK, lw=0.85),
)

for bx, bh, bc, bl in zip(xs_m, hs_m, cols_m, labs_m):
    ax_top.add_patch(
        FancyBboxPatch(
            (bx - bar_w / 2, base_y),
            bar_w,
            bh,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor=bc,
            edgecolor=C_INK,
            lw=0.75,
            alpha=0.88,
            zorder=4,
        )
    )
    ax_top.text(
        bx, base_y - 0.018, bl, fontsize=6.2, fontweight="bold", color=bc, ha="center", va="top"
    )

ax_top.text(
    1.965,
    0.065,
    r"Mean $C$ share $\uparrow$",
    fontsize=6.3,
    color=C_TEAL_DARK,
    fontweight="bold",
    ha="center",
    va="center",
)

# BOTTOM HALF: Real Data Panels c and d (Clean open Nature axes, direct labels)

ax_c = fig.add_axes([0.105, 0.092, 0.39, 0.292], facecolor="white")
ax_c.axhline(0, color="#B8C2CC", lw=0.7, zorder=1)
ax_c.plot(fig1c[:, 0], fig1c[:, 1], color=C_MUTED, lw=1.15, ls=":", zorder=2)
ax_c.plot(fig1c[:, 0], fig1c[:, 2], color=C_BLUE, lw=1.45, ls="--", zorder=3)
ax_c.plot(fig1c[:, 0], fig1c[:, 3], color=C_RED, lw=1.6, ls="-", zorder=4)

# Direct inline curve labels in pure whitespace
ax_c.text(
    0.86, 0.036, r"$m=5$", fontsize=6.8, fontweight="bold", color=C_RED, ha="left", va="center"
)
ax_c.text(
    0.86, 0.0175, r"$m=3$", fontsize=6.8, fontweight="bold", color=C_BLUE, ha="left", va="center"
)
ax_c.text(0.86, -0.0045, r"$m=2$", fontsize=6.6, color=C_MUTED, ha="left", va="center")

ax_c.set_xlim(0, 1)
ax_c.set_ylim(-0.028, 0.044)
ax_c.set_xticks([0, 0.5, 1.0])
ax_c.set_xticklabels(["0", "0.5", "1"], fontsize=6.8, color=C_INK)
ax_c.set_yticks([-0.02, 0.0, 0.02, 0.04])
ax_c.set_yticklabels(["−0.02", "0", "0.02", "0.04"], fontsize=6.8, color=C_INK)
ax_c.set_xlabel(r"Cooperator frequency, $x$", fontsize=7.5, color=C_INK, labelpad=3)
ax_c.set_ylabel(r"$P_m^{\mathrm{M}} - P_m^{\mathrm{SS}}$", fontsize=7.8, color=C_INK, labelpad=2)
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)
ax_c.spines["left"].set_color(C_INK)
ax_c.spines["bottom"].set_color(C_INK)

ax_d = fig.add_axes([0.605, 0.092, 0.365, 0.292], facecolor="white")
ax_d.plot(fig1d[:, 0], fig1d[:, 1], color=C_BLUE, lw=1.6, ls="-", zorder=3)
ax_d.plot(fig1d[:, 0], fig1d[:, 2], color=C_RED, lw=1.45, ls="--", zorder=3)
ax_d.plot([2], [0], marker="o", ms=3.8, mfc=C_SAND, mec=C_INK, mew=0.85, zorder=5)
ax_d.annotate(
    r"$m=2$: zero",
    xy=(2.2, 0.02),
    xytext=(6.5, 0.14),
    fontsize=6.4,
    color=C_SAND_DARK,
    fontweight="bold",
    ha="left",
    va="center",
    arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, color=C_SAND_DARK, lw=0.8),
)

ax_d.text(
    17.5,
    0.945,
    r"$\alpha_m = (m-2)/m$",
    fontsize=6.8,
    fontweight="bold",
    color=C_BLUE,
    ha="center",
    va="bottom",
)
ax_d.text(
    20.5,
    0.72,
    r"$a_m \alpha_m$",
    fontsize=6.8,
    fontweight="bold",
    color=C_RED,
    ha="center",
    va="top",
)

ax_d.set_xlim(1.2, 30.5)
ax_d.set_ylim(-0.04, 1.06)
ax_d.set_xticks([2, 10, 20, 30])
ax_d.set_xticklabels(["2", "10", "20", "30"], fontsize=6.8, color=C_INK)
ax_d.set_yticks([0.0, 0.5, 1.0])
ax_d.set_yticklabels(["0", "0.5", "1.0"], fontsize=6.8, color=C_INK)
ax_d.set_xlabel(r"Candidate pool size, $m$", fontsize=7.5, color=C_INK, labelpad=3)
ax_d.set_ylabel("Pool-size factor", fontsize=7.5, color=C_INK, labelpad=3)
ax_d.spines["top"].set_visible(False)
ax_d.spines["right"].set_visible(False)
ax_d.spines["left"].set_color(C_INK)
ax_d.spines["bottom"].set_color(C_INK)

fig.text(0.025, 0.405, "c", fontsize=9.5, fontweight="bold", color=C_INK, va="top", ha="left")
fig.text(0.535, 0.405, "d", fontsize=9.5, fontweight="bold", color=C_INK, va="top", ha="left")

save_figure(fig, 1)
