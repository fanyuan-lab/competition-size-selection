from artwork import new_figure, open_data, save_figure
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch
from matplotlib.path import Path
from matplotlib.lines import Line2D


def parse_fig2(filepath):
    region, points, curves = [], [], []
    mode = None
    with open_data(filepath) as f:
        for line in f:
            s = line.strip()
            if s.startswith("# Panel b: limits"):
                mode = "region"; continue
            elif s.startswith("# Panel b: points"):
                mode = "points"; continue
            elif s.startswith("# Panel c:"):
                mode = "curves"; continue
            if not s or s.startswith("#"):
                continue
            parts = s.split(",")
            if mode == "region":
                try: region.append([float(p) for p in parts])
                except ValueError: pass
            elif mode == "points":
                if parts[0] != "name":
                    points.append((parts[0], float(parts[1]), float(parts[2])))
            elif mode == "curves":
                try: curves.append([float(p) for p in parts])
                except ValueError: pass
    return np.array(region), points, np.array(curves)


region, pts, curves = parse_fig2("Figure_2.txt")

# Unified Nature Physics palette
C_BLUE = "#2B7BB9"
C_RED = "#A63A2B"
C_SAND = "#DFC48F"
C_SAND_DARK = "#886427"
C_TEAL = "#7BC8C4"
C_TEAL_DARK = "#267774"
C_INK = "#1D242B"
C_MUTED = "#64707D"


def draw_tri_blob(ax, pts_list, r, color, alpha=0.38, pinch=0.72, zorder=1):
    pts_list = [np.asarray(p, float) for p in pts_list]
    center = np.mean(pts_list, axis=0)
    angles = [np.arctan2(p[1] - center[1], p[0] - center[0]) for p in pts_list]
    pts_list = [pts_list[i] for i in np.argsort(angles)]
    verts, codes, arc_starts, arc_ends = [], [], [], []
    n = len(pts_list)
    for i in range(n):
        p_prev, p_curr, p_next = pts_list[(i - 1) % n], pts_list[i], pts_list[(i + 1) % n]
        a_in = np.arctan2(p_curr[1] - p_prev[1], p_curr[0] - p_prev[0]) - np.pi / 2
        a_out = np.arctan2(p_next[1] - p_curr[1], p_next[0] - p_curr[0]) - np.pi / 2
        while a_out < a_in:
            a_out += 2 * np.pi
        ts = np.linspace(a_in, a_out, 24)
        arc = p_curr + r * np.column_stack([np.cos(ts), np.sin(ts)])
        arc_starts.append(arc[0]); arc_ends.append(arc[-1])
        if i == 0:
            verts.append(arc[0]); codes.append(Path.MOVETO)
        else:
            mid = 0.5 * (arc_ends[i - 1] + arc[0])
            ctrl = mid + (1.0 - pinch) * (center - mid)
            verts.extend([ctrl, arc[0]]); codes.extend([Path.CURVE3, Path.CURVE3])
        for pt in arc[1:]:
            verts.append(pt); codes.append(Path.LINETO)
    mid = 0.5 * (arc_ends[-1] + arc_starts[0])
    ctrl = mid + (1.0 - pinch) * (center - mid)
    verts.extend([ctrl, arc_starts[0]]); codes.extend([Path.CURVE3, Path.CURVE3])
    verts.append(arc_starts[0]); codes.append(Path.CLOSEPOLY)
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))


def draw_node(ax, x, y, r, color, label, zorder=5):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=C_INK, lw=0.95, zorder=zorder))
    ax.text(x, y - 0.004, label, fontsize=6.2, fontweight="bold", color="white", ha="center", va="center", zorder=zorder + 1)


fig = new_figure(178, 62)

# ==============================================================================
# Panel a: Covariance ordering
# ==============================================================================
ax_a = fig.add_axes([0.040, 0.165, 0.245, 0.622], frameon=False)
ax_a.set_xlim(0.050, 1.56)
ax_a.set_ylim(-0.135, 1.054)
ax_a.set_aspect("equal", anchor="W")
ax_a.axis("off")

node_colors = {"C": C_BLUE, "D": C_RED}
link_colors = {"C": "#175989", "D": "#852C23"}
rows = [
    ("C", 0.885, C_TEAL, 0.40,
     r"$\Gamma_{CC}\!\downarrow$", "Weaker C sharing"),
    ("D", 0.195, C_SAND, 0.48,
     r"$\Gamma_{DD}\!\uparrow$", "Stronger D sharing"),
]
for pair, pair_y, background, opacity, covariance, caption in rows:
    opponent = "D" if pair == "C" else "C"
    same_pair = [(0.20, pair_y), (0.48, pair_y)]
    other = (0.34, pair_y - 0.20)
    draw_tri_blob(ax_a, [*same_pair, other], r=0.105, color=background,
                  alpha=opacity, pinch=0.72, zorder=1)
    for x, y in same_pair:
        draw_node(ax_a, x, y, 0.062, node_colors[pair], pair)
    draw_node(ax_a, *other, 0.062, node_colors[opponent], opponent)

    link_y = pair_y + 0.014
    ax_a.add_patch(FancyArrowPatch(
        (0.282, link_y), (0.398, link_y),
        connectionstyle="arc3,rad=-0.12",
        arrowstyle="<|-|>,head_length=0.31,head_width=0.23",
        mutation_scale=6.8, shrinkA=0, shrinkB=0,
        color=link_colors[pair], linewidth=1.00, linestyle="-", zorder=6,
    ))

    label_y = pair_y - 0.054
    ax_a.text(0.84, label_y, covariance, fontsize=8.2, fontweight="bold",
              color=node_colors[pair], ha="center", va="center")
    ax_a.add_patch(FancyArrowPatch(
        (1.018, label_y), (1.248, label_y),
        arrowstyle="-|>,head_length=0.37,head_width=0.25",
        mutation_scale=10, shrinkA=0, shrinkB=0,
        color=C_INK, linewidth=1.30, zorder=4,
    ))
    ax_a.text(1.40, label_y, r"$P_m\!\uparrow$", fontsize=8.5, fontweight="bold",
              color=C_INK, ha="center", va="center")
    ax_a.text(0.84, pair_y - 0.17, caption, fontsize=5.8, color=C_MUTED,
              ha="center", va="center")


# ==============================================================================
# Panel b: Feasible set at h = 0.3
# ==============================================================================
ax_b = fig.add_axes([0.339, 0.165, 0.247, 0.622], facecolor="white")
u_vals, lw_vals, uw_vals = region[:, 0], region[:, 1], region[:, 2]
ax_b.fill_between(u_vals, lw_vals, uw_vals, facecolor="#D8EEF2", edgecolor="none", zorder=1)
ax_b.plot(u_vals, lw_vals, color=C_INK, lw=1.1, zorder=2)
ax_b.plot(u_vals, uw_vals, color=C_INK, lw=0.75, ls="--", alpha=0.55, zorder=2)

# Ordering path M1 -> M2 -> Optimum
pt_map = {name: (u, w) for name, u, w in pts}
u1, w1 = pt_map["M1"]
u2, w2 = pt_map["M2"]
uo, wo = pt_map["Optimum"]

ax_b.annotate("", xy=(u2 + 0.008, w2 - 0.03), xytext=(u1 - 0.005, w1 + 0.03),
              arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, color=C_MUTED, lw=0.85, ls=":"), zorder=3)
ax_b.annotate("", xy=(uo + 0.025, wo - 0.035), xytext=(u2 - 0.015, w2 + 0.025),
              arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, color=C_MUTED, lw=0.85, ls=":"), zorder=3)

ax_b.plot(u1, w1, marker="o", ms=4.5, mfc=C_MUTED, mec=C_INK, mew=0.75, zorder=5)
ax_b.plot(u2, w2, marker="o", ms=4.5, mfc=C_RED, mec=C_INK, mew=0.75, zorder=5)
ax_b.plot(uo, wo, marker="o", ms=5.0, mfc=C_BLUE, mec=C_INK, mew=0.8, clip_on=False, zorder=6)

ax_b.text(u1 + 0.035, w1, "M1", fontsize=6.4, fontweight="bold", color=C_MUTED, ha="left", va="center")
ax_b.text(u2 + 0.035, w2, "M2", fontsize=6.4, fontweight="bold", color=C_RED, ha="left", va="center")
ax_b.text(uo + 0.038, wo + 0.013, "Optimum", fontsize=6.5, fontweight="bold", color=C_BLUE, ha="left", va="bottom")
ax_b.text(0.97, 0.08, r"$h = 0.3$", fontsize=6.5, color=C_MUTED, ha="right", va="bottom")

ax_b.set_xlim(0, 1.02)
ax_b.set_ylim(0, 1.075)
ax_b.set_xticks([0.0, 0.5, 1.0])
ax_b.set_xticklabels(["0", "0.5", "1"], fontsize=6.4, color=C_INK)
ax_b.set_yticks([0.0, 0.5, 1.0])
ax_b.set_yticklabels(["0", "0.5", "1"], fontsize=6.4, color=C_INK)
ax_b.set_xlabel(r"$u = \eta\kappa^2$", fontsize=7.2, color=C_INK, labelpad=2)
ax_b.set_ylabel(r"$w = \eta$", fontsize=7.2, color=C_INK, labelpad=2)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)
ax_b.spines["left"].set_color(C_INK)
ax_b.spines["bottom"].set_color(C_INK)

# ==============================================================================
# Panel c: Recruitment bias across frequency
# ==============================================================================
ax_c = fig.add_axes([0.658, 0.165, 0.322, 0.622], facecolor="white")
ax_c.axhspan(0, 0.013, facecolor=C_TEAL, alpha=0.09, zorder=0)
ax_c.axhline(0, color="#B8C2CC", lw=0.7, zorder=1)

x_c = curves[:, 0]
# sigma = 1 (solid)
ax_c.plot(x_c, curves[:, 1], color=C_MUTED, lw=1.3, ls="-", zorder=2)
ax_c.plot(x_c, curves[:, 2], color=C_RED, lw=1.35, ls="-", zorder=3)
ax_c.plot(x_c, curves[:, 3], color=C_BLUE, lw=1.5, ls="-", zorder=4)
# sigma = 2 (dashed)
ax_c.plot(x_c, curves[:, 4], color=C_MUTED, lw=1.15, ls="--", zorder=2)
ax_c.plot(x_c, curves[:, 5], color=C_RED, lw=1.25, ls="--", zorder=3)
ax_c.plot(x_c, curves[:, 6], color=C_BLUE, lw=1.4, ls="--", zorder=4)

curve_key = [
    Line2D([0], [0], color=C_MUTED, lw=1.4, label="M1"),
    Line2D([0], [0], color=C_RED, lw=1.4, label="M2"),
    Line2D([0], [0], color=C_BLUE, lw=1.4, label="Optimum"),
    Line2D([0], [0], color=C_INK, lw=1.2, label=r"$\sigma=1$"),
    Line2D([0], [0], color=C_INK, lw=1.2, ls="--", label=r"$\sigma=2$"),
]
ax_c.legend(handles=curve_key, loc="lower center", bbox_to_anchor=(0.5, 1.045),
            ncol=5, frameon=False, fontsize=6.4, handlelength=1.38,
            handletextpad=0.42, columnspacing=0.82, borderaxespad=0)

ax_c.set_xlim(0, 1)
ax_c.set_ylim(-0.0058, 0.0128)
ax_c.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax_c.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=6.4, color=C_INK)
ax_c.set_yticks([-0.005, 0.0, 0.005, 0.010])
ax_c.set_yticklabels(["−0.005", "0", "0.005", "0.010"], fontsize=6.4, color=C_INK)
ax_c.set_xlabel(r"Cooperator frequency, $x$", fontsize=7.2, color=C_INK, labelpad=2.5)
ax_c.set_ylabel(r"$P_3 - x$", fontsize=7.5, color=C_INK, labelpad=2)
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)
ax_c.spines["left"].set_color(C_INK)
ax_c.spines["bottom"].set_color(C_INK)

# Panel labels
for (ch, lx, ly) in [("a", 0.017, 0.965), ("b", 0.299, 0.965), ("c", 0.607, 0.965)]:
    fig.text(lx, ly, ch, fontsize=9.4, fontweight="bold", color=C_INK, va="top", ha="left")

save_figure(fig, 2)
