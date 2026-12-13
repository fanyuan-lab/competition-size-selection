"""Draw Figure 5 from the published source tables."""

from artwork import new_figure, open_data, save_figure
import numpy as np
from matplotlib.patches import Polygon


def parse_fig5(filepath):
    trajs, eig = [], []
    cur = []
    mode = "traj"
    with open_data(filepath) as f:
        for line in f:
            s = line.strip()
            if s.startswith("# Panel c:"):
                if cur:
                    trajs.append(np.array(cur))
                    cur = []
                mode = "eig"
                continue
            if s == "tau,x_R,x_P,x_S,relative_entropy":
                if cur:
                    trajs.append(np.array(cur))
                    cur = []
                continue
            if not s or s.startswith("#"):
                continue
            parts = s.split(",")
            try:
                row = [float(p) for p in parts]
                if mode == "traj" and len(row) == 5:
                    cur.append(row)
                elif mode == "eig" and len(row) == 4:
                    eig.append(row)
            except ValueError:
                pass
    return trajs[0], trajs[1], np.array(eig)


traj_unstable, traj_stable, eig = parse_fig5("Figure_5.txt")

# Unified Nature Physics palette
C_BLUE = "#2B7BB9"
C_RED = "#A63A2B"
C_SAND = "#DFC48F"
C_TEAL = "#7BC8C4"
C_INK = "#1D242B"
C_MUTED = "#64707D"


def bary_to_xy(xR, xP, xS):
    h = np.sqrt(3) / 2.0
    return xP + 0.5 * xS, h * xS


def draw_simplex_panel(ax, traj, color, title_str, stable=True):
    h = np.sqrt(3) / 2.0
    tri = Polygon(
        [[0, 0], [1, 0], [0.5, h]],
        closed=True,
        facecolor="white",
        edgecolor="#94A3B8",
        lw=0.95,
        zorder=1,
    )
    ax.add_patch(tri)

    # Subsample slightly for super smooth light vector PDF
    step = 2
    shown = np.r_[np.arange(0, len(traj) - 1, step), len(traj) - 1]
    shown_traj = traj[shown]
    tx, ty = bary_to_xy(shown_traj[:, 1], shown_traj[:, 2], shown_traj[:, 3])
    ax.plot(tx, ty, color=color, lw=1.05, zorder=3)

    # Add a sleek directional arrowhead along the first swing
    idx = 65
    ax.annotate(
        "",
        xy=(tx[idx + 5], ty[idx + 5]),
        xytext=(tx[idx], ty[idx]),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=7.5, color=color, lw=0.9),
        zorder=5,
    )

    # Starting point
    ax.plot(tx[0], ty[0], marker="o", ms=3.5, mfc=C_INK, mec="none", zorder=6)

    # Center fixed point
    cx, cy = bary_to_xy(1 / 3, 1 / 3, 1 / 3)
    if stable:
        ax.plot(cx, cy, marker="o", ms=4.2, mfc=color, mec="white", mew=0.65, zorder=6)
    else:
        ax.plot(cx, cy, marker="o", ms=4.2, mfc="white", mec=color, mew=1.0, zorder=6)

    # Vertices
    ax.text(-0.04, -0.04, "R", fontsize=7.2, fontweight="bold", color=C_INK, ha="right", va="top")
    ax.text(1.04, -0.04, "P", fontsize=7.2, fontweight="bold", color=C_INK, ha="left", va="top")
    ax.text(
        0.50, h + 0.045, "S", fontsize=7.2, fontweight="bold", color=C_INK, ha="center", va="bottom"
    )

    ax.text(
        0.50, -0.13, title_str, fontsize=7.0, fontweight="bold", color=color, ha="center", va="top"
    )

    ax.set_xlim(-0.16, 1.16)
    ax.set_ylim(-0.22, h + 0.16)
    ax.set_aspect("equal")
    ax.axis("off")


# Single-column canvas at publication size
fig = new_figure(88, 93)

# Panel a (Left): Unstable zeta = 0
ax_a = fig.add_axes([0.036, 0.55, 0.45, 0.40], facecolor="none")
draw_simplex_panel(ax_a, traj_unstable, C_RED, r"$\zeta = 0$ (unstable)", stable=False)

# Panel b (Center): Stable zeta = 0.09
ax_b = fig.add_axes([0.515, 0.55, 0.45, 0.40], facecolor="none")
draw_simplex_panel(ax_b, traj_stable, C_BLUE, r"$\zeta = 0.09$ (stable)", stable=True)

# Panel c (bottom): Eigenvalue stability bifurcation (Real Figure_5.txt Panel c)
ax_c = fig.add_axes([0.18, 0.119, 0.77, 0.384], facecolor="white")
ax_c.axhspan(0, 7, facecolor=C_RED, alpha=0.055, zorder=0)
ax_c.axhspan(-17, 0, facecolor=C_TEAL, alpha=0.11, zorder=0)
ax_c.axhline(0, color="#B8C2CC", lw=0.75, zorder=1)

z = eig[:, 0]
r2 = eig[:, 1] * 1000.0
r3 = eig[:, 2] * 1000.0
r6 = eig[:, 3] * 1000.0


# Split color at zero crossing (red above 0, blue below 0)
def plot_signed(ax, x, y, ls, lw=1.45):
    ax.plot(x[y >= 0], y[y >= 0], color=C_RED, ls=ls, lw=lw, zorder=3)
    ax.plot(x[y <= 0], y[y <= 0], color=C_BLUE, ls=ls, lw=lw, zorder=3)
    # Connect across crossing smoothly
    for i in range(len(y) - 1):
        if (y[i] > 0 and y[i + 1] < 0) or (y[i] < 0 and y[i + 1] > 0):
            x0 = x[i] + (0 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
            ax.plot([x[i], x0], [y[i], 0], color=C_RED, ls=ls, lw=lw, zorder=3)
            ax.plot([x0, x[i + 1]], [0, y[i + 1]], color=C_BLUE, ls=ls, lw=lw, zorder=3)


plot_signed(ax_c, z, r2, ":", lw=1.25)
plot_signed(ax_c, z, r3, "-", lw=1.55)
plot_signed(ax_c, z, r6, "--", lw=1.45)

# Highlight m=3 stability crossing at zeta = 0.045
ax_c.plot([0.045], [0.0], marker="o", ms=4.5, mfc=C_SAND, mec=C_INK, mew=0.85, zorder=5)
ax_c.text(
    0.045,
    0.9,
    r"$\zeta^*=0.045$",
    fontsize=6.0,
    fontweight="bold",
    color=C_INK,
    ha="left",
    va="bottom",
)

# Direct inline curve labels (zero legend box!)
ax_c.text(0.088, 5.55, r"$m=2$", fontsize=6.4, color=C_RED, ha="right", va="bottom")
ax_c.text(
    0.088, -3.5, r"$m=3$", fontsize=6.5, fontweight="bold", color=C_BLUE, ha="right", va="bottom"
)
ax_c.text(
    0.088, -11.5, r"$m=6$", fontsize=6.5, fontweight="bold", color=C_BLUE, ha="right", va="bottom"
)

ax_c.text(0.003, -14.8, "Stable coexistence", fontsize=6.0, color=C_BLUE, ha="left", va="bottom")

ax_c.set_xlim(0, 0.092)
ax_c.set_ylim(-16.2, 6.8)
ax_c.set_xticks([0, 0.03, 0.06, 0.09])
ax_c.set_xticklabels(["0", "0.03", "0.06", "0.09"], fontsize=6.5, color=C_INK)
ax_c.set_yticks([-15, -10, -5, 0, 5])
ax_c.set_yticklabels(["−15", "−10", "−5", "0", "5"], fontsize=6.5, color=C_INK)
ax_c.set_xlabel(
    r"Same-strategy covariance excess, $\zeta$", fontsize=7.2, color=C_INK, labelpad=2.5
)
ax_c.set_ylabel(r"$10^3\,\mathrm{Re}\,\nu$", fontsize=7.5, color=C_INK, labelpad=2)
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)
ax_c.spines["left"].set_color(C_INK)
ax_c.spines["bottom"].set_color(C_INK)

# Panel labels
for ch, lx, ly in [("a", 0.024, 0.969), ("b", 0.514, 0.969), ("c", 0.024, 0.541)]:
    fig.text(lx, ly, ch, fontsize=9.4, fontweight="bold", color=C_INK, va="top", ha="left")

save_figure(fig, 5)
