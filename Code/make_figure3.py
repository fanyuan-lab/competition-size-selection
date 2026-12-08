from artwork import new_figure, open_data, save_figure
import numpy as np
from simulate_figure3a import DATA_FILE, LOG_RATIO_LIMIT


def parse_fig3_all(filepath):
    sections = {}
    current_key = None
    buf = []
    with open_data(filepath) as f:
        for line in f:
            s = line.strip()
            if s.startswith("# Panel "):
                if current_key and buf:
                    sections[current_key] = np.array(buf)
                buf = []
                if "Panel b:" in s:
                    current_key = "b"
                elif "Panel c:" in s:
                    current_key = "c"
                elif "Panel d:" in s:
                    current_key = "d"
                elif "Panel e:" in s:
                    current_key = "e"
                else:
                    current_key = None
                continue
            if not s or s.startswith("#"):
                continue
            parts = s.split(",")
            try:
                buf.append([float(p) for p in parts])
            except ValueError:
                continue
    if current_key and buf:
        sections[current_key] = np.array(buf)
    return sections


data = parse_fig3_all("Figure_3.txt")

# Working palette
C_BLUE = "#2B7BB9"        # Positive / Finite-pool / Increasing
C_RED = "#A63A2B"         # Negative / Large-pool limit / Decreasing
C_SAND = "#DFC48F"        # Neutral crossing marker
C_TEAL = "#7BC8C4"        # Positive tint
C_INK = "#1D242B"         # Crisp charcoal
C_MUTED = "#64707D"       # Muted slate

fig = new_figure(178, 146)

# Panel a: conditional Monte Carlo draws from mixed-composition pools.
with open_data(DATA_FILE) as table:
    samples = np.loadtxt(table, delimiter=",", skiprows=1)
pool_sizes = np.unique(samples[:, 0])
medians = [np.median(samples[samples[:, 0] == m, 2]) for m in pool_sizes]

ax_a = fig.add_axes([0.105, 0.702, 0.375, 0.248], facecolor="white")
ax_a.axhline(0, color="#AAB5C0", lw=0.68, zorder=1)
ax_a.axhline(LOG_RATIO_LIMIT, color="#226880", lw=0.9, ls=(0, (4, 2)), zorder=2)

nonnegative = samples[:, 2] >= 0
for selected, color, opacity in [(~nonnegative, C_RED, 0.29), (nonnegative, C_BLUE, 0.30)]:
    ax_a.scatter(samples[selected, 3], samples[selected, 2], s=4.2,
                 color=color, alpha=opacity, edgecolors="none", zorder=3)
ax_a.plot(pool_sizes, medians, color=C_INK, lw=1.05, zorder=4)
ax_a.text(1.13e6, LOG_RATIO_LIMIT + 0.45, r"$\log(\mu_C/\mu_D)$",
          color="#226880", fontsize=7.0, ha="right", va="bottom")

ax_a.set_xscale("log")
ax_a.set_xlim(1.5, 1.5e6)
ax_a.set_ylim(-4.8, 3.8)
ax_a.set_xticks([1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
ax_a.set_xticklabels([r"$10^1$", r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$", r"$10^6$"],
                     fontsize=6.3, color=C_INK)
ax_a.set_yticks([-4, -2, 0, 2])
ax_a.set_yticklabels(["−4", "−2", "0", "2"], fontsize=6.3, color=C_INK)
ax_a.set_ylabel(r"$\log(\bar F_C/\bar F_D)$", fontsize=7.3, color=C_INK, labelpad=2)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)
ax_a.spines["left"].set_color(C_INK)
ax_a.spines["bottom"].set_color(C_INK)


# ==============================================================================
# Panel b: finite-pool scan
# ==============================================================================
ax_b = fig.add_axes([0.105, 0.414, 0.375, 0.234], facecolor="white")
ax_b.axhspan(0, 0.028, facecolor=C_TEAL, alpha=0.11, zorder=0)
ax_b.axhspan(-0.036, 0, facecolor=C_RED, alpha=0.055, zorder=0)
ax_b.axhline(0, color="#B8C2CC", lw=0.7, zorder=1)
ax_b.axhline(0.021611432761531567, color=C_RED, lw=1.2, ls="--", zorder=2)

fig3b = data["b"]
sel_m = [2, 3, 4, 6, 8, 12, 19, 32, 64, 128, 256, 331, 332, 512]
mask_b = np.isin(fig3b[:, 0], sel_m) | (fig3b[:, 0] > 512)
ax_b.plot(fig3b[mask_b, 0], fig3b[mask_b, 1], color=C_BLUE, lw=1.45, marker="o", ms=2.4, mfc=C_BLUE, mec="none", zorder=4)

bracketing_values = fig3b[np.isin(fig3b[:, 0], [331, 332])]
ax_b.plot(bracketing_values[:, 0], bracketing_values[:, 1], ls="none", marker="o",
          ms=3.7, mfc=C_SAND, mec=C_INK, mew=0.75, zorder=5)
ax_b.annotate(
    "Sign reversal\n(m = 331–332)",
    xy=(332, bracketing_values[-1, 1]), xytext=(2200, -0.0175),
    fontsize=6.1, fontweight="bold", color=C_INK, ha="left", va="center",
    arrowprops=dict(arrowstyle="-|>", mutation_scale=7.0, color=C_INK, lw=0.8)
)
ax_b.text(2.4, 0.0165, r"$m \to \infty$ limit", fontsize=6.3, fontweight="bold", color=C_RED, ha="left", va="center")
ax_b.text(19, -0.0338, r"Min ($m=19$)", fontsize=6.2, color=C_BLUE, ha="center", va="bottom")

ax_b.set_xscale("log")
ax_b.set_xlim(1.5, 1.5e6)
ax_b.set_ylim(-0.0355, 0.026)
ax_b.set_xticks([1e1, 1e2, 1e3, 1e4, 1e5, 1e6])
ax_b.set_xticklabels([r"$10^1$", r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$", r"$10^6$"], fontsize=6.3, color=C_INK)
ax_b.set_yticks([-0.02, -0.01, 0.0, 0.01, 0.02])
ax_b.set_yticklabels(["−0.02", "−0.01", "0", "0.01", "0.02"], fontsize=6.3, color=C_INK)
ax_b.set_xlabel(r"Candidate pool size, $m$", fontsize=7.2, color=C_INK, labelpad=2.5)
ax_b.set_ylabel(r"$P_m - x$", fontsize=7.5, color=C_INK, labelpad=2)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)
ax_b.spines["left"].set_color(C_INK)
ax_b.spines["bottom"].set_color(C_INK)

# ==============================================================================
# PANEL D (Bottom-Left): Finite-size asymptotic residual (Figure_3.txt Panel d)
# ==============================================================================
ax_d = fig.add_axes([0.105, 0.078, 0.375, 0.238], facecolor="white")
fig3d = data["d"]
inv_m = 1.0 / fig3d[:, 0]
A_val = fig3d[0, 2]
x_fit = np.linspace(0, np.max(inv_m), 50)
slope_C = (fig3d[0, 3] - A_val) / inv_m[0]

ax_d.axhline(A_val, color=C_MUTED, lw=1.05, ls=":", label=r"$\mathcal{A}$", zorder=2)
ax_d.plot(x_fit, A_val + slope_C * x_fit, color=C_RED, lw=1.35, ls="--", label=r"$\mathcal{A} + \mathcal{C}/m$", zorder=3)
ax_d.plot(inv_m, fig3d[:, 1], marker="o", ms=3.4, ls="none", color=C_BLUE, label="Full kernel", zorder=4)

ax_d.set_xlim(-0.002, 0.066)
ax_d.set_ylim(-0.0392, -0.0318)
ax_d.set_xticks([0.0, 0.02, 0.04, 0.06])
ax_d.set_xticklabels(["0", "0.02", "0.04", "0.06"], fontsize=6.3, color=C_INK)
ax_d.set_yticks([-0.039, -0.037, -0.035, -0.033])
ax_d.set_yticklabels(["−0.039", "−0.037", "−0.035", "−0.033"], fontsize=6.2, color=C_INK)
ax_d.set_xlabel(r"Inverse pool size, $1/m$", fontsize=7.2, color=C_INK, labelpad=2.5)
ax_d.set_ylabel(r"$m(P_m - P_\infty)$", fontsize=7.3, color=C_INK, labelpad=2)
ax_d.legend(frameon=False, fontsize=6.1, loc="lower right", bbox_to_anchor=(1.0, 0.08), handlelength=1.6, labelspacing=0.25)
ax_d.spines["top"].set_visible(False)
ax_d.spines["right"].set_visible(False)
ax_d.spines["left"].set_color(C_INK)
ax_d.spines["bottom"].set_color(C_INK)

# ==============================================================================
# RIGHT COLUMN: Panel c (Noise sweep) above Panel e (Phase diagram)
# ==============================================================================
ax_c = fig.add_axes([0.595, 0.570, 0.375, 0.380], facecolor="white")
ax_c.axhline(0, color="#B8C2CC", lw=0.7, zorder=1)
fig3c = data["c"]
ax_c.plot(fig3c[:, 0], fig3c[:, 1], color=C_MUTED, lw=1.15, ls=":", zorder=2)
ax_c.plot(fig3c[:, 0], fig3c[:, 2], color=C_BLUE, lw=1.45, ls="-", zorder=3)
ax_c.plot(fig3c[:, 0], fig3c[:, 3], color=C_RED, lw=1.55, ls="--", zorder=4)

ax_c.text(4.5, 0.072, r"$m \to \infty$", fontsize=6.6, fontweight="bold", color=C_RED, ha="left", va="center")
ax_c.text(6.6, 0.0055, r"$m = 2$", fontsize=6.3, color=C_MUTED, ha="left", va="center")
ax_c.text(6.6, -0.0115, r"$m = 3$", fontsize=6.4, fontweight="bold", color=C_BLUE, ha="left", va="center")

ax_c.set_xlim(0, 8.2)
ax_c.set_ylim(-0.028, 0.095)
ax_c.set_xticks([0, 2, 4, 6, 8])
ax_c.set_xticklabels(["0", "2", "4", "6", "8"], fontsize=6.3, color=C_INK)
ax_c.set_yticks([-0.02, 0.0, 0.02, 0.04, 0.06, 0.08])
ax_c.set_yticklabels(["−0.02", "0", "0.02", "0.04", "0.06", "0.08"], fontsize=6.3, color=C_INK)
ax_c.set_xlabel(r"Noise amplitude, $\sigma$", fontsize=7.2, color=C_INK, labelpad=2.5)
ax_c.set_ylabel(r"$P_m - x$", fontsize=7.5, color=C_INK, labelpad=2)
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)
ax_c.spines["left"].set_color(C_INK)
ax_c.spines["bottom"].set_color(C_INK)

ax_e = fig.add_axes([0.595, 0.078, 0.375, 0.373], facecolor="white")
fig3e = data["e"]
xs_u = np.unique(fig3e[:, 0])
sigs_u = np.unique(fig3e[:, 1])
A_grid = fig3e[:, 2].reshape(len(sigs_u), len(xs_u))

ax_e.contourf(xs_u, sigs_u, A_grid, levels=[-1e9, 0.0, 1e9], colors=["#D8EEF2", "#F7DFDC"], zorder=1)
ax_e.contour(xs_u, sigs_u, A_grid, levels=[0.0], colors=[C_INK], linewidths=1.15, zorder=2)

ax_e.text(0.38, 2.35, "Increasing", fontsize=7.3, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=3)
ax_e.text(0.38, 1.92, r"($\mathcal{A} < 0$)", fontsize=6.2, color=C_BLUE, ha="center", va="center", zorder=3)
ax_e.text(0.84, 0.52, "Decreasing", fontsize=6.9, fontweight="bold", color=C_RED, ha="center", va="center", zorder=3)
ax_e.text(0.84, 0.17, r"($\mathcal{A} > 0$)", fontsize=6.2, color=C_RED, ha="center", va="center", zorder=3)

ax_e.set_xlim(0.02, 0.98)
ax_e.set_ylim(0.0, 4.0)
ax_e.set_xticks([0.02, 0.50, 0.98])
ax_e.set_xticklabels(["0.02", "0.50", "0.98"], fontsize=6.3, color=C_INK)
ax_e.set_yticks([0, 1, 2, 3, 4])
ax_e.set_yticklabels(["0", "1", "2", "3", "4"], fontsize=6.3, color=C_INK)
ax_e.set_xlabel(r"Cooperator frequency, $x$", fontsize=7.2, color=C_INK, labelpad=2.5)
ax_e.set_ylabel(r"Noise amplitude, $\sigma$", fontsize=7.2, color=C_INK, labelpad=2.5)
ax_e.spines["top"].set_visible(False)
ax_e.spines["right"].set_visible(False)
ax_e.spines["left"].set_color(C_INK)
ax_e.spines["bottom"].set_color(C_INK)

# Clean bold lowercase panel labels floating in pure whitespace
for (ch, lx, ly) in [
    ("a", 0.022, 0.965),
    ("b", 0.022, 0.665),
    ("c", 0.525, 0.965),
    ("d", 0.022, 0.333),
    ("e", 0.525, 0.470),
]:
    fig.text(lx, ly, ch, fontsize=9.4, fontweight="bold", color=C_INK, va="top", ha="left")


save_figure(fig, 3)
