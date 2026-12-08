from artwork import new_figure, open_data, save_figure
import numpy as np


def parse_fig4(filepath):
    sections = {"a": [], "b": [], "c": [], "d": []}
    mode = None
    with open_data(filepath) as f:
        for line in f:
            s = line.strip()
            if s.startswith("# Panel a:"): mode = "a"; continue
            elif s.startswith("# Panel b:"): mode = "b"; continue
            elif s.startswith("# Panel c:"): mode = "c"; continue
            elif s.startswith("# Panel d:"): mode = "d"; continue
            if not s or s.startswith("#"): continue
            parts = s.split(",")
            try:
                sections[mode].append([float(p) for p in parts])
            except (ValueError, KeyError):
                pass
    return {k: np.array(v) for k, v in sections.items()}


data = parse_fig4("Figure_4.txt")

# Unified Nature Physics palette
C_BLUE = "#2B7BB9"
C_RED = "#A63A2B"
C_SAND = "#DFC48F"
C_SAND_DARK = "#886427"
C_TEAL = "#7BC8C4"
C_TEAL_DARK = "#267774"
C_INK = "#1D242B"
C_MUTED = "#64707D"

fig = new_figure(178, 116)

# ==============================================================================
# PANEL A (Top-Left): Critical Cost Curve with Entry vs Maintenance Flow Arrows
# ==============================================================================
ax_a = fig.add_axes([0.10, 0.575, 0.39, 0.365], facecolor="white")
fa = data["a"]
xa, exact_c, weak_c = fa[:, 0], fa[:, 1], fa[:, 2]

c_ref = 0.03
x_entry = 0.1753211
x_maint = 0.8408574

# Shade growth arch where exact c_3*(x) > 0.03
ax_a.fill_between(xa, c_ref, exact_c, where=(exact_c >= c_ref), facecolor=C_TEAL, alpha=0.22, zorder=1)
ax_a.axhline(c_ref, color=C_MUTED, lw=0.9, ls=":", zorder=2)
ax_a.plot(xa, exact_c, color=C_BLUE, lw=1.55, ls="-", zorder=3)
ax_a.plot(xa, weak_c, color=C_RED, lw=1.35, ls="--", zorder=3)

# Dynamical flow arrows directly along c = 0.03 (Ref Fig. 2b/2h bifurcation portrait!)
ax_a.annotate("", xy=(0.04, c_ref), xytext=(0.145, c_ref),
              arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, color=C_RED, lw=1.1), zorder=4)
ax_a.annotate("", xy=(0.64, c_ref), xytext=(0.36, c_ref),
              arrowprops=dict(arrowstyle="-|>", mutation_scale=7.0, color=C_TEAL_DARK, lw=1.25), zorder=4)
ax_a.annotate("", xy=(0.87, c_ref), xytext=(0.97, c_ref),
              arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, color=C_RED, lw=1.1), zorder=4)

# Open circle = repelling entry threshold; Filled dark circle = attracting maintenance equilibrium
ax_a.plot([x_entry], [c_ref], marker="o", ms=4.8, mfc="white", mec=C_INK, mew=1.0, zorder=6)
ax_a.plot([x_maint], [c_ref], marker="o", ms=4.8, mfc=C_INK, mec=C_INK, mew=0.9, zorder=6)

# Minimalist labels
ax_a.text(0.50, 0.077, "Weak selection", fontsize=6.1, fontweight="bold", color=C_RED, ha="center", va="bottom")
ax_a.text(0.50, 0.048, "Full kernel", fontsize=6.2, fontweight="bold", color=C_BLUE, ha="center", va="top")
ax_a.text(x_entry + 0.02, 0.017, "Entry", fontsize=5.9, color=C_MUTED, ha="left", va="center")
ax_a.text(x_maint - 0.02, 0.017, "Maintain", fontsize=5.9, fontweight="bold", color=C_INK, ha="right", va="center")

ax_a.set_xlim(0, 1)
ax_a.set_ylim(-0.004, 0.086)
ax_a.set_xticks([0, 0.5, 1.0])
ax_a.set_xticklabels(["0", "0.5", "1"], fontsize=6.4, color=C_INK)
ax_a.set_yticks([0.0, 0.03, 0.06])
ax_a.set_yticklabels(["0", "0.03", "0.06"], fontsize=6.4, color=C_INK)
ax_a.set_xlabel(r"Cooperator frequency, $x$", fontsize=7.2, color=C_INK, labelpad=2)
ax_a.set_ylabel(r"$c_3^*(x)$", fontsize=7.5, color=C_INK, labelpad=2)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)
ax_a.spines["left"].set_color(C_INK)
ax_a.spines["bottom"].set_color(C_INK)

# ==============================================================================
# PANEL B (Top-Right): High-Frequency Boundary Sign in (kappa, omega)
# ==============================================================================
ax_b = fig.add_axes([0.59, 0.575, 0.38, 0.365], facecolor="white")
fb = data["b"]
kap, om = fb[:, 0], fb[:, 1]
ax_b.fill_between(kap, om, 1.0, facecolor="#D8EEF2", edgecolor="none", zorder=1)
ax_b.fill_between(kap, 0.0, om, facecolor="#F7DFDC", edgecolor="none", zorder=1)
ax_b.plot(kap, om, color=C_INK, lw=1.2, zorder=2)

ax_b.text(0.30, 0.72, r"$c_m^*(1) > 0$", fontsize=7.3, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=3)
ax_b.text(0.68, 0.27, r"$c_m^*(1) < 0$", fontsize=7.3, fontweight="bold", color=C_RED, ha="center", va="center", zorder=3)

ax_b.set_xlim(0, 1)
ax_b.set_ylim(0, 1)
ax_b.set_xticks([0, 0.5, 1.0])
ax_b.set_xticklabels(["0", "0.5", "1"], fontsize=6.4, color=C_INK)
ax_b.set_yticks([0, 0.5, 1.0])
ax_b.set_yticklabels(["0", "0.5", "1"], fontsize=6.4, color=C_INK)
ax_b.set_xlabel(r"Cooperator loading, $\kappa$", fontsize=7.2, color=C_INK, labelpad=2)
ax_b.set_ylabel(r"Factor correlation, $\omega$", fontsize=7.2, color=C_INK, labelpad=2)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)
ax_b.spines["left"].set_color(C_INK)
ax_b.spines["bottom"].set_color(C_INK)

# ==============================================================================
# PANEL C (Bottom-Left): Full-Kernel Phase Scan in (c, eta)
# ==============================================================================
ax_c = fig.add_axes([0.10, 0.105, 0.39, 0.355], facecolor="white")
fc = data["c"]
etas_u = np.unique(fc[:, 0])
cs_u = np.unique(fc[:, 1])
reg_grid = fc[:, 2].reshape(len(etas_u), len(cs_u))

# The sorted cost grid steps from D+C through D+I to D in each row.
# Fill along cell edges to preserve every classification without tile seams.
if not np.all(np.diff(reg_grid, axis=1) <= 0):
    raise ValueError("Regimes are not ordered along the cost axis.")
cost_edges = np.r_[cs_u[0], (cs_u[:-1] + cs_u[1:]) / 2.0, cs_u[-1]]
exposure_edges = np.r_[etas_u[0], (etas_u[:-1] + etas_u[1:]) / 2.0, etas_u[-1]]
ax_c.set_facecolor("#EEF1F4")
for region_code, color in [(1, "#D8EEF2"), (2, "#F1E1BA")]:
    final_edges = cost_edges[np.count_nonzero(reg_grid >= region_code, axis=1)]
    ax_c.fill_betweenx(np.repeat(exposure_edges, 2)[1:-1], cost_edges[0],
                      np.repeat(final_edges, 2), color=color, linewidth=0, zorder=1)

ax_c.text(0.011, 0.78, "D + C", fontsize=7.2, fontweight="bold", color=C_SAND_DARK, ha="center", va="center", zorder=3)
ax_c.text(0.039, 0.84, "D + I", fontsize=7.2, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=3)
ax_c.text(0.061, 0.38, "D", fontsize=7.5, fontweight="bold", color=C_MUTED, ha="center", va="center", zorder=3)

ax_c.set_xlim(cs_u[0], cs_u[-1])
ax_c.set_ylim(0, 1.0)
ax_c.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
ax_c.set_xticklabels(["0", "0.02", "0.04", "0.06", "0.08"], fontsize=6.3, color=C_INK)
ax_c.set_yticks([0.0, 0.5, 1.0])
ax_c.set_yticklabels(["0", "0.5", "1"], fontsize=6.4, color=C_INK)
ax_c.set_xlabel(r"Donation cost, $c$", fontsize=7.2, color=C_INK, labelpad=2)
ax_c.set_ylabel(r"Exposure, $\eta$", fontsize=7.2, color=C_INK, labelpad=2)
ax_c.spines["top"].set_visible(False)
ax_c.spines["right"].set_visible(False)
ax_c.spines["left"].set_color(C_INK)
ax_c.spines["bottom"].set_color(C_INK)

# ==============================================================================
# PANEL D (Bottom-Right): Weak-Selection Cost Ceiling vs h (Direct inline labels)
# ==============================================================================
ax_d = fig.add_axes([0.59, 0.105, 0.38, 0.355], facecolor="white")
fd = data["d"]
hv = fd[:, 0]
ax_d.plot(hv, fd[:, 1], color=C_MUTED, lw=1.1, ls=":", zorder=2)
ax_d.plot(hv, fd[:, 2], color=C_BLUE, lw=1.45, ls="-", zorder=3)
ax_d.plot(hv, fd[:, 3], color=C_RED, lw=1.4, ls="--", zorder=3)
ax_d.plot(hv, fd[:, 4], color=C_INK, lw=1.3, ls="-.", zorder=4)

# Direct inline labels above each plateau (zero legend clutter!)
ax_d.text(-0.92, 0.207, r"$m=10$", fontsize=6.2, fontweight="bold", color=C_INK, ha="left", va="bottom")
ax_d.text(-0.92, 0.157, r"$m=5$", fontsize=6.2, fontweight="bold", color=C_RED, ha="left", va="bottom")
ax_d.text(-0.92, 0.090, r"$m=3$", fontsize=6.2, fontweight="bold", color=C_BLUE, ha="left", va="bottom")
ax_d.text(-0.92, 0.009, r"$m=2$", fontsize=6.1, color=C_MUTED, ha="left", va="bottom")

ax_d.set_xlim(-1.05, 1.05)
ax_d.set_ylim(-0.01, 0.235)
ax_d.set_xticks([-1.0, 0.0, 0.5, 1.0])
ax_d.set_xticklabels(["−1", "0", "0.5", "1"], fontsize=6.4, color=C_INK)
ax_d.set_yticks([0.0, 0.10, 0.20])
ax_d.set_yticklabels(["0", "0.10", "0.20"], fontsize=6.4, color=C_INK)
ax_d.set_xlabel(r"Matched covariance coefficient, $h$", fontsize=7.2, color=C_INK, labelpad=2)
ax_d.set_ylabel(r"Cost ceiling, $c_{\max}^*$", fontsize=7.2, color=C_INK, labelpad=2)
ax_d.spines["top"].set_visible(False)
ax_d.spines["right"].set_visible(False)
ax_d.spines["left"].set_color(C_INK)
ax_d.spines["bottom"].set_color(C_INK)

# Panel labels
for (ch, lx, ly) in [("a", 0.022, 0.968), ("b", 0.518, 0.968), ("c", 0.022, 0.488), ("d", 0.518, 0.488)]:
    fig.text(lx, ly, ch, fontsize=9.4, fontweight="bold", color=C_INK, va="top", ha="left")

save_figure(fig, 4)
