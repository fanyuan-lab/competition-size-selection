"""Draw Figure 6 from the published source tables."""

from artwork import new_figure, open_data, save_figure
import numpy as np


def parse_fig6_all(filepath):
    """Parse all sections of Figure_6.txt cleanly by their preceding comment marker."""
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
                # Identify section uniquely
                if "Panel a:" in s:
                    current_key = "a"
                elif "Panel b:" in s:
                    current_key = "b"
                elif "Panel c:" in s:
                    current_key = "c"
                elif "Panel d: limiting" in s:
                    current_key = "d_lim"
                elif "Panel d: finite fixation at lambda = 1, N = 1000" in s:
                    current_key = "d_1000"
                elif "Panel d: finite fixation at lambda = 1, N = 100" in s:
                    current_key = "d_100"
                elif "Panel e: limiting" in s:
                    current_key = "e_lim"
                elif "Panel e: finite fixation at lambda = 10, N = 1000" in s:
                    current_key = "e_1000"
                elif "Panel e: finite fixation at lambda = 10, N = 100" in s:
                    current_key = "e_100"
                elif "Panel f: limiting" in s:
                    current_key = "f_lim"
                elif "Panel f: finite fixation at lambda = 100, N = 1000" in s:
                    current_key = "f_1000"
                elif "Panel f: finite fixation at lambda = 100, N = 100" in s:
                    current_key = "f_100"
                elif "Panel g: limit" in s:
                    current_key = "g_lim"
                elif "Panel g: scaled" in s:
                    current_key = "g_fin"
                elif "Panel h:" in s:
                    current_key = "h"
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


data = parse_fig6_all("Figure_6.txt")

# Working palette
C_BLUE = "#2B7BB9"  # Local / N=1000
C_RED = "#A63A2B"  # Fixation / N=100
C_SAND = "#DFC48F"  # Divergence window shading
C_SAND_DARK = "#886427"  # Divergence window accent
C_TEAL = "#7BC8C4"
C_TEAL_DARK = "#267774"  # Accent
C_INK = "#1D242B"  # Crisp charcoal
C_MUTED = "#64707D"  # Muted slate

# Crossings rounded to six decimal places for annotation
X_FIX_CROSS = 0.234169
X_LOC_CROSS = 0.388043

fig = new_figure(178, 163)

# Panel a: local and limiting fixation responses to the environment.
ax_a = fig.add_axes([0.086, 0.705, 0.237, 0.229], facecolor="white")
x_a = data["a"][:, 0]
local = data["a"][:, 1]
fixation = data["a"][:, 2]
ax_a.axvspan(X_FIX_CROSS, X_LOC_CROSS, facecolor=C_SAND, alpha=0.42, zorder=0)
for crossing in [X_FIX_CROSS, X_LOC_CROSS]:
    ax_a.axvline(crossing, color=C_SAND_DARK, lw=0.65, ls=":", zorder=1)
ax_a.axhline(0, color="#B8C2CC", lw=0.7, zorder=1)
ax_a.plot(x_a, local / np.max(np.abs(local)), color=C_BLUE, lw=1.35, label="Local")
ax_a.plot(x_a, fixation / np.max(np.abs(fixation)), color=C_RED, lw=1.35, ls="--", label="Fixation")
ax_a.legend(
    frameon=False,
    fontsize=6.3,
    loc="lower center",
    ncol=2,
    bbox_to_anchor=(0.5, 1.013),
    borderaxespad=0,
    handlelength=1.6,
    columnspacing=0.95,
)
ax_a.set(xlim=(0, 1), ylim=(-1.13, 1.14), xticks=[0, 0.5, 1], yticks=[-1, 0, 1])
ax_a.set_xticklabels(["0", "0.5", "1"])
ax_a.set_xlabel(r"Starting frequency, $x$", fontsize=7.0, labelpad=2)
ax_a.set_ylabel("Scaled response", fontsize=7.1, labelpad=2)

# Panel b: continuous weak-response root at finite population sizes.
ax_b = fig.add_axes([0.414, 0.705, 0.232, 0.229], facecolor="white")
ax_b.axhline(X_LOC_CROSS, color=C_BLUE, lw=1.05, zorder=2)
ax_b.axhline(X_FIX_CROSS, color=C_MUTED, lw=1.0, ls=":", zorder=3)
ax_b.plot(data["b"][:, 0], data["b"][:, 1], color=C_RED, lw=1.4, zorder=4)
ax_b.text(1150, X_LOC_CROSS + 0.008, "Local", fontsize=6.4, color=C_BLUE, ha="right", va="bottom")
ax_b.text(
    1150,
    X_FIX_CROSS + 0.012,
    "Fixation limit",
    fontsize=6.4,
    color=C_MUTED,
    ha="right",
    va="bottom",
)
ax_b.text(16, 0.292, r"Finite-$N$ fixation", fontsize=6.4, color=C_RED, ha="left", va="bottom")
ax_b.set(
    xscale="log",
    xlim=(2.5, 1300),
    ylim=(0.214, 0.444),
    xticks=[3, 10, 100, 1000],
    yticks=[0.24, 0.32, 0.40],
)
ax_b.set_xticklabels(["3", "10", "100", "1,000"])
ax_b.set_yticklabels(["0.24", "0.32", "0.40"])
ax_b.set_xlabel(r"Population size, $N$", fontsize=7.0, labelpad=2)
ax_b.set_ylabel("Crossing frequency", fontsize=7.1, labelpad=2)

# Panel c: joint-limit fixation from two starting frequencies.
ax_c = fig.add_axes([0.745, 0.705, 0.233, 0.229], facecolor="white")
sizes = np.arange(len(data["c"]))
width = 0.32
ax_c.bar(
    sizes - width / 2,
    data["c"][:, 1],
    width,
    facecolor="#C56657",
    edgecolor=C_RED,
    linewidth=0.65,
    label=r"$x=0.15$",
    zorder=3,
)
ax_c.bar(
    sizes + width / 2,
    data["c"][:, 2],
    width,
    facecolor="#83B6DD",
    edgecolor="#1E5F93",
    linewidth=0.65,
    label=r"$x=0.60$",
    zorder=3,
)
ax_c.axhline(0, color="#8A98A5", lw=0.7, zorder=2)
ax_c.set_yscale("symlog", linthresh=0.001)
ax_c.set_xlim(-0.56, 2.56)
ax_c.set_ylim(-0.021, 1.8)
ax_c.set_xticks(sizes, [f"{value:g}" for value in data["c"][:, 0]])
ax_c.set_yticks([-0.01, -0.001, 0, 0.001, 0.01, 0.1, 1])
ax_c.set_yticklabels(["−0.01", "−0.001", "0", "0.001", "0.01", "0.1", "1"])
ax_c.set_xlabel(r"Rescaled selection, $\lambda$", fontsize=7.0, labelpad=2)
ax_c.set_ylabel(r"$F^{\mathrm{M}}-F^{\mathrm{SS}}$", fontsize=7.1, labelpad=2)
ax_c.legend(
    frameon=False,
    fontsize=6.3,
    loc="lower center",
    ncol=2,
    bbox_to_anchor=(0.5, 1.013),
    borderaxespad=0,
    handlelength=1.25,
    columnspacing=0.95,
)

for ax in (ax_a, ax_b, ax_c):
    ax.tick_params(colors=C_INK, labelsize=6.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(C_INK)

# TIER 2: Panels d, e, f — Fixation differences at lambda = 1, 10, 100

lam_specs = [
    (
        "d",
        r"$\lambda = 1$",
        "d_lim",
        "d_100",
        "d_1000",
        0.086,
        [-0.001, 0.0, 0.003, 0.006],
        ["−0.001", "0", "0.003", "0.006"],
        (-0.0015, 0.0078),
    ),
    (
        "e",
        r"$\lambda = 10$",
        "e_lim",
        "e_100",
        "e_1000",
        0.414,
        [0.0, 0.03, 0.06],
        ["0", "0.03", "0.06"],
        (-0.014, 0.078),
    ),
    (
        "f",
        r"$\lambda = 100$",
        "f_lim",
        "f_100",
        "f_1000",
        0.745,
        [0.0, 0.3, 0.6],
        ["0", "0.3", "0.6"],
        (-0.06, 0.75),
    ),
]

for lab, title_l, k_lim, k_100, k_1000, x_pos, yticks, ytlabs, ylim in lam_specs:
    ax_l = fig.add_axes([x_pos, 0.379, 0.232, 0.217], facecolor="white")
    ax_l.axhline(0, color="#B8C2CC", lw=0.65, zorder=1)

    arr_lim = data[k_lim]
    x_lim = arr_lim[:, 0]
    diff_lim = arr_lim[:, 1] - arr_lim[:, 2]

    arr_100 = data[k_100]
    arr_1000 = data[k_1000]

    ax_l.plot(
        arr_100[:, 1],
        arr_100[:, 2] - arr_100[:, 3],
        color=C_RED,
        lw=1.25,
        ls="-",
        label=r"$N=100$",
        zorder=2,
    )
    ax_l.plot(
        arr_1000[:, 1],
        arr_1000[:, 2] - arr_1000[:, 3],
        color=C_BLUE,
        lw=1.25,
        ls="-",
        label=r"$N=1000$",
        zorder=3,
    )
    ax_l.plot(x_lim, diff_lim, color=C_INK, lw=1.05, ls="--", label="Joint limit", zorder=4)

    ax_l.set_xlim(0, 1)
    ax_l.set_ylim(*ylim)
    ax_l.set_xticks([0, 0.5, 1.0])
    ax_l.set_xticklabels(["0", "0.5", "1"], fontsize=6.2, color=C_INK)
    ax_l.set_yticks(yticks)
    ax_l.set_yticklabels(ytlabs, fontsize=6.1, color=C_INK)
    ax_l.set_xlabel(r"$x$", fontsize=6.8, color=C_INK, labelpad=1.5)
    if lab == "d":
        ax_l.set_ylabel(r"$\Delta\phi$", fontsize=7.0, color=C_INK, labelpad=2)
    ax_l.text(
        0.05,
        0.94,
        title_l,
        transform=ax_l.transAxes,
        fontsize=6.8,
        fontweight="bold",
        color=C_INK,
        ha="left",
        va="top",
    )
    if lab == "f":
        ax_l.legend(
            frameon=False,
            fontsize=6.2,
            loc="lower right",
            bbox_to_anchor=(0.90, 0.08),
            handlelength=1.4,
            labelspacing=0.22,
            borderaxespad=0,
        )
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.spines["left"].set_color(C_INK)
    ax_l.spines["bottom"].set_color(C_INK)

# TIER 3: Panel g (Single founder crossing) + Panel h (Weak-response kappa sweep)

ax_g = fig.add_axes([0.086, 0.079, 0.389, 0.205], facecolor="white")
ax_g.axhline(0, color="#B8C2CC", lw=0.65, zorder=1)
ax_g.plot(
    data["g_lim"][:, 0],
    data["g_lim"][:, 1],
    color=C_INK,
    lw=1.25,
    ls="--",
    label="Joint limit",
    zorder=2,
)
ax_g.plot(
    data["g_fin"][:, 0],
    data["g_fin"][:, 1],
    marker="o",
    ms=4.5,
    ls="none",
    mfc="white",
    mec=C_RED,
    mew=0.85,
    label=r"$N=100$",
    zorder=4,
)
ax_g.plot(
    data["g_fin"][:, 0],
    data["g_fin"][:, 2],
    marker="o",
    ms=3.2,
    ls="none",
    mfc=C_BLUE,
    mec=C_BLUE,
    mew=0.55,
    label=r"$N=1000$",
    zorder=5,
)

# Highlight exact boundary-slope crossing at 217.68
ax_g.plot(
    [217.68303742000944], [0.0], marker="o", ms=4.5, mfc="white", mec=C_INK, mew=0.95, zorder=6
)
ax_g.annotate(
    r"$\lambda = 217.68$",
    xy=(217.68303742000944, 0.03),
    xytext=(65, 0.42),
    fontsize=6.2,
    fontweight="bold",
    color=C_INK,
    ha="center",
    va="center",
    arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, color=C_INK, lw=0.75),
)

ax_g.set_xscale("log")
ax_g.set_xlim(0.85, 340)
ax_g.set_ylim(-1.75, 0.78)
ax_g.set_xticks([1, 10, 100, 300])
ax_g.set_xticklabels(["1", "10", "100", "300"], fontsize=6.3, color=C_INK)
ax_g.set_yticks([-1.5, -1.0, -0.5, 0.0, 0.5])
ax_g.set_yticklabels(["−1.5", "−1.0", "−0.5", "0", "0.5"], fontsize=6.1, color=C_INK)
ax_g.set_xlabel(r"Rescaled selection, $\lambda = N\beta$", fontsize=7.0, color=C_INK, labelpad=2)
ax_g.set_ylabel(r"$N\Delta\phi(1)$", fontsize=7.2, color=C_INK, labelpad=2)
ax_g.legend(frameon=False, fontsize=6.2, loc="lower left", handlelength=1.4, labelspacing=0.2)
ax_g.spines["top"].set_visible(False)
ax_g.spines["right"].set_visible(False)
ax_g.spines["left"].set_color(C_INK)
ax_g.spines["bottom"].set_color(C_INK)

ax_h = fig.add_axes([0.590, 0.079, 0.388, 0.205], facecolor="white")
ax_h.axhline(0, color="#B8C2CC", lw=0.65, zorder=1)
xh = data["h"][:, 0]
ax_h.plot(xh, data["h"][:, 1], color=C_BLUE, lw=1.45, ls="-", zorder=3)
ax_h.plot(xh, data["h"][:, 2], color=C_RED, lw=1.35, ls="--", zorder=3)
ax_h.plot(xh, data["h"][:, 3], color=C_INK, lw=1.15, ls=":", zorder=2)

# Direct inline curve labels (Nature Physics style)
ax_h.text(
    0.72,
    0.39,
    r"$\kappa = 0.3$",
    fontsize=6.3,
    fontweight="bold",
    color=C_BLUE,
    ha="center",
    va="bottom",
)
ax_h.text(
    0.72,
    0.215,
    r"$\kappa = 0.7$",
    fontsize=6.3,
    fontweight="bold",
    color=C_RED,
    ha="center",
    va="bottom",
)
ax_h.text(0.42, -0.218, r"$\kappa = 1$", fontsize=6.2, color=C_INK, ha="left", va="center")

ax_h.set_xlim(0, 1)
ax_h.set_ylim(-0.26, 0.45)
ax_h.set_xticks([0, 0.5, 1.0])
ax_h.set_xticklabels(["0", "0.5", "1"], fontsize=6.3, color=C_INK)
ax_h.set_yticks([-0.2, 0.0, 0.2, 0.4])
ax_h.set_yticklabels(["−0.2", "0", "0.2", "0.4"], fontsize=6.1, color=C_INK)
ax_h.set_xlabel(r"Starting frequency, $x$", fontsize=7.0, color=C_INK, labelpad=2)
ax_h.set_ylabel(r"$x(1-x)\mathcal{Q}_N(x)$", fontsize=7.0, color=C_INK, labelpad=2)
ax_h.spines["top"].set_visible(False)
ax_h.spines["right"].set_visible(False)
ax_h.spines["left"].set_color(C_INK)
ax_h.spines["bottom"].set_color(C_INK)

# Clean bold lowercase panel labels floating in pure whitespace

labels_pos = [
    ("a", 0.012, 0.986),
    ("b", 0.343, 0.986),
    ("c", 0.672, 0.986),
    ("d", 0.012, 0.631),
    ("e", 0.343, 0.631),
    ("f", 0.672, 0.631),
    ("g", 0.012, 0.319),
    ("h", 0.515, 0.319),
]
for ch, lx, ly in labels_pos:
    fig.text(lx, ly, ch, fontsize=9.2, fontweight="bold", color=C_INK, va="top", ha="left")


headings = {
    "a": "Recruitment and fixation",
    "b": "Crossing frequencies",
    "c": "Starting abundance",
    "g": "One founder",
    "h": "Weak response by loading",
}
for panel, left, top in labels_pos:
    if panel in headings:
        fig.text(
            left + 0.032,
            top - 0.002,
            headings[panel],
            fontsize=7.4,
            color=C_INK,
            va="top",
            ha="left",
            fontweight="bold",
        )

save_figure(fig, 6)
