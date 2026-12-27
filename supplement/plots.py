"""Upper panels of Supplementary Figures 1 to 6."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIGURES = Path.cwd().parents[1] / "figures"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.unicode_minus": True,
        "text.color": "#1D242B",
    }
)


def new_figure(width_mm, height_mm):
    return plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), dpi=300, facecolor="white")


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


blue, red, green, ink = "#1668ad", "#bf4528", "#008371", "#223347"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#465563",
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "axes.labelpad": 2.5,
    }
)


def table(key):
    # Transpose once so the panel functions unpack the CSV columns in file order.
    return np.loadtxt(key + ".csv", delimiter=",", skiprows=1).T


def layout(titles):
    rows = len(titles) // 2
    fig = new_figure(180, {1: 65, 2: 129, 3: 177}[rows])
    axes = fig.subplots(rows, 2).flatten()
    fig.subplots_adjust(left=0.101, right=0.978, bottom=0.102, top=0.929, hspace=0.50, wspace=0.325)
    if rows == 1:
        fig.subplots_adjust(bottom=0.21, top=0.855)
    if rows == 3:
        fig.subplots_adjust(bottom=0.076, top=0.949, hspace=0.61)
    for tag, ax, title in zip("abcdef", axes, titles):
        ax.set_title(title, loc="left", fontsize=8.7, fontweight="bold", pad=7)
        ax.text(-0.202, 1.063, tag, weight="bold", fontsize=11, transform=ax.transAxes)
        ax.tick_params(labelsize=7.5)
    return fig, axes


def zero(ax):
    ax.axhline(0, color="#788690", lw=0.65, zorder=0)


def figure_s1():
    fig, (a, b, c, d) = layout(
        [
            "Reproductive weights",
            "Bias without replacement",
            "Selection near fixation",
            "Single-mutant crossing at finite size",
        ]
    )
    y, exponential, softplus, bounded = table("weights")
    for values, color, label in [
        (exponential, blue, "Exponential"),
        (softplus, green, "Softplus"),
        (bounded, red, "Bounded"),
    ]:
        a.plot(y, values, color=color, label=label)
    for x in [-1, 0.7]:
        a.axvline(x, color="#8f9ca6", lw=0.75, ls=":", zorder=0)
    a.set(
        xlim=(-2.5, 1.3),
        ylim=(0, 3.8),
        xlabel="Score, $y$",
        ylabel="Weight, $f(y)$",
        xticks=[-2, -1, 0, 0.7, 1.3],
    )
    a.legend(loc="upper left")

    n, m, v = table("sampling")
    zero(b)
    for size, col in [(20, red), (30, green), (50, blue), (100, ink)]:
        mask = (n == size) & (m <= 50)
        b.plot(m[mask], v[mask] * 1000, label=str(size), color=col)
    b.set(xlabel="Number of competitors, $m$", ylabel=r"$10^3(P_{m,N}-x)$")
    b.legend(title="$N$", title_fontsize=7, ncol=2, loc="lower right")
    k, boundary = table("boundary")
    c.fill_between(k, k, 1, color="#d6eeeb")
    c.fill_between(k, 0, k, color="#f7e5dd")
    c.plot(k, boundary, color=ink)
    c.text(0.14, 0.72, r"$c_m^*(1)>0$", color=green)
    c.text(0.55, 0.24, r"$c_m^*(1)<0$", color=red)
    c.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel=r"Cooperator loading, $\kappa$",
        ylabel=r"Factor correlation, $\omega$",
    )
    lam, lim, v1, v2, v3 = table("crossing")
    zero(d)
    for v, col, sty, label in [
        (v1, blue, "-", r"$10^3$"),
        (v2, red, "-", r"$10^4$"),
        (v3, green, "-", r"$10^5$"),
        (lim, ink, "--", "Limit"),
    ]:
        d.plot(lam, v, color=col, ls=sty, lw=1.25, label=label)
    d.set(
        xlim=(190, 225),
        ylim=(-0.41, 0.42),
        xlabel=r"Rescaled selection, $\lambda=N\beta$",
        ylabel=r"$N[\phi_{\rm PS}(1)-\phi_{\rm FS}(1)]$",
    )
    d.legend(ncol=2, loc="upper left", columnspacing=0.85, handlelength=1.5)
    inset = d.inset_axes([0.58, 0.11, 0.39, 0.29])
    zero(inset)
    for v, col, sty in [(v3, green, "-"), (lim, ink, "--")]:
        inset.plot(lam, v, color=col, ls=sty, lw=1)
    inset.set(xlim=(217, 218), ylim=(-0.009, 0.009), xticks=[217, 218], yticks=[0])
    inset.tick_params(labelsize=6, pad=1)
    save_figure(fig, "FigS1a-d")


def figure_s2():
    fig, (a, b, c, d, e, f) = layout(
        [
            "Reproduction at equal frequencies",
            "Fixation from one copy",
            "Reproductive advantage in A",
            "Fixation advantage in A",
            "Reproduction in A at $N=12$",
            "Fixation in A at $N=12$",
        ]
    )
    # The table stores multipliers in thousandths. A value of 990 reduces C weights by 1%.
    law, N, scale, m, local, fix = table("windows_double")
    for ax, values, label in [
        (a, local * 1000, r"$10^3[P_{m,12}(6)-1/2]$"),
        (b, fix * 100, r"$100[12\phi_{m,12}(1)-1]$"),
    ]:
        zero(ax)
        for code, name, color, style in [(0, "A", blue, "o-"), (1, "B", red, "s--")]:
            sel = (law == code) & (N == 12) & (scale == 990)
            ax.plot(m[sel], values[sel], style, color=color, label=name, ms=4, mfc="white")
        ax.legend(loc="upper left")
        ax.set(xticks=range(2, 13), xlabel="Number of competitors, $m$", ylabel=label)
    for ax, values in [(c, local), (d, fix)]:
        for sign, color, marker, name in [(1, blue, "o", "Positive"), (-1, red, "x", "Negative")]:
            sel = (law == 0) & (scale == 990) & (values * sign > 0)
            ax.scatter(m[sel], N[sel], marker=marker, color=color, s=12, label=name, linewidths=0.8)
        ax.legend(loc="lower right")
        ax.set(
            xlim=(1, 25),
            ylim=(5, 25),
            xticks=[2, 6, 10, 14, 18, 22],
            yticks=range(6, 25, 2),
            xlabel="Number of competitors, $m$",
            ylabel="Population size, $N$",
        )
    keep = (law == 0) & (N == 12) & (scale == 990)
    for ax, y, upper, label in [
        (e, local * 1000, 6, r"$10^3[P_{m,12}(6)-1/2]$"),
        (f, fix * 100, 9, r"$100[12\phi_{m,12}(1)-1]$"),
    ]:
        zero(ax)
        ax.axvspan(2.5, upper + 0.5, color=blue, alpha=0.10, lw=0)
        ax.plot(m[keep], y[keep], "-o", ms=3.8, color=blue)
        ax.text(
            (upper + 3) / 2,
            0.08,
            rf"$3\leq m\leq {upper}$",
            ha="center",
            transform=ax.get_xaxis_transform(),
            fontsize=7,
            color=blue,
        )
        ax.set(xlim=(1.7, 12.3), xticks=range(2, 13), xlabel="Number of competitors, $m$", ylabel=label)
    save_figure(fig, "FigS2")


def figure_s3():
    fig, (a, b, c, d) = layout(
        [
            "Single mutant relative to neutrality",
            "Contributions to fixation",
            "Cost thresholds at weak selection",
            "Selection from a single mutant",
        ]
    )
    n, m, p, phi, local = table("size12")
    pos = a.get_position()
    a.set_position([pos.x0, pos.y0 + 0.53 * pos.height, pos.width, 0.47 * pos.height])
    bottom = fig.add_axes([pos.x0, pos.y0, pos.width, 0.46 * pos.height])
    for ax, v, col, text in [(a, p, blue, "Reproduction"), (bottom, phi, red, "Fixation")]:
        zero(ax)
        ax.axvspan(2.5, 6.5, color="#f7eacb", alpha=0.75, zorder=-2)
        # For one founder, both neutral probabilities are 1/N. Express changes relative to 1/N.
        ax.plot(m, 100 * (n * v - 1), "-o", color=col, ms=3)
        ax.set(xlim=(1.75, 12.25), xticks=np.arange(2, 13, 2))
        ax.text(0.06, 0.72, text, color=col, transform=ax.transAxes, fontsize=7)
    a.set_ylim(-0.22, 0.15)
    a.set_yticks([-0.2, 0, 0.1])
    a.tick_params(bottom=False, labelbottom=False)
    a.spines["bottom"].set_visible(False)
    bottom.set(ylim=(-1.65, 6), yticks=[0, 3, 6], xlabel="Number of competitors, $m$")
    fig.text(0.018, pos.y0 + 0.5 * pos.height, "Change from neutrality (%)", rotation=90, va="center")
    _, i, _, _, y = table("visits12")
    zero(b)
    b.bar(i, 1000 * y, color=np.where(y > 0, green, red), width=0.69)
    # Accumulate contributions by cooperator count, regardless of when the chain visits each count.
    b.plot(i, 1000 * np.cumsum(y), "-o", ms=2.9, color=ink, label="Cumulative")
    b.set(
        xlabel="Cooperator count, $i$",
        ylabel=r"Fixation contribution ($\times 10^3$)",
        xticks=i[::2],
        ylim=(-0.18, 0.43),
    )
    b.legend(loc="upper left")
    N, R, F, R0, F0 = table("thresholds")
    c.set_xscale("log")
    c.fill_between(N, R, F, where=F > R, color="#f7eacb", interpolate=True)
    for v, color, ls in [(R, blue, "-"), (F, red, "-"), (R0, blue, "--"), (F0, red, "--")]:
        c.plot(N, v, color=color, ls=ls, lw=1.3)
    c.set(xlim=(3, 120), ylim=(0, 0.135), xlabel="Population size, $N$", ylabel="Critical cost")
    c.set_xticks([3, 6, 12, 24, 60, 120], ["3", "6", "12", "24", "60", "120"])
    c.text(3.4, 0.122, "Reproduction", color=blue, fontsize=7)
    c.text(3.4, 0.095, "Fixation", color=red, fontsize=7)
    c.text(44, 0.099, "$q=0.5$", color=ink, fontsize=7)
    c.text(40, 0.028, "$q=x$", color=ink, fontsize=7)
    n, m, r, f, u, v = table("founder_grid")
    for mask, col, label in [
        ((r < 0) & (f < 0), ink, "Both below"),
        ((r < 0) & (f > 0), red, "Fixation alone above"),
        ((r > 0) & (f > 0), blue, "Both above"),
    ]:
        d.scatter(n[mask], m[mask], s=11, marker="s", color=col, label=label)
    assert not np.any((r > 0) & (f < 0))
    d.scatter(n[r * u < 0], m[r * u < 0], s=22, facecolor="none", edgecolor="black", lw=0.7)
    d.scatter(n[u == 0], m[u == 0], s=12, marker="x", color="black", lw=0.9)
    d.set(xlim=(2, 31), ylim=(1, 31), xlabel="Population size, $N$", ylabel="Number of competitors, $m$")
    d.legend(loc="upper left", fontsize=6.6, handletextpad=0.2)
    b.plot(i[-1], 1000 * y.sum(), "D", color=ink, ms=4)
    c.plot(12, 0.04, "D", color=ink, ms=4)
    a.set_xticks([2, 3, 4, 6, 7, 8, 10, 12])
    bottom.set_xticks([2, 3, 4, 6, 7, 8, 10, 12])
    save_figure(fig, "FigS3a-d")


def figure_s4():
    fig, (c, d) = layout(["Opposing contributions at $m=3$", "Effect of competition size"])
    x, _, _, cc, dd, total, *curves = table("composition")
    for ax in (c, d):
        zero(ax)
        ax.set(xlim=(0, 1), xlabel="Cooperator frequency, $x$")
    for y, col, ls, label in [(cc, blue, "-", "CCD"), (dd, red, "--", "CDD"), (total, ink, "-", "Sum")]:
        c.plot(x, y, color=col, ls=ls, label=label, lw=1.9 if label == "Sum" else 1.35)
    c.set_ylabel(r"Contribution to $\Delta P_3$")
    c.legend(loc="upper left")
    for m, y, col, ls in zip(
        ["2", "3", "5", "10", r"\infty"],
        curves,
        ["#778592", ink, blue, green, "#805295"],
        ["--", "-", "-.", "-", ":"],
    ):
        d.plot(x, y, color=col, ls=ls, label=f"$m={m}$")
    d.set_ylabel(r"$\Delta P_m=P_m^{\mathrm{PS}}-P_m^{\mathrm{FS}}$")
    d.legend(loc="upper left", ncol=2, columnspacing=0.6, fontsize=6.7)
    save_figure(fig, "FigS4a-b")


def figure_s5():
    fig, (a, b, c, d) = layout(
        [
            "Two interior equilibria",
            "Exposure matched at equal frequencies",
            "Regimes at three competitors",
            "Cost windows at $q=x$",
        ]
    )
    x, y, z = table("cost_curves")
    lo, hi, k = table("equilibria")
    a.plot(x, y, color=blue, label="Numerical")
    a.plot(x, z, "--", color=ink, label="Weak limit")
    a.axhline(0.03, color=red, lw=0.9)
    a.legend(loc="upper left")
    a.set(ylabel="Critical cost", xlim=(0, 1), xlabel="Cooperator frequency, $x$")
    x, p, q = table("feedback")
    zero(b)
    b.plot(x, p, color=blue, label="$q=x$")
    b.plot(x, q, "--", color=green, label="$q=0.5$")
    b.legend(loc="upper right")
    b.plot(0.5, p[len(x) // 2], "D", color=ink, ms=3)
    b.set(xlim=(0, 1), xlabel="Cooperator frequency, $x$", ylabel=r"$(P_3-x)/[x(1-x)]$")
    for ax, v in [(a, 0.03), (b, 0)]:
        for u, col in [(lo, "white"), (hi, blue)]:
            ax.plot(u, v, "o", mfc=col, mec=blue, ms=4.5)
    b.plot(k, 0, "o", color=green, ms=4.5)
    for ax, key, top in [(c, "exposure", 0.06), (d, "windows", 0.19)]:
        t, _, peak, end = table(key)
        for low, high, col in [(0, end, "#d7eee6"), (end, peak, "#dae9f7"), (peak, top, "#f8e3db")]:
            if ax == c:
                ax.fill_between(t, low, high, color=col)
            else:
                ax.bar(t, high - low, bottom=low, width=0.94, color=col)
        for y, col in [(peak, blue), (end, green)]:
            if ax == c:
                ax.plot(t, y, color=col)
            else:
                ax.plot(t, y, "_", color=col, ms=11)
        ax.set(ylim=(0, top), ylabel="Donation cost, $c$")
        for u, v, label, col in [
            (0.23, 0.8, "D", red),
            (0.7727, 0.47, "D + I", blue),
            (0.7727, 0.062, "D + C", green),
        ]:
            ax.text(u, v, label, transform=ax.transAxes, weight="bold", ha="center", color=col)
    c.set(xlim=(0, 1), xlabel=r"Exposure coefficient, $\eta$")
    d.set(xlim=(1.5, 12.5), xticks=[2, 3, 4, 6, 8, 10, 12], xlabel="Number of competitors, $m$")
    for x0, x1 in [(0.145, 0.02), (0.22, 0.79), (0.98, 0.86)]:
        a.annotate("", (x1, 0.006), (x0, 0.006), arrowprops=dict(arrowstyle="->", color=ink, lw=0.8))
    d.axhline(0.03, color=ink, lw=0.85, ls="--")
    d.plot([2, 3, 4], [0.03] * 3, "o", color=ink, ms=3)
    save_figure(fig, "FigS5a-d")


def figure_s6():
    fig, (b, d) = layout(["Fixation from one copy", "Two stages of fixation"])
    data = table("curves").T
    _, m, _, fixation, _, reach, finish = data[data[:, 0] == 0.8].T
    for ax in (b, d):
        ax.set_xscale("log")
        ax.set_xlim(1.95, 99)
        ax.set_xticks([2, 4, 8, 16, 32, 48, 96], ["2", "4", "8", "16", "32", "48", "96"])
        ax.minorticks_off()
        ax.set_xlabel("Number of competitors, $m$")
        for left, right in [(3.5, 8.5), (48.5, 96.5)]:
            ax.axvspan(left, right, color="#faedcf", zorder=-5)
        ax.axhline(1, lw=0.8, color="#737f8c", ls="--", zorder=-1)

    for k, col, ls in [(0.795, blue, "--"), (0.8, red, "-"), (0.805, green, "-."), (0.82, ink, ":")]:
        y = data[data[:, 0] == k, 3]
        b.plot(
            m,
            y,
            color=col,
            ls=ls,
            lw=1.7 if k == 0.8 else 1.3,
            marker="." if k == 0.8 else None,
            ms=3.4,
            zorder=4 if k == 0.8 else 2,
        )
        b.text(108, y[-1], f"{k:.3f}", va="center", color=col, fontsize=7.4)
    b.set(xlim=(1.95, 183), ylim=(0.4, 1.43), ylabel=r"Relative fixation, $N\phi(1)$")
    b.text(131, 1.37, r"$\kappa$", ha="center", color=ink)
    b.spines["bottom"].set_bounds(2, 96)
    b.lines[0].set_xdata([0, np.log(96 / 1.95) / np.log(183 / 1.95)])

    d.plot(m, reach, color=blue)
    d.plot(m, finish, color=green, ls="--")
    d.plot(m, fixation, color=red, marker=".", ms=3)
    d.set(ylim=(0, 3.65), ylabel="Probability relative to neutrality", yticks=[0, 1, 2, 3])
    d.text(2.22, 2.91, "Reach 48 from 1", color=blue, fontsize=7.5)
    d.text(2.22, 2.44, "Fix from 48", color=green, fontsize=7.5)
    d.text(2.22, 1.97, "Fix from 1", color=red, fontsize=7.5)
    save_figure(fig, "FigS6a-b")


if __name__ == "__main__":
    figure_s1()
    figure_s2()
    figure_s3()
    figure_s4()
    figure_s5()
    figure_s6()
