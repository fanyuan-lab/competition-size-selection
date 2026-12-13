"""Plot the numerical panels of the 18 retained SI figures from Source Data."""
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "checks"
LAYOUT = {1: 1, 2: 4, 4: 6, 5: 3, 6: 3, 7: 4, 8: 2, 10: 2, 11: 2, 12: 1,
          13: 1, 14: 1, 15: 1, 16: 5, 17: 4, 18: 4, 19: 3, 21: 4}
REGIMES = ["D", "C", "I", "D+C", "D+I"]
COLORS = ["#e4e6ea", "#83c5db", "#ec958a", "#f3cd79", "#899bd0"]


def tables(archive, number):
    raw = archive.read(f"Supplementary_Figure_{number}.txt").decode()
    for block in raw.split("\n\n"):
        rows = [s for s in block.splitlines() if s and not s.startswith("#")]
        if len(rows) > 1:
            # Only the two-candidate theta label in S8 and the environment
            # name in S16e are strings. Neither is a numerical coordinate.
            yield np.genfromtxt(StringIO("\n".join(rows[1:])), delimiter=",", ndmin=2).T


def lines(ax, x, ys, names, xlabel, ylabel):
    for y, name, style in zip(ys, names, ["-", "--", "-.", ":"]):
        ax.plot(x, y, style, label=name)
    ax.set(xlabel=xlabel, ylabel=ylabel)


def grid(ax, x, y, v, xlabel, ylabel, labels=None, **options):
    # Index by both coordinates so the result is independent of file order.
    xs, i = np.unique(x, return_inverse=True)
    ys, j = np.unique(y, return_inverse=True)
    if np.unique(j * len(xs) + i).size != len(xs) * len(ys) or len(x) != len(xs) * len(ys):
        raise ValueError("Expected one observation per grid point")
    data = np.empty((len(ys), len(xs)))
    data[j, i] = v
    if labels:
        options.update(cmap=ListedColormap(COLORS[:len(labels)]), vmin=-.5, vmax=len(labels)-.5)
    art = ax.pcolormesh(xs, ys, data, shading="nearest", rasterized=True, **options)
    bar = ax.figure.colorbar(art, ax=ax, pad=.03)
    if labels:
        bar.set_ticks(range(len(labels)), labels=labels)
    ax.set(xlabel=xlabel, ylabel=ylabel)


def branches(ax, data, name):
    x, unstable, stable, *ends = data
    ax.plot(x, stable, "C0-", label="stable")
    ax.plot(x, unstable, "C3--", label="unstable")
    # On these paths the gradient at zero is negative throughout.
    ax.plot(x, np.zeros_like(x), "C0-")
    for sign, style in [(1, "C0-"), (-1, "C3--")]:
        ax.plot(x, np.where(sign * ends[-1] > 0, 1, np.nan), style)
    ax.set(xlabel=name, ylabel="equilibrium frequency")


def draw(n, a, t):
    ax = a[0]
    if n == 1:
        for m, (x, h) in enumerate(t, 2):
            ax.plot(x, h, label=f"m = {m}")
        ax.set(xlabel="x", ylabel="weak gradient")
    elif n == 2:
        ax.set_facecolor("#e6e6e6")
        grid(ax, *t[0], "p", "initial x", cmap="Blues", vmin=.5, vmax=1)
        ax.set_title("Attractor (grey indicates D)")
        for j, title in enumerate(["Nonlinear", "η = 0.6", "η = 1"]):
            names = ["p = 0.5", "p = 1", "p = 2"] if j == 0 else ["δ = −0.1", "δ = 0", "δ = 0.1"]
            panel = a[j+1]
            for k, (x, weak, full) in enumerate(t[1+3*j:4+3*j]):
                panel.plot(x, weak, f"C{k}--")
                panel.plot(x, full, f"C{k}-", label=names[k])
            panel.set(xlabel="x", ylabel="gradient", title=title+" (weak dashed)")
    elif n == 4:
        g, e, x0, time, x = t[0]
        for j, panel in enumerate(a):
            for start in np.unique(x0):
                mask = (g == j//3) & (e == j % 3) & (x0 == start)
                panel.plot(time[mask], x[mask], label=f"initial {start:g}")
            panel.set(xlabel="τ", ylabel=["coordination", "snowdrift"][j//3]+"  x",
                      title=["Independent", "Shared", "Mixed"][j % 3], ylim=(0, 1))
    elif n == 5:
        for panel, data, name in zip(a, t, ["ω", "η", "κ"]):
            branches(panel, data, name)
    elif n == 6:
        for (p, h), size in zip(t[:3], [20, 100, 400]):
            ax.plot(p, 1000*h, label=f"N = {size}")
        ax.set(xlabel="p", ylabel=r"$10^3\partial_\omega R_C$")
        omega, k, prob, phi, _ = t[3]
        for target in np.unique(k):
            use = k == target
            for panel, y, name in [(a[1], 1e4*prob, r"$10^4 p_{\rm est}$"), (a[2], phi, r"$\phi_K$")]:
                panel.plot(omega[use], y[use], label=f"K = {target:g}")
                panel.set(xlabel="ω", ylabel=name)
    elif n == 7:
        c, k, low, high = t[0]
        for panel, delta, start in zip(a, [low, high], [.15, .6]):
            grid(panel, k, c, delta, "κ", "c", cmap="RdBu", vmin=-.075, vmax=.075)
            panel.set_title(f"Δφ at initial x = {start}")
        b, _, y, _, lin = t[1]
        lines(a[2], b, [y, lin], ["chain", "linear"], "β", "Δφ at initial x = 0.6")
        a[2].set_xscale("log")
        lines(a[3], t[2][0], t[2][1:], ["max RC", "min RD", "max ceiling"], "ω", "optimal κ")
    elif n == 8:
        x, theta, m, y = t[0]
        for value in (-1, 0, 1):
            use = (m == 3) & (theta == value)
            ax.plot(x[use], y[use], label=f"θ = {value}")
        ax.plot(x[m == 2], y[m == 2], "k:", label="m = 2")
        ax.set(xlabel="x", ylabel="recruitment drift")
        lines(a[1], t[1][0], np.abs(t[1][1:3]), ["full", "asymptotic"], "σ", "absolute response")
        a[1].set(xscale="log", yscale="log")
    elif n == 10:
        m, beta, sigma, m1, _, opt = t[0]
        for panel, count in zip(a, [3, 5]):
            for b in np.unique(beta):
                use = (m == count) & (beta == b)
                panel.plot(sigma[use], (opt-m1)[use], label=f"β = {b:g}")
            panel.set(xlabel="σ", ylabel="optimal drift − M1 drift", title=f"m = {count}")
    elif n == 11:
        for panel, (x, *ys), label in zip(a, t, ["critical cost", "fixation relative to M1"]):
            values = np.array(ys)
            if panel is a[1]:
                values = values - values[0]
            lines(panel, x, values, ["M1", "M2", "optimum"], "x", label)
    elif n == 12:
        m, *errors = t[0]
        for i, err in enumerate(errors, 2):
            ax.loglog(m, abs(err), ".-", label=f"order {i-1} residual")
            ax.loglog(m, abs(err[-1])*(m[-1]/m)**i, "k:", label=f"slope −{i}")
        ax.set_xticks([16, 32, 64, 128, 256, 512], ["16", "32", "64", "128", "256", "512"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set(xlabel="m", ylabel="absolute residual")
    elif n in (13, 14, 15):
        names, xlab, ylab = {
            13: (["private", "label", "sum"], "m/N", "first-order coefficient"),
            14: (["x", "x²", "√x", "0.6"], "x", "mixed − shared recruitment"),
            15: (["m = 3", "m = 5", "m = 10", "m = 20"], "σ", "moment ratio")
        }[n]
        lines(ax, t[0][0], t[0][1:], names, xlab, ylab)
    elif n == 16:
        for j in range(2):
            lines(a[j], t[0][0], t[0][1+2*j:3+2*j], ["shared", "mixed"], "x", f"G (m = {j+2})")
        for panel in a[:2]:
            panel.set_ylim(-.32, .32)
        lines(a[2], t[1][0], t[1][1:5], ["mean", "allocation", "shared", "sum"], "x", "weak gradient")
        m, eta, value = t[2]
        r = eta*(m-2)/m
        boundary = (abs(r-.16) < 1e-13) | (abs(r-.25) < 1e-13)
        codes = np.select([value == 0, value == 3, value == 4], [0., 1., 2.], default=np.nan)
        codes[boundary] = np.nan
        grid(a[3], m, eta, codes, "m", "η", ["D", "D+C", "D+I"])
        a[3].axhline(.6, color="k", ls=":", lw=1)
        a[3].plot([2, 3, 4], [.6]*3, "k.")
        b, s, _, _, code = t[3]
        grid(a[4], b, s, np.where(code < 0, np.nan, code), "β", "σ", ["−/−", "+/−"])
        a[4].plot(t[4][1], t[4][0], "k-", label="mixed zero")
        a[4].plot(1, 1, "ko", ms=4)
        a[4].set_title("Mixed / shared")
    elif n == 17:
        grid(ax, *t[0], "U", "W", REGIMES)
        grid(a[1], *t[1], "κ", "ω", REGIMES)
        a[1].axhline(.75, color="k", ls="--", lw=.8)
        for panel, data, title in zip(a[2:], t[2:], ["Weak", "Finite"]):
            branches(panel, data, "κ")
            panel.set(title=title, xlim=(0, .6))
    elif n == 18:
        lines(ax, t[0][0], t[0][[5, 4]], ["q = 1", "q = x"], "x", "weak gradient")
        lines(a[1], t[1][0], t[1][1:], ["x = 0", "x = 1"], "baseline synchrony", "weak gradient")
        omega, bound = t[2]
        a[2].fill_between(omega, bound, 4, alpha=.2, label="maintenance possible")
        a[2].plot(omega, bound)
        a[2].set(xlim=(0, 1), ylim=(0, 4), xlabel="ω", ylabel="χ")
        b, chi, _, _, h, _ = t[3]
        for value in (.5, 1, 2):
            use = chi == value
            a[3].semilogx(b[use], h[use], label=f"χ = {value:g}")
        a[3].set(xlabel="β", ylabel="full gradient")
    elif n == 19:
        x, m2, s2, m3, s3 = t[0]
        for panel, mixed, shared in [(ax, m2, s2), (a[1], m3, s3)]:
            lines(panel, x, [mixed, shared, x], ["mixed", "shared", "neutral"], "initial x", "fixation")
        a[2].plot(x, m3-s3)
        a[2].set(xlabel="initial x", ylabel="mixed − shared fixation")
        inset = a[2].inset_axes([.53, .14, .30, .28])
        inset.set_xticks([0, 1], ["M", "SS"])
        inset.bar([0, 1], 1e4*np.array([m3[1], s3[1]]))
        inset.set_ylabel(r"$10^4\rho_C$", fontsize=8)
        inset.tick_params(labelsize=7)
    elif n == 21:
        ax.axis("off")
        ax.text(.5, .5, "For an interior equilibrium\n"+r"$z^T(M_s-\chi\alpha_m\Gamma)z<0$"
                +"\nfor every nonzero tangent z\nimplies attraction from the interior.",
                transform=ax.transAxes, ha="center", va="center")
        a[1].step(*t[0], where="post")
        a[1].plot(.5, 5, "ko", ms=4)
        a[1].set(xlabel=r"$R_*/\chi$", ylabel="minimum m (sampled)")
        for panel, (_, r, p, s), m in zip(a[2:], t[1:], [3, 6]):
            np.testing.assert_allclose(r+p+s, 1, atol=1e-9)
            h = np.sqrt(.75)
            panel.plot([0, 1, .5, 0], [0, 0, h, 0], "k-", lw=.6)
            panel.plot(p+.5*s, h*s)
            panel.plot(.5, h/3, "o", mfc="none", mec="C0", ms=4)
            panel.plot(p[0]+.5*s[0], h*s[0], "ko", ms=4)
            for x, y, label in [(0, -.05, "R"), (1, -.05, "P"), (.5, h+.02, "S")]:
                panel.text(x, y, label, ha="center")
            panel.set(aspect="equal", title=f"m = {m}", ylim=(-.08, 1))
            panel.axis("off")


def main():
    source = next(p/"Source_Data.zip" for p in (ROOT, ROOT.parent, ROOT.parent/"Upload")
                  if (p/"Source_Data.zip").is_file())
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "legend.fontsize": 7, "pdf.fonttype": 42})
    with ZipFile(source) as archive:
        for n, count in LAYOUT.items():
            cols = 2 if count == 4 else min(3, count)
            rows = (count + cols - 1)//cols
            fig, axes = plt.subplots(rows, cols, figsize=(4.1*cols, 3.1*rows),
                                     squeeze=False, layout="constrained")
            panels = axes.ravel()
            draw(n, panels, list(tables(archive, n)))
            for i, panel in enumerate(panels):
                if i >= count:
                    panel.set_visible(False)
                    continue
                if count > 1:
                    panel.set_title(chr(97+i), loc="left", weight="bold")
                if panel.get_legend_handles_labels()[0]:
                    panel.legend(frameon=False)
            fig.suptitle(f"Supplementary Figure {n}   /   Source Data check")
            fig.savefig(OUT/f"Supplementary_Figure_{n}.pdf", dpi=300)
            plt.close(fig)


if __name__ == "__main__":
    main()
