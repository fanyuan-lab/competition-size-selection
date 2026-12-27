"""Supplementary Figure 7 and the lower panels of Figures S1 and S3 to S6."""

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle
from scipy.special import expit, roots_hermitenorm

C, D, G, K = "#2F6F8F", "#C05C44", "#2A8276", "#24323F"
BLUE, PEACH, MINT, GRAY = "#E3EFF6", "#FBEDE3", "#E1F1EA", "#EEF1F4"
cold = LinearSegmentedColormap.from_list("blue", ["#f4f8fa", "#afdce3", "#3088a5", "#163c67"])
signed = LinearSegmentedColormap.from_list("sign", [D, "#f4b68f", "#fffdf8", "#88d6c9", G])
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#8292a2",
        "text.color": K,
        "axes.labelcolor": K,
        "xtick.color": K,
        "ytick.color": K,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
        "legend.fontsize": 6.9,
        "legend.handlelength": 1.5,
        "legend.columnspacing": 1,
        "legend.frameon": False,
        "legend.borderaxespad": 0.16,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
        "axes.labelpad": 2,
    }
)

FIGURES = Path.cwd().parents[1] / "figures"


def canvas(h):
    global fig, H
    H = h
    fig = plt.figure(figsize=(510 / 72, H / 72))


def axis(x, y, w, h, blank=False):
    a = fig.add_axes([x / 510, 1 - (y + h) / H, w / 510, h / H])
    a.tick_params(length=2, pad=2, width=0.6)
    if blank:
        a.axis("off")
        a.set(xlim=(0, w), ylim=(h, 0))
    return a


def heading(x, y, key, title, main=False):
    color = K
    fig.text(x / 510, 1 - y / H, key, fontsize=10.5, weight="bold", color=color)
    fig.text((x + 14) / 510, 1 - y / H, title, fontsize=8.4 if main else 7.9, weight="bold", color=color)


def note(a, x, y, t, c=K, fs=7, ha="center", bold=True, **kw):
    a.text(x, y, t, color=c, fontsize=fs, ha=ha, va="center", weight="bold" if bold else "normal", **kw)


def zero(a, y=0):
    a.axhline(y, lw=0.7, color="#8494a4", zorder=1)


def arrow(a, x, y, u, v, c=K):
    a.annotate(
        "",
        xy=(u, v),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", lw=1, color=c, shrinkA=0, shrinkB=0),
    )


def read(name):
    return np.genfromtxt(name + ".csv", delimiter=",", names=True, dtype=None, encoding="utf8")


def data(name, header, *cols):
    np.savetxt(name + ".csv", np.column_stack(cols), delimiter=",", header=header, comments="")


def mlog(a, last=96):
    ticks = [i for i in [2, 4, 8, 16, 32, 64] if i < last * 0.8] + [last]
    a.set_xscale("log", base=2)
    a.set_xticks(ticks, ticks)
    a.set_xlim(1.9, last * 1.05)


def strip(x, y, w, cm, v0, v1, ticks, label):
    a = axis(x, y, w, 5)
    a.pcolormesh(
        np.linspace(v0, v1, 101), [0, 1], np.arange(100)[None, :], cmap=cm, edgecolors="face", lw=0.12
    )
    a.set(yticks=[], xticks=ticks)
    a.tick_params(labelsize=6.4, length=1, pad=1)
    note(a, 0.5, 2.35, label, fs=6.6, transform=a.transAxes)
    for sp in a.spines.values():
        sp.set_visible(False)


def classify(local, fix):
    tol = 1e-12
    assert not np.any((local > tol) & (fix <= tol))
    # Codes 0, 1, 2 and 3 mark neither advantage, fixation only, both and a local tie.
    return np.where(abs(local) <= tol, 3, np.where(local > 0, 2, np.where(fix > 0, 1, 0)))


classes = ListedColormap([D, "#7ecdbc", C, K])


def signgrid(a, X, Y, Z):
    # Coalesce equal vertical runs. Each edge still lies at a half integer.
    for j, col in enumerate(Z.T):
        for value, color in enumerate(classes.colors):
            iy = np.flatnonzero(col == value)
            for run in np.split(iy, np.where(np.diff(iy) > 1)[0] + 1):
                if len(run):
                    a.add_patch(Rectangle((X[j], Y[run[0]]), 1, len(run), fc=color, ec=color, lw=0.12))
    a.set(xlim=(X[0], X[-1]), ylim=(Y[0], Y[-1]))
    a.set_xscale("log", base=2)
    a.set_xticks([2, 3, 4, 6, 10, 16, 30, 60], [2, 3, 4, 6, 10, 16, 30, 60])
    a.set_xlabel("Competitors, m")


x = np.linspace(0, 1, 401)
M = np.arange(2, 33)
alpha = 1 - 2 / M
B = x * (1 - 1.36 * x)
grad = alpha[:, None] * B - 0.11
data("frequency_map", "m,x,gradient", np.repeat(M, len(x)), np.tile(x, len(M)), grad.ravel())
u = M[3:]
delta = np.sqrt(1 - 5.44 * 0.11 / alpha[3:])
lo, hi = (1 - delta) / 2.72, (1 + delta) / 2.72
assert np.max(abs(-0.11 + alpha[3:] * lo * (1 - 1.36 * lo))) < 1e-15
assert np.max(abs(-0.11 + alpha[3:] * hi * (1 - 1.36 * hi))) < 1e-15
data("branches", "m,repelling,attracting", u, lo, hi)

path = read("path")
m = np.arange(2, 97)
s = read("sensitivity_states")
t = s["contribution_to_minus_dNphi"].reshape(95, 95)[:, 1:]
np.testing.assert_array_equal(s["m"].reshape(95, 95)[0], np.arange(2, 97))
tot = t.sum(axis=0)
pct = 100 * t / tot
peak = pct.argmax(axis=0) + 1
data("sensitivity_grid", "m,i,percent", np.tile(m[1:], 95), np.repeat(np.arange(1, 96), 94), pct.ravel())
np.testing.assert_allclose(pct.sum(axis=0), 100)
profile = read("profile")
np.testing.assert_array_equal(m[1:], profile["m"])
np.testing.assert_allclose(tot, profile["minus_dNphi"])
np.testing.assert_array_equal(peak, profile["peak_count"])
sw = read("switches")
c = sw["contribution"].reshape(3, 95)
old = sw["old"].reshape(3, 95)[:, 0].astype(int)
labels = [f"{n} → {n + 1}" for n in old]
norm = 100 * c / np.abs(c).sum(axis=1, keepdims=True)
data("switch_grid", "old,new,i,percent", sw["old"], sw["new"], sw["i"], norm.ravel())
positive = c.clip(min=0).sum(axis=1)
negative = c.clip(max=0).sum(axis=1)
net = c.sum(axis=1)
v = read("curves")
v = v[v["kappa"] == 0.8]
np.testing.assert_allclose(net, v["Nphi"][old - 1] - v["Nphi"][old - 2], atol=1e-10)
data("balance", "old,new,positive,negative,net", old, old + 1, positive, negative, net)
data(
    "cumulative",
    "old,new,i,cumulative_percent",
    sw["old"],
    sw["new"],
    sw["i"],
    np.cumsum(norm, axis=1).ravel(),
)
selected = np.array([3, 6, 24])
data(
    "drift",
    "m,x,scaled_drift",
    np.repeat(selected, len(x)),
    np.tile(x, len(selected)),
    (x * (1 - x) * grad[selected - 2]).ravel(),
)

canvas(426)
heading(3, 12, "a", "Shared responses in a triple")
r = np.linspace(0, 1, 51)


def share(order, sigma=1.0):
    z, w = roots_hermitenorm(order)
    w = w / w.sum()
    y = z[:, None] * np.sqrt(2)
    out = []
    # Subtracting the same singleton score changes the correlation from r to (1+r)/2.
    for rho in (1 + r) / 2:
        b = rho * y + np.sqrt(2 * (1 - rho**2)) * z
        out.append(w @ expit(np.logaddexp(sigma * y, sigma * b)) @ w)
    return np.array(out)


a = axis(38, 29, 193, 86)
curves = []
for scale, ls in [(0.5, ":"), (1, "-"), (1.5, "--")]:
    u0 = share(80, scale)
    error = np.max(abs(share(100, scale) - u0))
    print("Triple quadrature error estimate", scale, error)
    assert error < 1e-8
    curves.extend(zip([scale] * len(r), r, u0, 1 - u0))
    for sign, col in [(1, C), (-1, D)]:
        # Subtract the independent baseline and convert the change to percentage points.
        a.plot(r, sign * 100 * (u0 - u0[0]), ls, color=col)
    a.plot([], [], ls, color=K, label=rf"$\sigma={scale}$")
data("triple_noise", "sigma,r,CCD,CDD", *zip(*curves))
zero(a)
a.legend(loc="upper left", ncol=3)
for y, t, col in [(4.3, "CDD", D), (-4.3, "CCD", C), (0, "CD", K)]:
    note(a, 1.09, y, t, col)
a.set(xlim=(0, 1.19), ylim=(-8, 10), xlabel="Within-type correlation", ylabel="Change in C share (pp)")
heading(258, 12, "b", "Sampling without replacement")
a = axis(292, 29, 207, 86)
zero(a)
s = read("sampling")
for n, col, ls in [(20, D, "--"), (30, G, "-."), (100, C, "-")]:
    z = s[(s["N"] == n) & (s["m"] <= 40)]
    a.plot(z["m"], 1000 * z["bias"], ls, color=col, label=f"N = {n}")
    if n <= 40:
        a.scatter(n, 1000 * z["bias"][-1], color=col, s=10)
a.legend(loc="lower right")
a.set(xlabel="Competitors, m", ylabel="Bias (×10$^{-3}$)")
heading(3, 155, "c", "Drift under proportional exposure")
a = axis(38, 174, 193, 83)
zero(a)
for m0, col in [(3, D), (6, G), (24, C)]:
    a.plot(x, x * (1 - x) * grad[m0 - 2], color=col, label=f"m = {m0}")
a.legend()
a.set(xlabel="Cooperator frequency, x", ylabel="Scaled drift")
heading(258, 155, "d", "Starting abundance at N = 60")
a = axis(292, 174, 207, 83)
zero(a)
s = read("starting_counts")
for m0, col in [(3, D), (4, G), (6, C)]:
    z = s[(s["m"] == m0) & (s["i"] <= 20)]
    a.plot(z["i"], z["gradient"], color=col, label=f"m = {m0}")
    a.plot(z["i"], z["weighted"], "--", color=col, lw=1)
a.set(xlabel="Initial copies, j", ylabel="Gradient", xticks=[1, 5, 10, 15, 20], ylim=(-0.079, 0.09))
a.legend(loc="lower right", ncol=3)
heading(3, 297, "e", "Sensitivity by count")
a = axis(38, 314, 193, 85)
for m0, col in [(3, G), (5, D), (96, C)]:
    a.plot(np.arange(1, 96), pct[:, m0 - 3], label=f"m = {m0}", color=col)
a.legend(loc="upper left")
a.set(xlabel="Cooperator count, i", ylabel="Sensitivity share (%)", xticks=[1, 24, 48, 72, 95])
heading(258, 297, "f", "Accumulation across counts")
a = axis(292, 314, 207, 85)
zero(a)
for row, col, ls, label in zip(norm, [G, D, C], ["-", "--", ":"], labels):
    a.plot(np.arange(1, 96), row.cumsum(), ls, label=label, color=col)
a.legend(loc="upper left")
a.set(xlabel="Cooperator count, i", ylabel="Cumulative share (%)", xticks=[1, 24, 48, 72, 95])
fig.savefig(FIGURES / "FigS7.pdf", metadata={"CreationDate": None})
plt.close(fig)


# Additional rows in the supplementary figures use the same numerical tables.
def row(i):
    fig.savefig(FIGURES / f"{i}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


canvas(135)
heading(3, 14, "e", "Finite sampling")
a = axis(36, 30, 213, 76)
s = read("sampling")
first = read("first")
grid = np.full((20, 199), np.nan)
grid[(s["N"] // 10 - 1).astype(int), (s["m"] - 2).astype(int)] = 1000 * s["bias"]
assert np.isfinite(grid).sum() == 2080
a.set_facecolor(GRAY)
a.set_xscale("log", base=2)
lim = np.ceil(np.nanmax(abs(grid)))
a.pcolormesh(
    np.arange(1.5, 201),
    np.arange(5, 206, 10),
    grid,
    cmap=signed,
    vmin=-lim,
    vmax=lim,
    edgecolors="face",
    lw=0.15,
)
strip(176, 12, 72, signed, -lim, lim, [-lim, 0, lim], "Bias (×10$^{-3}$)")
for N, m0 in first:
    vals = s[(s["N"] == N) & (s["bias"] > 0)]["m"]
    np.testing.assert_array_equal(vals, np.arange(m0, N + 1) if m0 else [])
    if m0:
        a.scatter(m0, N, color=K, s=5)
a.set_xticks([2, 4, 8, 16, 32, 64, 128, 200], [2, 4, 8, 16, 32, 64, 128, 200])
a.set(yticks=[10, 50, 100, 150, 200], xlabel="Competitors, m", ylabel="Population size, N")
note(a, 3.6, 169, "−", K, 11)
note(a, 38, 169, "+", K, 10)
note(a, 99, 40, "m > N", K, 6.5)
heading(270, 14, "f", "First positive size")
a = axis(302, 30, 193, 76)
independent = read("independent")
first_size = int(independent["m"][independent["bias"] > 0].min())
a.axhline(first_size, ls="--", color=G, lw=1)
a.scatter(first["N"][2:], first["first_positive_m_or_zero"][2:], s=10, color=C)
a.scatter([10, 20], [13, 13], marker="x", color=D, s=14)
note(a, 61, 13, "None", D, 6.6)
note(a, 135, 24, "Independent draws", G, 6.4)
note(a, 135, 22, f"m = {first_size}", G, 6.4)
a.set(
    xlim=(0, 210),
    ylim=(12, 29),
    xticks=[10, 50, 100, 150, 200],
    yticks=[16, 20, 24, 28],
    xlabel="Population size, N",
    ylabel="Size, m",
)

row("FigS1e-f")
canvas(126)
heading(3, 12, "e", "Cost thresholds at N = 60")
a = axis(35, 24, 201, 74)
n = 60
m = np.arange(2, n + 1)
lo = (1 - 2 / m) * 0.7 / n
hi = (1 - 2 / m) * 0.91 * (n + 1) / (6 * n)
a.fill_between(m, 0, lo, color=BLUE)
a.fill_between(m, lo, hi, color=MINT)
a.fill_between(m, hi, 0.17, color=PEACH)
a.plot(m, lo, color=C, label="Reproduction")
a.plot(m, hi, color=D, label="Fixation")
a.axhline(0.05, color=K, ls=":", lw=1)
np.testing.assert_allclose(
    np.column_stack([lo, hi]), np.loadtxt("cutoffs.csv", skiprows=1, delimiter=",")[:, 1:3], atol=1e-12
)
mlog(a, 60)
a.set_xlim(2, 60)
note(a, 10, 0.082, "Fixation only", G)
note(a, 3, 0.139, "Neither", D)
note(a, 25, 0.064, "c = 0.05", K, 6.6)
a.set(ylim=(0, 0.165), yticks=[0, 0.05, 0.1, 0.15], xlabel="Competitors, m", ylabel="Cost, c")
heading(251, 12, "f", "One mutant across population sizes")
a = axis(286, 24, 211, 74)
s = read("size_map")
z = np.full((58, 59), np.nan)
z[(s["N"] - 3).astype(int), (s["m"] - 2).astype(int)] = classify(s["local"] - 0.05, s["fix"] - 0.05)
signgrid(a, np.arange(1.5, 61), np.arange(2.5, 61), z)
a.set(yscale="log", ylabel="Population size, N", yticks=[3, 6, 11, 20, 40, 60])
a.set_yticks([3, 6, 11, 20, 40, 60], [3, 6, 11, 20, 40, 60])
a.minorticks_off()
note(a, 8, 29, "Fixation only")
note(a, 1.96, 22, "Neither", "white", 6.5, rotation=90)
note(a, 26, 9, "m > N", fs=7)
a.axhline(11.5, color=K, ls=":", lw=0.75)
for N, m0 in [(7, 4), (10, 7)]:
    a.scatter(m0, N, marker="x", color="white", s=9, lw=0.8)

row("FigS3e-f")
canvas(145)
for x, key, start, label in [
    (3, "c", 0.5, "Lower C–C covariance"),
    (258, "d", 0.3, "Higher D–D covariance"),
]:
    heading(x, 14, key, label)
    a = axis(x + 31, 29, 206, 74)
    z = path[path["A0"] == start]
    v = z["direct"].reshape(3, 5) * 1000
    np.testing.assert_allclose(z["integral"], z["direct"], atol=1e-12, rtol=0)
    a.pcolormesh(
        np.arange(6) + 0.5, np.arange(4) + 1.5, v, cmap=cold, vmin=0, vmax=5.5, edgecolors="white", lw=0.7
    )
    for (j, i), u in np.ndenumerate(v):
        note(a, i + 1, j + 2, "0" if u == 0 else f"{u:.2f}", "white" if u > 2.8 else K, 6.6)
    a.set(
        xticks=range(1, 6),
        yticks=[2, 3, 4],
        ylim=(4.5, 1.5),
        xlabel="Cooperator count, i",
        ylabel="Competitors, m",
    )
    a.tick_params(length=0)
note(a, -0.115, -0.48, "Change in C reproduction probability (×10$^{-3}$)", fs=6.8, transform=a.transAxes)

row("FigS4c-d")
canvas(121)
u, lo, hi = np.loadtxt("branches.csv", delimiter=",", skiprows=1).T
heading(3, 12, "e", "Equilibria and direction of growth")
a = axis(50, 28, 180, 64)
for m, y in [(3, 3), (6, 2), (24, 1)]:
    pts = [0, 1] if m == 3 else [0, lo[m - 5], hi[m - 5], 1]
    for j, (l, r0) in enumerate(zip(pts, pts[1:])):
        good = j == 1
        a.plot([l, r0], [y, y], color=G if good else D, lw=0.85)
        mid = (l + r0) / 2
        arrow(
            a,
            mid - 0.029 if good else mid + 0.029,
            y,
            mid + 0.029 if good else mid - 0.029,
            y,
            G if good else D,
        )
    for j, t in enumerate(pts):
        a.scatter(t, y, ec=K, fc=K if j % 2 == 0 else "white", s=19, zorder=4, clip_on=False)
        if 0 < t < 1:
            note(a, t, y + 0.39, f"{t:.3f}", fs=6.3)
a.set(
    xlim=(0, 1),
    ylim=(0.72, 3.4),
    yticks=[1, 2, 3],
    xticks=[0, 0.25, 0.5, 0.75, 1],
    xlabel="Cooperator frequency, x",
)
a.set_yticklabels(["m = 24", "m = 6", "m = 3"])
a.spines["left"].set_visible(False)
a.tick_params(axis="y", length=0, pad=6)
heading(251, 12, "f", "Width of the growth interval")
a = axis(287, 28, 160, 64)
eta = np.linspace(0.5, 1, 201)
strength = eta[:, None] * alpha
width = np.sqrt(np.maximum(0, 1 - 0.5984 / np.maximum(strength, 0.5984))) / 1.36
data("growth_width", "m,eta,width", np.tile(M, len(eta)), np.repeat(eta, len(M)), width.ravel())
np.testing.assert_allclose(width[-1, 3:], hi - lo)
im = a.pcolormesh(
    np.arange(1.5, 33),
    np.linspace(0.49875, 1.00125, len(eta) + 1),
    width,
    cmap=cold,
    vmin=0,
    vmax=0.45,
    edgecolors="face",
    lw=0.08,
)
crit = 0.5984 / alpha[3:]
a.step(u, crit, where="mid", lw=0.95, color=K)
data("onset", "m,critical_eta", u, crit)
a.set(
    xlabel="Competitors, m",
    ylabel=r"Exposure, $\eta$",
    xticks=[2, 5, 12, 18, 24, 32],
    yticks=[0.5, 0.75, 1],
)
note(a, 12, 0.59, "No growth", D, 6.6)
bar = fig.colorbar(im, cax=axis(454, 28, 6, 64), ticks=[0, 0.2, 0.4])
bar.outline.set_visible(False)
bar.solids.set_rasterized(False)
bar.solids.set_edgecolor("face")
bar.solids.set_linewidth(0.09)
bar.ax.tick_params(length=2)
bar.set_label("Width")

row("FigS5e-f")
canvas(251)
heading(3, 13, "c", "Fixation across population sizes")
pop = read("population")
a = axis(37, 33, 337, 88)
a.set_facecolor("white")
intervals = []
for N in range(72, 121):
    z = pop[pop["N"] == N]
    good = z["m"][z["refined_Nphi"] > 1]
    groups = [g for g in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1) if len(g)]
    assert (len(groups) == 2) == (92 <= N <= 99)
    for g in groups:
        intervals.append([N, g[0], g[-1]])
    if 89 <= N <= 102:
        a.barh(N, N - 1, left=1.5, color=PEACH, height=0.78)
        for g in groups:
            a.barh(N, len(g), left=min(g) - 0.5, color=G if N != 96 else K, height=0.78)
data("fixation_ranges", "N,start,end", *zip(*intervals))
a.set(
    xlim=(1, 103),
    ylim=(88.3, 102.7),
    xticks=[4, 20, 40, 60, 80, 100],
    yticks=[89, 92, 96, 99, 102],
    ylabel="Population size, N",
    xlabel="Competitors, m",
)
note(a, 28, 96, "Gap", K, 6.2)
note(a, 53, 103.8, "Above neutral", G, 6.6)
b = axis(416, 34, 78, 75)
map5 = np.full((49, 119), np.nan)
map5[(pop["N"] - 72).astype(int), (pop["m"] - 2).astype(int)] = pop["refined_Nphi"] > 1
b.pcolormesh(
    np.arange(1.5, 121),
    np.arange(71.5, 121),
    map5,
    cmap=ListedColormap([PEACH, G]),
    edgecolors="face",
    lw=0.08,
)
b.add_patch(Rectangle((1.5, 88.5), 101, 14, ec=K, lw=0.8, fc="none"))
b.set(xticks=[2, 120], yticks=[72, 120])
b.tick_params(labelsize=6.4)
note(b, 62, 128, "All N", fs=6.6)
note(b, 60, 54, "m", fs=6.6)
heading(3, 161, "d", "Total sensitivity to sharing")
a = axis(37, 176, 183, 47)
a.fill_between(profile["m"], 0, tot, color=BLUE)
a.plot(profile["m"], tot, color=C, lw=1)
a.set(
    xlim=(2.5, 96.5),
    xticks=[3, 24, 48, 72, 96],
    xlabel="Competitors, m",
    ylabel=r"$-\partial_\kappa(N\phi_1)$",
)
heading(242, 161, "e", "Gains and losses in relative fixation")
a = axis(280, 176, 213, 47)
for j, (u, d) in enumerate(zip(positive, negative)):
    a.barh(j, d, color=D, height=0.58)
    a.barh(j, u, color=G, height=0.58)
a.axvline(0, color=K, lw=0.7)
a.set(xlim=(-0.68, 0.68), ylim=(2.5, -0.5), yticks=range(3), xticks=[-0.6, -0.3, 0, 0.3, 0.6])
a.set_yticklabels(labels)
a.set_xlabel("Contribution to relative fixation")
row("FigS6c-e")
