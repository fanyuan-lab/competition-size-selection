"""Figure 5. Contributions to fixation and critical costs."""

import csv
from fractions import Fraction as F
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import GRAY, INK, PAL, WHITE, C, D, W, disc, line, poly, rect, txt
from matplotlib.patches import Wedge

H = 190.0
PANELS = {"a": (0, 0, 169.5, H), "b": (171, 0, 341.5, H), "c": (343, 0, W, H)}
PANEL_NAMES = {
    "a": "How each count contributes to fixation",
    "b": "Cost thresholds for reproduction and fixation",
    "c": "Initial reproduction and eventual fixation across populations",
}


# Fixed finite population, uniform replacement, q = x.
# Parameters follow the example on Fig. 5 and Supplementary Note 5.
N, M = 6, 3
MAX_PLOTTED_N = 14
COST = F(1, 20)
KAPPA = F(3, 10)
OMEGA = F(1)
U = 1 - OMEGA * KAPPA
S0 = 1 + KAPPA**2 - 2 * OMEGA * KAPPA


def alpha(m):
    return F(m - 2, m)


def speed(m):
    return F(m - 1, m)


def cutoffs(n, m):
    """Equation (9). chi*v*eta=1. First value is for reproduction."""
    return alpha(m) * U / n, alpha(m) * (1 - KAPPA**2) * (n + 1) / (6 * n)


def slopes(n, m):
    """Unnormalised beta derivatives from a single cooperator."""
    rep, fix = cutoffs(n, m)
    return speed(m) * (rep - COST) / n, speed(m) * (fix - COST) / 2


def sign(x):
    return int(x > 0) - int(x < 0)


def signs(n, m):
    return tuple(sign(x - COST) for x in cutoffs(n, m))


def components(n, m):
    """Decompose phi_dot(1) into contributions from population counts.
    Neutral visits V0(1,i)=N/i include visits that do not change the count.
    Terms are ordered by count, not by the time at which a state is visited.
    """
    total = F(0)
    values = []
    for i in range(1, n):
        x = F(i, n)
        # An unlike pair leaves i-1 cooperators among the n-2 possible third competitors.
        b = x * (U - S0 * F(i - 1, n - 2))
        g = alpha(m) * b - COST
        dP = speed(m) * F(i * (n - i), n * (n - 1)) * g
        visits = F(n, i)
        # Divide by population size to convert a change in count to a change in frequency.
        contribution = visits * dP / n
        total += contribution
        values.append(
            dict(i=i, B=b, G=g, visits=visits, P_dot=dP, contribution=contribution, cumulative=total)
        )
    if values[0]["contribution"] != slopes(n, m)[0] or total != slopes(n, m)[1]:
        raise ArithmeticError("The decomposition does not agree with the two cost thresholds.")
    return values


PARTS = components(N, M)
SIZES = [(n, m) for n in range(3, 61) for m in range(2, n + 1)]


def check_data():
    info = dict(
        P_dot=float(slopes(N, M)[0]),
        phi_dot=float(slopes(N, M)[1]),
        c_rep=float(cutoffs(N, M)[0]),
        c_fix=float(cutoffs(N, M)[1]),
        first_two_sum=float(PARTS[1]["cumulative"]),
        last_N_with_both=max(n for n, m in SIZES if signs(n, m) == (1, 1)),
        ties=[(n, m) for n, m in SIZES if 0 in signs(n, m)],
    )
    assert info["ties"] == [(7, 4), (10, 7)] and info["last_N_with_both"] == 11
    assert info["P_dot"] < 0 < info["first_two_sum"] < info["phi_dot"]
    assert all(signs(n, m) == (-1, 1) for n, m in SIZES if m >= 3 and n >= 12)
    assert all(signs(n, 2) == (-1, -1) for n in range(3, 61))
    return info


CHECKS = check_data()


# Drawing primitives, coordinates in typographic points
def start(letter):
    global ax
    ax = fig.add_axes([0, 0, 1, 1], label=letter, frameon=False)
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()
    ax.set_gid("panel-" + letter)
    x0, y0 = PANELS[letter][:2]
    label = txt(x0 + 3, y0 + 7.4, letter, 10.6, ha="left", weight="bold")
    label.set_gid("letter-" + letter)


# Figure geometry
def outcome(x, y, syms, r=3.1, ring=False):
    # Left and right halves give one-step reproduction and eventual fixation.
    col = {-1: D, 1: C, 0: WHITE}
    if ring:
        disc(x, y, r + 1.8, WHITE, INK, 0.85, z=3.7)
    if syms[0] == syms[1]:
        disc(x, y, r, col[syms[0]], z=4)
    else:
        for s, begin in zip(syms, (90, -90)):
            ax.add_patch(
                Wedge((x, y), r, begin, begin + 180, edgecolor="none", facecolor=col[s], zorder=4)
            )
        if syms[0] == 0:
            disc(x, y, r, "none", GRAY, 0.6, z=5)
        line([(x, y - r), (x, y + r)], WHITE, 0.38, z=5)


def group(x, y, count, r=2.03, pitch=5.35):
    # Each group has N individuals. The order is for counting only.
    for j in range(6):
        px = x + (j // 2 - 1) * pitch
        py = y + (j % 2 - 0.5) * pitch
        disc(px, py, r, C if j < count else D)


def waterfall():
    start("a")
    L, R = 30.0, 168.0
    top, bot = 14.0, 156.0

    def X(i):
        return L + (R - L) * (i - 0.34) / 5.78

    def Y(z):
        return top + (3.75 - z) / (3.75 + 1.98) * (bot - top)

    step = (R - L) / 5.78
    width = step * 0.59
    line([(L, top), (L, bot), (R, bot)], INK, 0.66)
    for tick in range(-1, 4):
        y = Y(tick)
        line([(L - 2.7, y), (L, y)], INK, 0.64)
        txt(L - 5.7, y, str(tick).replace("-", "−"), 7.55, ha="right")
    txt(8.5, (top + bot) / 2, r"Cumulative effect on fixation ($\times 10^{-3}$)", 8.15, rot=90)
    line([(L, Y(0)), (R, Y(0))], PAL["line"], 0.68, (1.7, 1.9), z=2)
    prev = 0.0
    for v in PARTS:
        i = v["i"]
        x = X(i)
        s = 1000 * float(v["cumulative"])
        y0, y1 = Y(prev), Y(s)
        if i > 1:
            line([(x - step + width / 2, y0), (x - width / 2, y0)], GRAY, 0.65, z=3)
        rect(x - width / 2, min(y0, y1), width, abs(y1 - y0), D if s < prev else C, z=4)
        line([(x, bot), (x, bot + 2.4)], INK, 0.62)
        group(x, bot + 9.2, i)
        prev = s
    txt((X(1) + X(5)) / 2, bot + 24.0, r"Number of cooperators, $i$", 8.3)
    txt(
        X(1),
        Y(1000 * float(PARTS[0]["cumulative"])) + 8.5,
        f"{1000 * float(PARTS[0]['cumulative']):.2f}".replace("-", "−"),
        8.55,
        D,
        weight="bold",
    )
    txt(X(5) + 4.0, Y(prev) - 8.0, f"{prev:+.2f}", 8.55, C, weight="bold")
    ex = X(5) + width / 2
    line([(ex, Y(prev)), (R - 6, Y(prev)), (R - 6, Y(0)), (R - 10, Y(0))], C, 0.75, z=3)
    outcome(L + 8, top + 7, signs(N, M), 3.4, True)
    txt(L + 18, top + 7, r"$N=6,\ \ m=3$", 9.0, ha="left")
    txt((X(1) + X(2)) / 2 - 1.0, Y(1.03), "Initial\nreproduction", 8.0, D)
    line([(X(1) + 5, Y(0.64)), (X(1), Y(0.47)), (X(1), Y(0.09))], D, 0.6, z=3)
    txt(R - 11, Y(1.36), "Fixation", 8.05, C, ha="right")


def thresholds():
    start("b")
    L, R = 209.0, 335.0
    top, bot = 14.0, 156.0

    def X(m):
        return L + (m - 2) * (R - L) / 4.0

    def Y(c):
        return bot - (bot - top) * float(c) / 0.14

    xs = range(2, 7)
    low = [(X(m), Y(cutoffs(6, m)[0])) for m in xs]
    high = [(X(m), Y(cutoffs(6, m)[1])) for m in xs]
    # The smooth guides use alpha_m only to interpolate between permitted sizes.
    t = np.linspace(2, 6, 201)
    hi_curve = [(X(z), Y((1 - 2 / z) * float((1 - KAPPA**2) * (N + 1) / (6 * N)))) for z in t]
    lo_curve = [(X(z), Y((1 - 2 / z) * float(U / N))) for z in t]
    poly([(L, top), (R, top), *hi_curve[::-1]], PAL["redTint"], z=1)
    poly([*lo_curve, (R, bot)], PAL["blueTint"], z=1)
    line([(L, top), (L, bot), (R, bot)], INK, 0.66, z=2)
    line(hi_curve, INK, 0.92, z=3)
    line(lo_curve, INK, 0.85, (2, 1.8), z=3)
    for x, y in high:
        disc(x, y, 2.1, INK, WHITE, 0.42, z=5)
    for x, y in low[1:]:
        disc(x, y, 2.0, WHITE, INK, 0.81, z=5)
    for m in xs:
        x = X(m)
        line([(x, bot), (x, bot + 2.4)], INK, 0.62)
        txt(x, bot + 7.6, str(m), 7.55)
    for c in [0, 0.05, 0.10]:
        y = Y(c)
        line([(L - 2.7, y), (L, y)], INK, 0.64)
        txt(L - 5.7, y, "0" if c == 0 else f"{c:.2f}", 7.55, ha="right")
    for c in [0.025, 0.075, 0.125]:
        line([(L - 1.7, Y(c)), (L, Y(c))], INK, 0.59)
    txt(L - 28.5, (top + bot) / 2, r"Cost of cooperation, $c$", 8.15, rot=90)
    txt((L + R) / 2, bot + 24.0, r"Number of competitors, $m$", 8.3)
    line([(L, Y(COST)), (R, Y(COST))], GRAY, 0.62, (1.65, 2.1), z=3.1)
    for m in xs:
        x = X(m)
        disc(x, Y(COST), 5.60 if m == M else 3.46, WHITE, z=3.5)
        outcome(x, Y(COST), signs(N, m), 2.88, m == M)
    txt(X(2.57), Y(0.128), r"$N=6$", 8.65)
    txt(X(3.0), Y(0.097), "Neither", 8.1, D)
    txt(X(4.69), Y(0.026), "Both", 8.1, C)
    txt(X(5.0), Y(0.0875), "Fixation only", 7.95, rot=21.0)
    txt(X(5.58), Y(0.128), r"$c^*_{\mathrm{fix}}$", 9.7)
    txt(X(5.52), Y(0.0625), r"$c^*_{\mathrm{rep}}$", 9.7)


def population():
    start("c")
    L, R = 373.0, 513.0
    top, bot = 14.0, 156.0
    nmax = MAX_PLOTTED_N
    dx = (R - L) / (nmax - 2)
    dy = (bot - top) / (nmax - 1)

    def X(n):
        return L + (n - 2.5) * dx

    def Y(m):
        return bot - (m - 1.5) * dy

    rect(X(11.5), top, R - X(11.5), bot - top, PAL["area"], z=0)
    line([(X(11.5), top), (X(11.5), bot)], PAL["line"], 0.55, (1.6, 1.9))
    line([(L, top), (L, bot), (R, bot)], INK, 0.66)
    for n in range(3, nmax + 1):
        x = X(n)
        line([(x, bot), (x, bot + 2.7)], INK, 0.62)
        txt(x, bot + 8.0, str(n), 7.4)
        for m in range(2, n + 1):
            outcome(x, Y(m), signs(n, m), 2.97, (n, m) == (N, M))
    for m in [2, 3, 4, 6, 8, 10, 12, 14]:
        y = Y(m)
        line([(L - 2.7, y), (L, y)], INK, 0.62)
        txt(L - 5.4, y, str(m), 7.5, ha="right")
    txt(L - 23.0, (top + bot) / 2, r"Number of competitors, $m$", 8.5, rot=90)
    txt((L + R) / 2, bot + 24.0, r"Population size, $N$", 8.3)
    for k, (syms, label) in enumerate(
        [
            ((1, 1), "Both favoured"),
            ((-1, 1), "Fixation only"),
            ((0, 1), "Zero initial slope"),
            ((-1, -1), "Neither favoured"),
        ]
    ):
        y = top + 8.0 + k * 11.5
        outcome(L + 8, y, syms, 2.97)
        txt(L + 14.5, y, label, 7.63, ha="left")
    txt(X(9.84), top + 8, r"$c=0.05$", 8.9, GRAY)


def compose():
    global fig
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    waterfall()
    thresholds()
    population()


def write_data(folder):
    """Export count contributions and sign classifications including exact ties."""
    with (folder / "Fig5_contributions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "N",
                "m",
                "i",
                "V0",
                "gradient",
                "P_dot",
                "term",
                "cumulative",
                "term_exact",
                "cumulative_exact",
                "term_x1000",
                "cumulative_x1000",
            ]
        )
        for v in PARTS:
            w.writerow(
                [
                    N,
                    M,
                    v["i"],
                    float(v["visits"]),
                    float(v["G"]),
                    float(v["P_dot"]),
                    float(v["contribution"]),
                    float(v["cumulative"]),
                    str(v["contribution"]),
                    str(v["cumulative"]),
                    float(1000 * v["contribution"]),
                    float(1000 * v["cumulative"]),
                ]
            )
    with (folder / "Fig5_thresholds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "N",
                "m",
                "c",
                "c_rep",
                "c_fix",
                "P_dot",
                "phi_dot",
                "sign_rep",
                "sign_fix",
                "c_rep_exact",
                "c_fix_exact",
                "P_dot_exact",
                "phi_dot_exact",
                "plotted_b",
                "plotted_c",
            ]
        )
        for n, m in SIZES:
            r, f = cutoffs(n, m)
            p, h = slopes(n, m)
            w.writerow(
                [
                    n,
                    m,
                    float(COST),
                    float(r),
                    float(f),
                    float(p),
                    float(h),
                    *signs(n, m),
                    str(r),
                    str(f),
                    str(p),
                    str(h),
                    int(n == N),
                    int(n <= MAX_PLOTTED_N),
                ]
            )


if __name__ == "__main__":
    folder = Path.cwd()
    compose()
    fig.savefig(folder.parents[1] / "figures" / "Fig5.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    write_data(folder)
