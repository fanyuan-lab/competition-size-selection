"""Figure 3. Exact reversals under matched discrete laws."""

import csv
from fractions import Fraction as F
from functools import lru_cache
from math import comb, log
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import (
    GRAY,
    INK,
    PAL,
    SEA,
    WHITE,
    C,
    D,
    W,
    arrow,
    blob,
    disc,
    line,
    person,
    poly,
    rect,
    sign_color,
    txt,
)

H = 444.0
PANELS = {
    "a": (0, 0, W, 117),
    "b": (0, 122, 257, 277),
    "c": (262, 122, W, 277),
    "d": (0, 282, 257, H),
    "e": (262, 282, W, H),
}
PANEL_NAMES = {
    "a": "Identical pairs, different triples",
    "b": "Two reversals in environment A",
    "c": "Adding one competitor in A",
    "d": "Where cooperation is favoured in A",
    "e": "When all 12 compete",
}

# The three-state example, Supplementary Note 4
# Each state is chosen with equal probability. Given it, the high-weight
# draws of distinct individuals are independent. Numerators are in twentieths.
N, I = 12, 6
M = tuple(range(2, N + 1))
STATES = {"A": ((2, 3), (12, 8), (16, 19))}
STATES["B"] = tuple((20 - p, 20 - q) for p, q in STATES["A"])
COST = F(99, 100)  # C weight multiplier at beta=1
RATIO = 21  # high/low weight ratio at sigma=1
BETA = np.linspace(0.0, 1.0, 1001)
GROUPS = ("C", "D", "CC", "CD", "DD", "CCD")


def joint(env, group, bits=None):
    """Probability of a binary response vector on distinct individuals."""
    bits = (1,) * len(group) if bits is None else bits
    total = 0
    for p, q in STATES[env]:
        term = 1
        for k, b in zip(group, bits):
            rate = p if k == "C" else q
            term *= rate if b else 20 - rate
        total += term
    return F(total, 3 * 20 ** len(group))


@lru_cache(None)
def atoms(env, m):
    """Exact distribution of (n C, r high C, s high D) in a contest."""
    out = []
    for n in range(max(0, m - (N - I)), min(m, I) + 1):
        k = m - n
        # Count samples with n cooperators before assigning high weights within each type.
        ways = comb(I, n) * comb(N - I, k)
        for r in range(n + 1):
            for s in range(k + 1):
                mass = sum(
                    p**r * (20 - p) ** (n - r) * q**s * (20 - q) ** (k - s) for p, q in STATES[env]
                )
                prob = F(ways * comb(n, r) * comb(k, s) * mass, comb(N, m) * 3 * 20**m)
                out.append((n, r, s, prob))
    if sum(t[-1] for t in out) != 1:
        raise ArithmeticError("Sample mass")
    return out


def exact(env, m):
    """Finite selection at beta=sigma=1. Compute bias and the change from
    size m-1 independently, by the unlike-pair deletion identity (Eq. 5).
    All weights are multiplied by 100 to keep them integral.
    """
    prob = F(0)
    delta = F(0)
    c0, d0 = COST.numerator, COST.denominator
    for n, r, s, mass in atoms(env, m):
        k = m - n
        wc = c0 * (n + (RATIO - 1) * r)
        wd = d0 * (k + (RATIO - 1) * s)
        tot = wc + wd
        prob += mass * F(wc, tot)
        for nc, a in [(r, c0 * RATIO), (n - r, c0)]:
            for nd, b in [(s, d0 * RATIO), (k - s, d0)]:
                if nc * nd:
                    delta += mass * F(nc * nd * a * b * (a - b), m * tot * (tot - a) * (tot - b))
    return prob - F(I, N), delta


def weak(env, m):
    """Unnormalized right derivative of P at 0 along sigma^2=beta."""

    def cov(g):
        return float(joint(env, g) - F(1, 4)) * log(RATIO) ** 2

    cc, cd, dd = map(cov, ("CC", "CD", "DD"))
    env_term = ((N - I - 1) * (dd - cd) - (I - 1) * (cc - cd)) / (N - 2)
    return (m - 1) / m * I * (N - I) / (N * (N - 1)) * (log(float(COST)) + (m - 2) / m * env_term)


@lru_cache(None)
def atom_arrays(env, m):
    return np.array([(n, r, s, float(w)) for n, r, s, w in atoms(env, m)], float).T


def bias(env, m, beta):
    """Numerical evaluation on the SI ray, with beta between 0 and 1.
    At beta=0 all weights are 1, so the exact bias vanishes.
    Subtract the sample's neutral C fraction before averaging.
    """
    b = np.asarray(beta, dtype=float)
    n, r, s, w = atom_arrays(env, m)
    # Compute changes from unit weight directly to preserve precision near neutrality.
    f = np.expm1(b[..., None] * log(float(COST)))
    t = np.expm1(np.sqrt(b[..., None]) * log(RATIO))
    inc_c = f * n + (1 + f) * r * t
    inc_d = s * t
    return np.sum(w * ((m - n) * inc_c - n * inc_d) / (m * (m + inc_c + inc_d)), axis=-1)


def crossing(env, m, lo, hi):
    f0 = bias(env, m, lo)
    if f0 * bias(env, m, hi) >= 0:
        raise ArithmeticError("Unbracketed sign change")
    for _ in range(42):
        mid = (lo + hi) * 0.5
        if bias(env, m, mid) * f0 > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def calculate():
    # All 12 binary pair probabilities, not just the three HH entries.
    for pair in ("CC", "CD", "DD"):
        for v in ((0, 0), (0, 1), (1, 0), (1, 1)):
            assert joint("A", pair, v) == joint("B", pair, v)
    for env in STATES:
        assert joint(env, "C") == joint(env, "D") == F(1, 2)
    assert joint("B", "CCD") - joint("A", "CCD") == F(11, 1000)
    exact_values = {}
    scans = {}
    slopes = {}
    roots = {}
    worst = 0.0
    for env in STATES:
        previous = F(0)
        for m in M:
            p, d = exact(env, m)
            if d != p - previous:
                raise ArithmeticError("Deletion identity failed")
            previous = p
            exact_values[env, m] = (p, d)
            slope = weak(env, m)
            slopes[env, m] = slope
            y = bias(env, m, BETA)
            scans[env, m] = y
            worst = max(worst, abs(y[-1] - float(p)))
            assert y[0] == 0 and y[1] * slope > 0
            flips = np.flatnonzero(y[:-1] * y[1:] < 0)
            if len(flips) > 1:
                raise ArithmeticError("Multiple grid crossings, change panel d")
            if flips.size:
                i = int(flips[0])
                roots[env, m] = crossing(env, m, BETA[i], BETA[i + 1])
    assert all(slopes["A", m] == slopes["B", m] for m in M)
    assert {m for m in M if exact_values["A", m][0] > 0} == {3, 4, 5, 6}
    assert {m for m in M if exact_values["B", m][0] > 0} == set(range(3, 13))
    assert {m for m in M if exact_values["A", m][1] > 0} == {3, 4}
    assert set(roots) == {("A", m) for m in range(7, 13)}
    assert worst < 1.0e-13
    info = dict(
        equal_binary_pair_entries=12,
        exact_deletion_identities=22,
        max_finite_vs_rational=float(worst),
        grid_points=len(BETA),
        max_zero_residual=max(abs(float(bias(k, m, r))) for (k, m), r in roots.items()),
    )
    return exact_values, scans, slopes, roots, info


EXACT, SCAN, SLOPES, ROOTS, CHECKS = calculate()


def pp(env, m, delta=False):
    """Percentage points, not relative percentages."""
    return float(EXACT[env, m][int(delta)] * 100)


# Drawing primitives, coordinates in typographic points
def start(letter):
    global ax
    ax = fig.add_axes([0, 0, 1, 1], label=letter, frameon=False)
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.set_axis_off()
    ax.set_gid("panel-" + letter)
    x0, y0 = PANELS[letter][:2]
    label = txt(x0 + 4, y0 + 8.3, letter, 10.6, ha="left", weight="bold")
    label.set_gid("letter-" + letter)
    txt(x0 + 20, y0 + 8.7, PANEL_NAMES[letter], 8.65, ha="left", weight="bold")


# a. Compare the same individuals across two environments
def motif(x, y, group):
    if len(group) == 2:
        pts = [(-8, 0), (8, 0)]
        hull = [
            (-18, 0),
            (-13, -8),
            (-7, -9),
            (0, -7.6),
            (7, -9),
            (13, -8),
            (18, 0),
            (13, 8),
            (7, 9),
            (0, 7.6),
            (-7, 9),
            (-13, 8),
        ]
    else:
        pts = [(-9, 4.5), (9, 4.5), (0, -7.3)]
        hull = [
            (-18, 4),
            (-13, -4),
            (-8, -10),
            (0, -15),
            (8, -10),
            (13, -4),
            (18, 4),
            (14, 12),
            (8, 13),
            (0, 11.6),
            (-8, 13),
            (-14, 12),
        ]
    blob(np.asarray(hull) + [x, y], SEA, 1)
    for (dx, dy), k in zip(pts, group):
        person(x + dx, y + dy, k, 5.65)


def paired_environments():
    start("a")
    for pos, k, title in [(189, "C", "Cooperator (C)"), (272, "D", "Defector (D)")]:
        person(pos, 8.6, k, 4.1, False)
        txt(pos + 8.1, 8.8, title, 7.65, ha="left")
    txt(363, 8.8, r"$\Pr(H)=1/2$", 8.95, ha="left")
    txt(511, 8.8, r"$N=12,\quad i=6$", 9.15, ha="right")
    txt(111.5, 26.8, "High-weight probabilities in three equally likely states", 8.1)
    txt(381, 26.8, "Probability that all draw high weights", 8.1)
    xs = (56, 121, 186)
    for r, x in enumerate(xs):
        txt(x, 46, "State " + str(r + 1), 7.8, GRAY)
    for q, (env, y) in enumerate(zip(STATES, (70, 101))):
        txt(10, y, env, 8.7, weight="bold")
        for x, ps in zip(xs, STATES[env]):
            l = x - 26
            for a, (pr, col) in enumerate(zip(ps, (C, D))):
                yc = y - 4 if a == 0 else y + 4
                rect(l, yc - 2.55, 32, 5.1, PAL["area"], 1)
                rect(l, yc - 2.55, 32 * pr / 20, 5.1, col)
                txt(l + 36, yc, f"{pr / 20:.2f}", 7.15, ha="left")
    arrow((225, 83.5), (250, 83.5), INK, 0.85, 5.4, 4.3)
    for x, group in zip((285, 347, 409, 480), ("CC", "CD", "DD", "CCD")):
        motif(x, 47, group)
        for y, law in [(70, "A"), (101, "B")]:
            prob = 100 * float(joint(law, group))
            txt(x, y, f"{prob:.2f}%", 8.25, weight="bold" if len(group) > 2 else "normal")
        txt(x, 85.6, r"$\ne$" if len(group) > 2 else "=", 9.45, GRAY)


# Matched plot typography
def axes_ink(left, right, top, bottom, Y, yticks, yname, xticks, xname, xmid=None):
    line([(left, top), (left, bottom), (right, bottom)], INK, 0.66)
    for tick in yticks:
        line([(left - 2.65, Y(tick)), (left, Y(tick))], INK, 0.62)
        txt(left - 5.2, Y(tick), f"{tick:g}".replace("-", "−"), 7.25, ha="right")
    txt((9 if left < 100 else 271), (top + bottom) / 2, yname, 8.05, rot=90)
    for x, value in xticks:
        line([(x, bottom), (x, bottom + 2.65)], INK, 0.62)
        txt(x, bottom + 8.35, str(value), 7.35)
    txt((left + right) / 2 if xmid is None else xmid, bottom + 20.6, xname, 8.2)


def signed_path(X, Y, xv, values):
    """Split the line at zero and use one shade polygon per run.
    Segments between adjacent integer sizes are visual guides only.
    """

    def render(run, sgn):
        pts = [(X(m), Y(v)) for m, v in run]
        poly(
            [(pts[0][0], Y(0)), *pts, (pts[-1][0], Y(0))],
            PAL["blueTint" if sgn > 0 else "redTint"],
            z=0.9,
        )
        line(pts, sign_color(sgn), 1.32, z=3)

    run = [(xv[0], values[0])]
    for x0, x1, v0, v1 in zip(xv, xv[1:], values, values[1:]):
        if v0 * v1 < 0:
            pivot = (x0 + (x1 - x0) * v0 / (v0 - v1), 0)
            render(run + [pivot], v0)
            run = [pivot]
        run.append((x1, v1))
    render(run, values[-1])


# b. Bias relative to the neutral share
def reversals():
    start("b")
    txt(248, 130.8, r"$\beta=\sigma=1$", 9.0, ha="right")
    left, right, top, bottom = 35, 246, 151, 249
    X = lambda m: left + 9 + (m - 2) * (right - left - 18) / 10
    Y = lambda p: bottom - (p + 0.51) * (bottom - top) / 0.80
    axes_ink(
        left,
        right,
        top,
        bottom,
        Y,
        [-0.4, -0.2, 0, 0.2],
        "Reproduction bias (pp)",
        [(X(m), m) for m in M],
        "Number of competitors, $m$",
    )
    line([(left, Y(0)), (right, Y(0))], PAL["line"], 0.7, dash=(2.4, 2))
    vals = [pp("A", m) for m in M]
    signed_path(X, Y, M, vals)
    for m, v in zip(M, vals):
        disc(X(m), Y(v), 2.68, sign_color(v), WHITE, 0.52, z=5)
    txt(X(4), Y(pp("A", 4)) - 9, f"{pp('A', 4):+.3f}", 8.35, C, weight="bold")
    txt(X(11.38), Y(-0.31), f"{pp('A', 12):.3f}".replace("-", "−"), 8.35, D, weight="bold")
    line([(X(11.76), Y(-0.36)), (X(12), Y(-0.415))], D, 0.65)
    txt(184, 157, r"$P_m-1/2$", 9.6, GRAY, ha="left")


# c. The effect of increasing the contest size by one
def increments():
    start("c")
    txt(511, 130.8, r"$\beta=\sigma=1$", 9.0, ha="right")
    left, right, top, bottom = 297, 510, 165, 249
    X = lambda m: left + (m - 3 + 0.5) * (right - left) / 10
    Y = lambda d: bottom - (d + 0.143) * (bottom - top) / 0.414
    axes_ink(
        left,
        right,
        top,
        bottom,
        Y,
        [-0.1, 0, 0.1, 0.2],
        "Change in bias (pp)",
        [(X(m), m) for m in M[1:]],
        "New contest size, $m$",
    )
    line([(left, Y(0)), (right, Y(0))], PAL["line"], 0.64)
    txt(left - 5, 151, "Favoured", 7.25, GRAY, ha="right")
    # The cooperator share declines while remaining above one half.
    from matplotlib.patches import FancyBboxPatch

    marked = [m for m in M[1:] if pp("A", m) > 0 and pp("A", m, True) < 0]
    assert marked == [5, 6]
    l, r = X(marked[0]) - 10, X(marked[-1]) + 10
    box = FancyBboxPatch(
        (l, 141.8),
        r - l,
        103.0,
        boxstyle="round,pad=0,rounding_size=6",
        facecolor=PAL["area"],
        edgecolor=PAL["line"],
        linestyle=(0, (2.0, 2.2)),
        lw=0.62,
        zorder=0.35,
    )
    ax.add_patch(box)
    for m in M[1:]:
        v = pp("A", m, True)
        x = X(m)
        person(x, 151, "C" if pp("A", m) > 0 else "D", 5.7)
        rect(x - 5.1, min(Y(v), Y(0)), 10.2, abs(Y(v) - Y(0)), GRAY, 2)
    txt(447, 177, r"$P_m-P_{m-1}$", 9.55, GRAY)


# d. Binary sign map with one column per integer contest size
def strength():
    start("d")
    txt(248, 290.7, r"$\sigma^2=\beta$", 9.15, ha="right")
    left, right, top, bottom = 35, 246, 311, 416
    width = (right - left) / len(M)
    X = lambda m: left + (m - 1.5) * width
    Y = lambda b: bottom - (bottom - top) * b
    for m in M:
        split = ROOTS.get(("A", m), float(SLOPES["A", m] > 0))
        u, v = X(m) - width / 2, X(m) + width / 2
        if split > 0:
            rect(u, Y(split), width, bottom - Y(split), PAL["blueTint"], 0.6)
        if split < 1:
            rect(u, top, width, Y(split) - top, PAL["redTint"], 0.6)
        if m != 12:
            line([(v, top), (v, bottom)], WHITE, 0.72, z=1)
        if 0 < split < 1:
            line([(u, Y(split)), (v, Y(split))], GRAY, 0.75)
            disc(X(m), Y(split), 1.65, WHITE, GRAY, 0.7, z=4)
    axes_ink(
        left,
        right,
        top,
        bottom,
        Y,
        [0, 0.25, 0.5, 0.75, 1],
        r"Selection strength, $\beta$",
        [(X(m), m) for m in M],
        "Number of competitors, $m$",
    )
    for m in range(7, 13):
        hi = ROOTS.get(("A", m - 1), 1.0)
        line([(X(m) - width / 2, Y(hi)), (X(m) - width / 2, Y(ROOTS["A", m]))], GRAY, 0.65)
    for m, b, k in [(2, 0.55, "D"), (5, 0.37, "C"), (10, 0.785, "D")]:
        person(X(m), Y(b), k, 6.3)
    line([(X(2.5), top), (X(2.5), bottom)], GRAY, 0.63)
    x, y = X(N), Y(ROOTS["A", N])
    txt(x - 22, y + 17, r"$\beta^*$", 9.4)
    arrow((x - 13.8, y + 11.2), (x - 2.3, y + 2.3), GRAY, 0.6, 3.7, 3.0)


# e. At m=N, compare the two exact finite-strength response curves
def full_contest():
    start("e")
    txt(511, 290.7, r"$m=N=12,\quad \sigma^2=\beta$", 9.05, ha="right")
    left, right, top, bottom = 297, 465, 311, 416
    X = lambda b: left + b * (right - left)
    Y = lambda p: bottom - (p + 0.65) * (bottom - top) / 3.96
    axes_ink(
        left,
        right,
        top,
        bottom,
        Y,
        [0, 1, 2, 3],
        "Reproduction bias (pp)",
        [(X(v), f"{v:g}") for v in (0, 0.25, 0.5, 0.75, 1)],
        r"Selection strength, $\beta$",
    )
    line([(left, Y(0)), (right, Y(0))], PAL["line"], 0.61, dash=(2.4, 2))
    weak_end = SLOPES["A", N] * 100
    line([(left, Y(0)), (right, Y(weak_end))], GRAY, 0.9, dash=(3.2, 2))
    for k in ("B", "A"):
        ys = SCAN[k, N] * 100
        bs = BETA[::4]
        vals = ys[::4]
        if k == "B":
            line([(X(v), Y(p)) for v, p in zip(bs, vals)], C, 1.23, z=3)
        else:
            z = ROOTS["A", N]
            for mask, col, pre in [(bs < z, C, False), (bs > z, D, True)]:
                pts = [(X(v), Y(p)) for v, p in zip(bs[mask], vals[mask])]
                pts.insert(0 if pre else len(pts), (X(z), Y(0)))
                line(pts, col, 1.22, z=3)
        for j in (250, 500, 750, 1000):
            x, y = X(BETA[j]), Y(ys[j])
            col = sign_color(ys[j])
            if k == "A":
                disc(x, y, 2.32, col, WHITE, 0.5, z=5)
            else:
                r = 2.6
                poly([(x - r, y), (x, y - r), (x + r, y), (x, y + r)], WHITE, col, 0.9, z=5)
        v = ys[-1]
        txt(right + 6, Y(v), k, 8.45, sign_color(v), ha="left", weight="bold")
        txt(513, Y(v), f"{v:+.3f}".replace("-", "−"), 8.15, sign_color(v), ha="right", weight="bold")
    txt(right + 5, Y(weak_end), "First order", 7.45, GRAY, ha="left")
    txt(right + 5, Y(weak_end) + 10, "$A=B$", 8.4, GRAY, ha="left")
    x0 = X(ROOTS["A", N])
    disc(x0, Y(0), 2.08, WHITE, GRAY, 0.78, z=6)
    txt(X(0.568), Y(0.615), rf"$\beta^*\simeq {ROOTS['A', N]:.3f}$", 8.55)
    arrow((X(0.455), Y(0.39)), (x0 + 2.9, Y(0) - 2.3), GRAY, 0.6, 3.7, 2.9)
    disc(X(0), Y(0), 1.9, INK, WHITE, 0.4, z=5)


def compose():
    global fig
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    paired_environments()
    reversals()
    increments()
    strength()
    full_contest()


def write_data(folder):
    """Tables contain probability units and separate percentage-point fields."""
    with (folder / "Fig3_states.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["environment", "state", "state_probability", "Pr_H_C", "Pr_H_D"])
        for env, row in STATES.items():
            for idx, (p, q) in enumerate(row, 1):
                w.writerow([env, idx, 1 / 3, p / 20, q / 20])
    with (folder / "Fig3_joint.csv").open("w", newline="", encoding="utf-8") as fh:
        from itertools import product

        w = csv.writer(fh)
        w.writerow(["environment", "strategies", "draws", "probability", "exact_fraction"])
        for env in STATES:
            for group in GROUPS:
                for bits in product((0, 1), repeat=len(group)):
                    result = joint(env, group, bits)
                    w.writerow([env, group, "".join("LH"[b] for b in bits), float(result), str(result)])
    with (folder / "Fig3_finite.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "environment",
                "N",
                "cooperators",
                "m",
                "P_m",
                "bias",
                "bias_pp",
                "increment_from_previous_size",
                "increment_pp",
                "favoured",
                "P_fraction",
                "bias_fraction",
                "increment_fraction",
                "slope_at_zero",
            ]
        )
        for (env, m), (p, d) in EXACT.items():
            pm = p + F(I, N)
            w.writerow(
                [
                    env,
                    N,
                    I,
                    m,
                    float(pm),
                    float(p),
                    pp(env, m),
                    float(d),
                    pp(env, m, True),
                    "C" if p > 0 else "D" if p < 0 else "tie",
                    str(pm),
                    str(p),
                    str(d),
                    SLOPES[env, m],
                ]
            )
    with (folder / "Fig3_strength.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["m", "beta", "sigma", "bias_A_pp", "bias_B_pp", "common_first_order_pp"])
        for m in M:
            for b, pa, pb in zip(BETA, SCAN["A", m], SCAN["B", m]):
                w.writerow(
                    [
                        m,
                        round(float(b), 6),
                        float(np.sqrt(b)),
                        100 * pa,
                        100 * pb,
                        100 * SLOPES["A", m] * b,
                    ]
                )
    with (folder / "Fig3_crossings.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "environment",
                "m",
                "beta_zero",
                "sigma_zero",
                "bias_at_zero",
                "bias_beta_minus_1e-5",
                "bias_beta_plus_1e-5",
            ]
        )
        for (env, m), b in ROOTS.items():
            w.writerow(
                [env, m, b, np.sqrt(b), bias(env, m, b), bias(env, m, b - 1e-5), bias(env, m, b + 1e-5)]
            )


if __name__ == "__main__":
    folder = Path.cwd()
    compose()
    fig.savefig(folder.parents[1] / "figures" / "Fig3.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    write_data(folder)
