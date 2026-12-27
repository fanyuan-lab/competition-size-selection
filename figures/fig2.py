"""Figure 2. Weak responses of reproduction and fixation."""

import csv
from math import comb, fsum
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
PANELS = {"a": (0, 0, W, 119), "b": (0, 124, 255, 277), "c": (260, 124, W, 277), "d": (0, 282, W, H)}
PANEL_NAMES = {
    "a": "From pairs and triples to larger contests",
    "b": "Reproduction",
    "c": "Fixation",
    "d": "At most one reversal under weak selection",
}

# Numerical model
# Fixed example matching the submission. Each array has cooperator counts
# down rows and competition sizes across columns, including m=N.
N = 60
G, CHI, V = -0.085, 1.0, 1.0
CC, CD, DD = 0.1, 0.1, 0.6
SIZES = np.arange(2, N + 1)
COUNTS = np.arange(1, N)
ALPHA = (SIZES - 2) / SIZES
A = (SIZES - 1) / SIZES
REPRO_COUNTS = (15, 30, 45)
J = 45
MARKS = (2, 3, 4, 5, 6, 7, 10, 16, 60)


def avg_dP(i, m):
    """Unnormalized right derivative of cooperator reproduction at beta=0.
    Selection follows variance sigma² = chi * beta. Common marginal log
    variance cancels. The conditional expectation is averaged over the
    hypergeometric sample, including pure groups with zero derivative.
    """
    den = comb(N, m)
    terms = []
    for n in range(max(0, m + i - N), min(i, m) + 1):
        k = m - n
        prob = comb(i, n) * comb(N - i, k) / den
        # After fixing a C-D pair, n-1 cooperators and k-1 defectors can fill the third position.
        shift = ((k - 1) * (DD - CD) - (n - 1) * (CC - CD)) / m
        terms.append(prob * (n * k / m**2) * (G + CHI * shift))
    return fsum(terms)


def two_points(matrix):
    """Predict from the first two columns of ONE outcome at each count."""
    # The size factor is zero for pairs and one third for triples.
    return matrix[:, 0:1] + 3 * ALPHA[None, :] * (matrix[:, 1:2] - matrix[:, 0:1])


def solve():
    """Direct finite population calculation and independent checks."""
    dp = np.array([[avg_dP(int(i), int(m)) for m in SIZES] for i in COUNTS])
    repro = dp / A
    # Independent algebraic check by averaging over an unlike pair.
    i = COUNTS[:, None]
    contrast = ((N - i - 1) * (DD - CD) - (i - 1) * (CC - CD)) / (N - 2)
    closed = i * (N - i) / (N * (N - 1)) * (G + CHI * ALPHA * contrast)
    # Differentiate the absorbing birth-death chain. Each neutral state
    # has x(1-x) chance of moving in either direction. The endpoints are
    # fixed, so their derivatives vanish. Solve before normalizing.
    x = COUNTS / N
    u = x * (1 - x)
    M = np.diag(2 * u) - np.diag(u[:-1], 1) - np.diag(u[1:], -1)
    dphi = np.linalg.solve(M, dp / N)
    fix = dphi / A
    # Independent neutral occupation kernel, rows j and columns i.
    lo = np.minimum.outer(COUNTS, COUNTS)
    hi = np.maximum.outer(COUNTS, COUNTS)
    visits = N * lo * (N - hi) / (COUNTS * (N - COUNTS))[None, :]

    def err(a, b):
        return float(np.max(np.abs(np.subtract(a, b))))

    checks = dict(
        reproduction_vs_closed_form=err(repro, closed),
        fixation_vs_occupation_kernel=err(fix, visits @ repro / N),
        reproduction_vs_two_point_rule=err(repro, two_points(repro)),
        fixation_vs_two_point_rule=err(fix, two_points(fix)),
        neutral_equation_residual=err(M @ dphi, dp / N),
    )
    for key, value in checks.items():
        if not np.isfinite(value) or value > 1.0e-11:
            raise ArithmeticError(f"{key} mismatch, {value:g}")
    for mat in (repro, fix):
        for row in mat:
            nz = np.sign(row[np.abs(row) > 1.0e-12])
            if np.count_nonzero(np.diff(nz)) > 1:
                raise ArithmeticError("Multiple sign changes")
    rows = [repro[i - 1] for i in REPRO_COUNTS] + [fix[J - 1]]
    switches = [int(SIZES[np.flatnonzero(r > 0)[0]]) for r in rows]
    if switches != [3, 4, 7, 4]:
        raise ArithmeticError("Check the parameter-specific annotations")
    return repro, fix, checks


REPRO, FIX, CHECKS = solve()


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


def first_positive(row):
    return int(SIZES[np.flatnonzero(row > 0)[0]])


# a. One unlike pair and the additional positions
# All positions are schematic. The grey nodes have no prescribed strategy.
def contests():
    start("a")
    for pos, key, title in [
        (224, "C", "Cooperator (C)"),
        (307, "D", "Defector (D)"),
        (381, "either", "Either strategy"),
    ]:
        person(pos, 8.7, key, 4.1, False)
        txt(pos + 8.2, 8.8, title, 7.65, ha="left")
    txt(511, 8.65, r"$\alpha_m=(m-2)/m$", 8.85, ha="right")
    groups = {
        2: (
            [(-14, 0), (14, 0)],
            [
                (-25, 0),
                (-20, -9),
                (-12, -10),
                (0, -8),
                (12, -10),
                (20, -9),
                (25, 0),
                (20, 9),
                (12, 10),
                (0, 8),
                (-12, 10),
                (-20, 9),
            ],
        ),
        3: (
            [(-15, 9), (15, 9), (0, -10)],
            [
                (-25, 9),
                (-18, -1),
                (-10, -10),
                (-5, -18),
                (0, -20),
                (5, -18),
                (10, -10),
                (18, -1),
                (25, 9),
                (21, 17),
                (14, 19),
                (0, 16),
                (-14, 19),
                (-21, 17),
            ],
        ),
        4: (
            [(-15, 9), (15, 9), (-15, -9), (15, -9)],
            [
                (-24, 0),
                (-25, -10),
                (-19, -18),
                (-10, -18),
                (0, -16),
                (10, -18),
                (19, -18),
                (25, -10),
                (24, 0),
                (25, 10),
                (19, 18),
                (10, 18),
                (0, 16),
                (-10, 18),
                (-19, 18),
                (-25, 10),
            ],
        ),
        6: (
            [(-10, 10), (10, 10), (-25, 0), (-10, -10), (10, -10), (25, 0)],
            [
                (-35, 0),
                (-29, -10),
                (-17, -18),
                (-10, -20),
                (0, -18),
                (10, -20),
                (17, -18),
                (29, -10),
                (35, 0),
                (29, 10),
                (17, 18),
                (10, 20),
                (0, 18),
                (-10, 20),
                (-17, 18),
                (-29, 10),
            ],
        ),
    }
    equations = [r"$Y_2$", r"$Y_3$", r"$Y_4=(3Y_3-Y_2)/2$", r"$Y_6=2Y_3-Y_2$"]
    for m, x, f, eq in zip((2, 3, 4, 6), (54, 162, 342, 459), ("0", "1/3", "1/2", "2/3"), equations):
        pts, hull = groups[m]
        txt(x, 27.5, f"$m={m}$", 9.8)
        blob(np.asarray(hull) + [x, 55], SEA, 1.0)
        for a, (dx, dy) in enumerate(pts):
            person(x + dx, 55 + dy, ("C", "D")[a] if a < 2 else "either", 6.25 if a < 2 else 5.45)
        txt(x, 86, rf"$\alpha_{m}={f}$", 9.15)
        txt(x, 105, eq, 10.75)
    txt(108, 55, "+", 13.8)
    arrow((210, 55), (293, 55), INK, 0.93, 6.1, 4.7)
    txt(251.5, 43.7, r"$Y_m=Y_2+3\alpha_m(Y_3-Y_2)$", 9.5)
    txt(251.5, 68, r"$Y\in\{D,L\}$", 9)
    txt(399.5, 55, r"$\cdots$", 11)


# b,c. Match the x coordinates and align the two zero lines
def comparison(letter):
    start(letter)
    reproduction = letter == "b"
    offset = 0 if reproduction else 260
    if reproduction:
        series = [(REPRO[i - 1], f"$i={i}$") for i in REPRO_COUNTS]
        left, right = 36, 222
        low, high = -0.036, 0.06
        ticks = [-0.02, 0, 0.02, 0.04, 0.06]
        title = "$D_m(i)$"
        disc(101, 132.6, 2.65, INK)
        txt(108, 132.7, "$m=2,3$", 8.65, ha="left")
        disc(147, 132.6, 2.22, WHITE, INK, 0.85)
        txt(154, 132.7, r"$m\geq4$", 8.65, ha="left")
        line([(190, 132.6), (204, 132.6)], INK, 1.12)
        txt(209, 132.7, "Prediction", 7.7, ha="left")
    else:
        series = [(FIX[J - 1], f"$j={J}$")]
        left, right = 296, 482
        low, high = -0.54, 0.90
        ticks = [-0.4, 0, 0.4, 0.8]
        title = "$L_m(j)$"
        person(346, 132.55, "C", 4, False)
        txt(354, 132.7, "C favoured", 7.7, ha="left")
        person(409, 132.55, "D", 4, False)
        txt(417, 132.7, "D favoured", 7.7, ha="left")
        txt(511, 132.7, "$N=60$", 8.6, ha="right")
    top, bottom = 152, 249
    X = lambda a: left + a * (right - left)
    Y = lambda v: bottom - (v - low) * (bottom - top) / (high - low)
    txt(offset + 9, (top + bottom) / 2, title, 9.9, rot=90)
    line([(left, top), (left, bottom), (right, bottom)], INK, 0.68)
    for v in ticks:
        line([(left - 2.7, Y(v)), (left, Y(v))], INK, 0.6)
        txt(left - 5.5, Y(v), f"{v:g}".replace("-", "−"), 7.35, ha="right")
    line([(left, Y(0)), (right, Y(0))], PAL["line"], 0.68, dash=(2.3, 1.8))
    for a, t in [(0, "0"), (1 / 3, "1/3"), (2 / 3, "2/3"), (1, "1")]:
        line([(X(a), bottom), (X(a), bottom + 2.7)], INK, 0.6)
        txt(X(a), bottom + 8.8, t, 7.35)
    txt((left + right) / 2, bottom + 20.5, r"Rescaled competition size, $\alpha_m$", 8.2)
    formula = (
        r"$D_m(i)=\dfrac{m}{m-1}\,\dot{P}_{m,N}(i)$"
        if reproduction
        else r"$L_m(j)=\dfrac{m}{m-1}\,\dot{\phi}_{m,N}(j)$"
    )
    txt(left + 9, top + 10, formula, 9.0, GRAY, ha="left")
    for row, label in series:
        v0 = row[0]
        s = 3 * (row[1] - v0)
        ends = [0, ALPHA[-1]]
        if s and 0 < -v0 / s < ends[-1]:
            ends.insert(1, -v0 / s)
        for a, b in zip(ends, ends[1:]):
            col = sign_color(v0 + s * (a + b) / 2)
            line([(X(a), Y(v0 + s * a)), (X(b), Y(v0 + s * b))], col, 1.26, z=3)
        txt(X(ALPHA[-1]) + 6.2, Y(row[-1]), label, 8.55, ha="left")
    plotted = set()
    for row, _ in series:
        for m in MARKS:
            t = m - 2
            x, y = X(ALPHA[t]), Y(row[t])
            key = (round(x, 5), round(y, 5))
            if key in plotted:
                continue
            plotted.add(key)
            col = sign_color(row[t])
            if m <= 3:
                disc(x, y, 2.52, col, WHITE, 0.44, z=6)
            else:
                disc(x, y, 2.03, WHITE, col, 0.85, z=5)
    row = series[-1][0]
    mp = first_positive(row)
    mx, my = X(ALPHA[mp - 2]), Y(row[mp - 2])
    tx, ty = mx + 20, Y(0) + 22
    arrow((tx - 3, ty - 5.9), (mx + 2.8, my + 3), GRAY, 0.65, 4.1, 3.1)
    txt(tx, ty, f"$m_+={mp}$", 9.45)


# d. An integer-size readout and the complete two-input classification
def sign_sequences():
    # Short population bars display the fraction of C and D in all N slots.
    sizes = [2, 3, 4, 5, 6, 7, 8, None, 60]
    xs = [113 + 19.35 * j for j in range(len(sizes))]
    txt(29, 317.5, "$N=60$", 8.65)
    txt(77, 317.5, "Slope", 7.7)
    txt((xs[0] + xs[-1]) / 2, 306.8, "Number of competitors, $m$", 7.85)
    for m, x in zip(sizes, xs):
        if m:
            txt(x, 319, str(m), 7.5)
    txt(303, 317.5, "$m_+$", 9.65)
    list_y = [339, 366, 393, 420]
    # Highlight the m values at which the two outcome signs differ.
    from matplotlib.patches import FancyBboxPatch

    gap = [int(m) for m in SIZES[REPRO[J - 1] * FIX[J - 1] < 0]]
    x1, x2 = [xs[sizes.index(m)] for m in [min(gap), max(gap)]]
    box = FancyBboxPatch(
        (x1 - 9.5, list_y[-2] - 10),
        x2 - x1 + 19,
        list_y[-1] - list_y[-2] + 20,
        boxstyle="round,pad=0,rounding_size=6",
        linewidth=0.62,
        linestyle=(0, (2.0, 2.1)),
        edgecolor=PAL["line"],
        facecolor=PAL["area"],
        zorder=0.4,
    )
    ax.add_patch(box)
    seq = [("D", i, REPRO[i - 1]) for i in REPRO_COUNTS] + [("L", J, FIX[J - 1])]
    for (letter, i, row), y in zip(seq, list_y):
        x0, w = 6, 46
        rect(x0, y - 3, w * i / N, 6, C)
        rect(x0 + w * i / N, y - 3, w * (1 - i / N), 6, D)
        line([(x0 + w * i / N, y - 3), (x0 + w * i / N, y + 3)], WHITE, 0.65, z=3)
        txt(77, y, "$" + letter + f"_m({i})$", 9.15)
        for m, x in zip(sizes, xs):
            if m is None:
                txt(x, y, r"$\cdots$", 9.8)
            else:
                val = row[m - 2]
                if abs(val) < 1e-12:
                    disc(x, y, 5.4, WHITE, GRAY, 0.55)
                else:
                    person(x, y, "C" if val > 0 else "D", 5.65)
        txt(303, y, str(first_positive(row)), 9.35, C, weight="bold")
    # These are the only sizes where D_m(45) and L_m(45) have opposite signs.
    assert list(SIZES[REPRO[J - 1] * FIX[J - 1] < 0]) == [4, 5, 6]


def regime_map():
    # A square unit in Y2 and Y3 uses the same scale in each direction.
    x, y = 417, 373
    w, h = 74, 55
    s = 1 - 1 / (3 * ALPHA[-1])
    poly([(x, y), (x + w, y - w * s), (x + w, y - h), (x, y - h)], PAL["blueTint"], z=1)
    poly([(x, y), (x - w, y + w * s), (x - w, y + h), (x, y + h)], PAL["redTint"], z=1)
    arrow((x - w - 4, y), (x + w + 8, y), PAL["line"], 0.65, 4.2, 3)
    arrow((x, y + h + 4), (x, y - h - 5), INK, 0.68, 4.2, 3)
    txt(x + w + 14, y, "$Y_2$", 9.6)
    txt(x, y - h - 11, "$Y_3$", 9.6)
    txt(x - 6, y - 6, "0", 7.3)
    line([(x - w, y + w * s), (x + w, y - w * s)], INK, 0.84)
    txt(x + 57, y - 27, "$Y_N=0$", 8.75, rot=np.degrees(np.arctan(s)))
    for dx, dy, first, last in [
        (-38, -24, "D", "C"),
        (24, -41, "C", "C"),
        (-24, 41, "D", "D"),
        (38, 24, "C", "D"),
    ]:
        px, py = x + dx, y + dy
        person(px - 14, py, first, 5.65)
        arrow((px - 6.8, py), (px + 7.1, py), INK, 0.7, 3.8, 3.1)
        person(px + 14, py, last, 5.65)


def regimes():
    start("d")
    txt(306, 290.7, "First size favouring C, $m_+$", 7.8, GRAY, ha="center")
    txt(481, 290.7, "$m=2$", 8.8, ha="right")
    arrow((485, 290.7), (499, 290.7), INK, 0.67, 3.8, 3.0)
    txt(507, 290.7, "$N$", 8.8)
    sign_sequences()
    regime_map()


def compose():
    global fig
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    contests()
    comparison("b")
    comparison("c")
    regimes()


def write_data(folder):
    """Long-form source data, including unplotted checks and raw derivatives."""
    d_hat, l_hat = two_points(REPRO), two_points(FIX)
    with (folder / "Fig2_data.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "N",
                "count",
                "m",
                "alpha_m",
                "a_m",
                "dP_dbeta",
                "dphi_dbeta",
                "D_direct",
                "D_prediction",
                "L_direct",
                "L_prediction",
                "D_marker",
                "L_marker",
            ]
        )
        for i in COUNTS:
            for t, m in enumerate(SIZES):
                d, ell = REPRO[i - 1, t], FIX[i - 1, t]
                mark = ("input" if m <= 3 else "check") if m in MARKS else ""
                wr.writerow(
                    [
                        N,
                        i,
                        m,
                        ALPHA[t],
                        A[t],
                        d * A[t],
                        ell * A[t],
                        d,
                        d_hat[i - 1, t],
                        ell,
                        l_hat[i - 1, t],
                        mark if i in REPRO_COUNTS else "",
                        mark if i == J else "",
                    ]
                )
    with (folder / "first_positive.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["slope", "count", "m_first_positive", "slope_before", "slope_at_first_positive"])
        for name, matrix, ids in [("D", REPRO, REPRO_COUNTS), ("L", FIX, [J])]:
            for i in ids:
                row = matrix[i - 1]
                ix = int(np.flatnonzero(row > 0)[0])
                wr.writerow([name, i, SIZES[ix], row[ix - 1] if ix else "", row[ix]])

    with (folder / "Fig2_signs.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            ["slope", "count", "cooperator_fraction", "m_first_positive"] + [f"m_{m}" for m in SIZES]
        )
        for name, matrix, counts in [("D", REPRO, REPRO_COUNTS), ("L", FIX, [J])]:
            for i in counts:
                row = matrix[i - 1]
                signs = ["C" if v > 1e-12 else "D" if v < -1e-12 else "tie" for v in row]
                wr.writerow([name, i, i / N, first_positive(row)] + signs)


if __name__ == "__main__":
    folder = Path.cwd()
    compose()
    fig.savefig(folder.parents[1] / "figures" / "Fig2.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    write_data(folder)
