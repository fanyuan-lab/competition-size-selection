"""Figure 6. Parent probabilities and fixation in a finite population."""

import csv
from math import comb, log
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import (
    GRAY,
    INK,
    PAL,
    PALE,
    WHITE,
    C,
    D,
    W,
    disc,
    line,
    poly,
    rect,
    txt,
)

H = 227.0
PANELS = {"a": (0, 0, 167, 104), "b": (171, 0, W, 104), "c": (0, 108, W, H)}
PANEL_NAMES = {
    "a": "First increase at m=18",
    "b": "Relative fixation across all competition sizes",
    "c": "Relative fixation at m=18 and ranges of favourable sizes",
}


# Population-wide replacement, q=x, omega=0. Log-weight variance and log cost
# are sufficient to specify the Gaussian model in Supplementary Note 6.1.
N = 96
NU, DELTA = 1.25, 0.014375
KAPPA = (0.795, 0.800, 0.805, 0.820)
M = np.arange(2, N + 1)
FOCAL = 1
EXAMPLE = 18
EX = EXAMPLE - 2


def intervals(row):
    """Closed integer intervals for strictly above-neutral fixation."""
    idx = np.diff(np.r_[0, (row > 1.0).astype(int), 0])
    return [
        (int(M[i]), int(M[j - 1])) for i, j in zip(np.flatnonzero(idx == 1), np.flatnonzero(idx == -1))
    ]


def transforms(max_count, mu, rho, log_t, normal, weight):
    """Return L_r=E[exp(-t S_r)] and J_r=E[t S_r exp(-t S_r)] for r=0..max_count.
    S_r is the sum of r reproductive weights of one strategy. Condition on
    the shared Gaussian and integrate out the independent private draw.
    """
    shared = mu + np.sqrt(NU * rho) * normal
    private = np.sqrt(NU * (1 - rho)) * normal
    tW = np.exp(log_t[:, None, None] + shared[None, :, None] + private[None, None, :])
    tilt = np.exp(-tW)
    l = tilt @ weight
    j = (tW * tilt) @ weight
    # Private draws are independent conditional on the shared factor. Take powers before averaging.
    powers = np.ones((max_count + 1,) + l.shape)
    powers[1:] = l
    np.cumprod(powers, axis=0, out=powers)
    L = powers @ weight
    J = np.zeros_like(L)
    J[1:] = ((powers[:-1] * j) @ weight) * np.arange(1, max_count + 1)[:, None]
    return L, J


def recompute(order=36, step=0.22):
    """Sum over every feasible hypergeometric composition without replacement."""
    z, w = np.polynomial.hermite_e.hermegauss(order)
    w = w / w.sum()
    y = np.arange(-40.0, 15.0, step)
    parent = np.empty((len(KAPPA), N - 1, N - 1))
    den = [comb(N, m) for m in range(N + 1)]
    max_err = 0.0
    for i in range(1, N):
        freq = i / N
        ld, jd = transforms(N - i, 0.0, freq, y, z, w)
        idx = np.add.outer(np.arange(i + 1), np.arange(N - i + 1))
        hg = np.array(
            [[comb(i, r) * comb(N - i, s) / den[r + s] for s in range(N - i + 1)] for r in range(i + 1)]
        )
        # Skip the empty contest and group all remaining compositions by total size.
        valid = idx.ravel()[1:]
        mass = hg.ravel()[1:]
        assert np.max(abs(np.bincount(valid, weights=mass)[2:] - 1)) < 2e-14
        for a, k in enumerate(KAPPA):
            lc, jc = transforms(i, -DELTA, k * k * freq, y, z, w)
            # The two reciprocal-weight integrals should sum to one.
            pc = step * (jc @ ld.T)
            pd = step * (lc @ jd.T)
            max_err = max(max_err, float(np.max(abs((pc + pd).ravel()[1:] - 1.0))))
            parent[a, i - 1] = np.bincount(valid, weights=mass * pc.ravel()[1:])[2:]
    if max_err > 2e-9 or not np.all((parent > 0) & (parent < 1)):
        raise ArithmeticError(f"Check quadrature, residual {max_err:g}")
    return parent, max_err


P, RESIDUAL = recompute()
x = np.arange(1, N)[None, :, None] / N
UP = (1.0 - x) * P
DOWN = x * (1.0 - P)
JUMP = UP[:, 0, :] + DOWN[:, 0, :]
REACH2 = UP[:, 0, :] / JUMP


# log b_j = sum_{i=1}^j log(T_i^- / T_i^+), b_0=1
def ratios(up, down):
    b = np.cumsum(np.log(down) - np.log(up), axis=1)
    denom = np.logaddexp.accumulate(np.concatenate([np.zeros_like(b[:, :1, :]), b], axis=1), axis=1)
    return np.exp(-denom)


HIT = ratios(UP, DOWN)  # HIT[a,h-1,m-2] is the chance to reach h before zero from one
REL = N * HIT[:, -1, :]
# A lineage that fixes must first reach two copies. Divide out that hitting probability.
FIX2 = HIT[:, -1, :] / REACH2
RUNS = [intervals(v) for v in REL]


def backward(parent):
    # Independent transient linear system with absorbing boundaries 0 and N.
    # Self-transitions appear through diag(I-K) = T_plus + T_minus.
    n = parent.shape[0] + 1
    i = np.arange(1, n) / n
    up = (1 - i) * parent
    dn = i * (1 - parent)
    mat = np.diag(up + dn) - np.diag(up[:-1], 1) - np.diag(dn[1:], -1)
    rhs = np.zeros(n - 1)
    rhs[-1] = up[-1]
    phi = np.linalg.solve(mat, rhs)
    assert np.max(abs(mat @ phi - rhs)) < 1.0e-13
    g = up[0] / (up[0] + dn[0])
    assert abs(g * phi[1] - phi[0]) < 1.0e-12
    return g, phi[0], phi[1]


def solve(grid):
    return np.asarray([[backward(arr[:, m]) for m in range(95)] for arr in grid])


def check_fixation():
    dense = solve(P)
    fine, residual = recompute(40, 0.195)
    refined = N * solve(fine)[:, :, 1]
    np.testing.assert_allclose(dense[:, :, 0], REACH2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dense[:, :, 2], FIX2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(N * dense[:, :, 1], REL, rtol=0, atol=1e-9)
    np.testing.assert_allclose(refined, REL, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(REL > 1, refined > 1)
    np.savetxt(
        "fixation_check.csv",
        np.column_stack(
            [
                np.repeat(KAPPA, len(M)),
                np.tile(M, 4),
                REL.ravel(),
                N * dense[:, :, 1].ravel(),
                refined.ravel(),
            ]
        ),
        header="kappa,m,Nphi_product,Nphi_dense,Nphi_refined",
        comments="",
        delimiter=",",
    )


def check_data():
    # At one copy the responses are independent of kappa. Differences from
    # quadrature are below machine-level numerical tolerances.
    assert RUNS == [[(4, 96)], [(4, 8), (49, 96)], [(4, 6)], []]
    assert np.all(np.diff(REL[:, 1:], axis=0) < 0)
    assert np.ptp(REL[:, 0]) < 1e-11 and np.all(N * P[:, 0] < 1) and np.all(REACH2 < 0.5)
    assert np.max(abs(HIT[:, 1] - REACH2)) < 1e-13
    assert np.max(np.ptp(P[:, 0, :], axis=0)) < 1e-13
    assert np.max(np.ptp(JUMP, axis=0)) < 1e-13
    assert np.max(np.ptp(REACH2, axis=0)) < 1e-13
    assert np.max(np.ptp(P[:, :, 0], axis=0)) < 1e-13
    info = dict(
        n_computed=int(P.size),
        max_share_residual=RESIDUAL,
        first_step_spread=float(np.max(np.ptp(REACH2, axis=0))),
        example_m=EXAMPLE,
        example_reach_2=float(REACH2[FOCAL, EX]),
        example_relative_fixation=REL[:, EX].tolist(),
        advantage_intervals=RUNS,
        example_phi_from_one=(REL[:, EX] / N).tolist(),
        max_first_gain=float(REACH2.max()),
        min_first_gain=float(REACH2.min()),
        min_gap_from_neutral=float(np.min(np.abs(REL - 1))),
    )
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


# Plot primitives
def arrow(x0, x1, y):
    line([(x0, y), (x1 - 3.0, y)], INK, 0.76, z=4)
    poly([(x1, y), (x1 - 5.6, y - 2.1), (x1 - 4.5, y), (x1 - 5.6, y + 2.1)], INK, z=5)


def population(cx, cy, number):
    # 96 individuals. The circular arrangement is schematic, with no spatial interactions.
    # The central pair is separated enough to remain visible at print size.
    rings = [(2, 3.05, 0), (8, 7.9, 22.5), (13, 12.45, 0), (19, 17.0, 6), (24, 21.55, 5), (30, 26.1, 0)]
    count = 0
    for total, r, offset in rings:
        for k in range(total):
            theta = (2 * np.pi * k / total) + np.deg2rad(offset)
            x = cx + r * np.cos(theta)
            y = cy + r * np.sin(theta)
            if count < number:
                disc(x, y, 2.92, C, WHITE, 0.48, z=5)
            else:
                disc(x, y, 1.51, D, z=3, alpha=0.60)
            count += 1
    assert count == N


def matched():
    start("a")
    txt(84.0, 9.1, r"$N=96,\ \ m=18$", 9.35)
    population(34.0, 50.5, 1)
    population(134.0, 50.5, 2)
    arrow(65.0, 103.0, 50.5)
    txt(84.0, 42.1, f"{100 * REACH2[FOCAL, EX]:.2f}%", 8.4, weight="bold")
    txt(34.0, 88.5, "One copy", 8.0)
    txt(134.0, 88.5, "Two copies", 8.0)
    txt(84.0, 59.3, r"For all $\kappa$", 7.75, GRAY)


def outcomes_at_example():
    # The lollipops and the sign bars in c share row positions and kappa labels.
    L, R = 12.0, 157.0

    def X(v):
        return L + (v - 0.3) * (R - L) / 0.9

    txt(X(1), 115.3, "Neutral", 7.6, GRAY)
    line([(X(1), 122.0), (X(1), BASE)], PAL["line"], 0.68, (1.7, 1.8))
    for a, k in enumerate(KAPPA):
        val = REL[a, EX]
        col = C if val > 1 else D
        y = ROW + a * DY
        x = X(val)
        guide_start = x + 26.1 if val > 1 else X(1) + 2.8
        line([(guide_start, y), (R + 14.0, y)], PALE, 0.52, (1.0, 1.8), z=1)
        line([(X(1), y), (x, y)], col, 1.32, z=3)
        disc(x, y, 3.0, col, WHITE, 0.56, z=5)
        if a == FOCAL:
            disc(x, y, 4.47, "none", INK, 0.74, z=6)
        txt(
            x + (5.6 if val > 1 else -6.9),
            y,
            f"{val:.3f}",
            7.75,
            col,
            ha="left" if val > 1 else "right",
            weight="bold" if a == FOCAL else "normal",
        )
    line([(L, BASE), (R, BASE)], INK, 0.67)
    for v in [0.4, 0.6, 0.8, 1.0, 1.2]:
        x = X(v)
        line([(x, BASE), (x, BASE + 2.6)], INK, 0.62)
        txt(x, BASE + 8.0, f"{v:.1f}", 7.5)
    txt((L + R) / 2, BASE + 23.5, r"Relative fixation at $m=18$", 8.4)


def logX(m, left, right):
    return left + (right - left) * np.log(np.asarray(m) / 2.0) / log(N / 2.0)


def segment_plot(X, Y, values):
    """Separate the guides at their intersection with the neutral line.
    Display only integer sizes as observations. No interpolated root is fitted.
    """
    mid = Y(1)

    def shade(points, positive):
        col, tint = (C, PAL["blueTint"]) if positive else (D, PAL["redTint"])
        poly([(points[0][0], mid), *points, (points[-1][0], mid)], tint, z=1)
        line(points, col, 1.57, z=4)

    points = [(X(M[0]), Y(values[0]))]
    for j in range(1, len(M)):
        u, v = values[j - 1], values[j]
        a, b = X(M[j - 1]), X(M[j])
        if (u - 1) * (v - 1) < 0:
            zero = (a + (b - a) * (1 - u) / (v - u), mid)
            shade([*points, zero], u > 1)
            points = [zero]
        points.append((b, Y(v)))
    shade(points, values[-1] > 1)


L, R = 211.0, 508.0
ROW, DY, BASE = 132.0, 15.6, 193.0


def Xm(m):
    return logX(m, L, R)


def dependence():
    start("b")
    top, bot = 8.0, 104.0

    def Y(v):
        return bot - (v - 0.765) * (bot - top) / 0.36

    line([(L, top), (L, bot)], INK, 0.66)
    line([(L, Y(1)), (R, Y(1))], PAL["line"], 0.72, (1.85, 1.9), z=2)
    for v in [0.8, 0.9, 1.0, 1.1]:
        y = Y(v)
        line([(L - 2.7, y), (L, y)], INK, 0.63)
        txt(L - 5.8, y, f"{v:.1f}", 7.55, ha="right")
    txt(L - 25.0, (top + bot) / 2, r"Relative fixation, $N\phi_1$", 8.35, rot=90)
    vals = REL[FOCAL]
    segment_plot(Xm, Y, vals)
    for m, v in zip(M, vals):
        if m > 12 and m not in (EXAMPLE, 24, 32, 40, 48, 64, 80, 96):
            continue
        disc(Xm(m), Y(v), 2.55 if m <= 12 else 2.25, C if v > 1 else D, WHITE, 0.58, z=5)
    x, y = Xm(EXAMPLE), Y(vals[EX])
    line([(x, y + 5), (x, bot)], PAL["line"], 0.62, (1.4, 1.9), z=2)
    disc(x, y, 3.0, D, WHITE, 0.55, z=5)
    disc(x, y, 4.47, "none", INK, 0.73, z=6)
    txt(Xm(5.12), Y(1.032), "Favoured", 8.0, C)
    txt(Xm(18), Y(0.973), "Disfavoured", 8.0, D)
    txt(Xm(18), Y(1.09), r"$\kappa=0.800$", 9.4)
    txt(Xm(37), Y(1.035), "Neutral", 7.7, GRAY)
    txt(x + 5, y + 13, r"$m=18$", 8.5, GRAY, ha="left")


def ranges():
    start("c")
    outcomes_at_example()
    y0, dy = ROW, DY
    h = 10.6
    bottom = BASE
    txt(190.0, 115.3, r"Sharing, $\kappa$", 8.05)
    line([(Xm(EXAMPLE), 108.0), (Xm(EXAMPLE), ROW - DY / 2)], PAL["line"], 0.62, (1.4, 1.9))
    # Half-integer boundaries denote categories in the marginal sign map.
    for a, k in enumerate(KAPPA):
        y = y0 + a * dy
        txt(190.0, y, f"{k:.3f}", 8.0, INK, ha="center", weight="bold" if a == FOCAL else "normal")
        switches = np.flatnonzero(np.diff(REL[a] > 1)) + 1
        boundaries = [0, *switches, len(M)]
        for p, q in zip(boundaries, boundaries[1:]):
            x1 = L if p == 0 else Xm(M[p] - 0.5)
            x2 = R if q == len(M) else Xm(M[q] - 0.5)
            positive = REL[a, p] > 1.0
            rect(x1, y - h / 2, x2 - x1, h, C if positive else PAL["redTint"])
            if positive:
                label_x = Xm(10.4) if a == 0 else 0.5 * (x1 + x2)
                txt(label_x, y + 0.08, f"{M[p]}–{M[q - 1]}", 7.7, WHITE)
        col = C if REL[a, EX] > 1 else D
        disc(Xm(EXAMPLE), y, 2.83, col, WHITE, 0.82, z=5)
        if a == FOCAL:
            disc(Xm(EXAMPLE), y, 4.04, "none", INK, 0.73, z=6)
    line([(L, bottom), (R, bottom)], INK, 0.66)
    for m in [2, 3, 4, 6, 8, 12, 18, 24, 32, 48, 64, 96]:
        x = Xm(m)
        line([(x, bottom), (x, bottom + 2.65)], INK, 0.62)
        txt(x, bottom + 8.0, str(m), 7.5)
    txt((L + R) / 2, bottom + 23.5, r"Number of competitors, $m$", 8.45)


def compose():
    global fig
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    matched()
    dependence()
    ranges()


def write_data(folder):
    with (folder / "Fig6_probabilities.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "N",
                "kappa",
                "m",
                "P1",
                "T_plus_1",
                "T_minus_1",
                "waiting_time_mean",
                "Pr_reach_two_from_one",
                "phi_from_two",
                "phi_from_one",
                "Nphi_from_one",
                "fixation_favoured",
                "shown_as_marker_in_b",
            ]
        )
        for a, k in enumerate(KAPPA):
            for j, m in enumerate(M):
                w.writerow(
                    [
                        N,
                        f"{k:.3f}",
                        m,
                        P[a, 0, j],
                        UP[a, 0, j],
                        DOWN[a, 0, j],
                        1 / JUMP[a, j],
                        REACH2[a, j],
                        FIX2[a, j],
                        HIT[a, -1, j],
                        REL[a, j],
                        int(REL[a, j] > 1),
                        int(a == FOCAL and (m <= 12 or m in (EXAMPLE, 24, 32, 40, 48, 64, 80, 96))),
                    ]
                )
    with (folder / "Fig6_intervals.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kappa", "m_first", "m_last", "fixation_vs_neutral", "number_of_sizes"])
        for a, k in enumerate(KAPPA):
            boundaries = [0, *(np.flatnonzero(np.diff(REL[a] > 1)) + 1), len(M)]
            for p, q in zip(boundaries, boundaries[1:]):
                w.writerow([f"{k:.3f}", M[p], M[q - 1], "above" if REL[a, p] > 1 else "below", q - p])


if __name__ == "__main__":
    folder = Path.cwd()
    compose()
    fig.savefig(folder.parents[1] / "figures" / "Fig6.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    write_data(folder)
    np.savez_compressed(
        folder / "parent_grid.npz",
        P=P,
        kappa=KAPPA,
        N=N,
        nu=NU,
        delta=DELTA,
        order=36,
        step=0.22,
        residual=RESIDUAL,
    )
    check_fixation()
