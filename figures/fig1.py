"""Figure 1. Reproductive shares in pairs and triples."""

import csv
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import W, arrow, bezier, disc, line, poly, txt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

H = 444.0
EXTRA = 25.0
PAL = dict(
    C="#0071BC",
    D="#C1272D",
    pool="#B9CFDF",
    accent="#374B5D",
    ink="#15212B",
    quiet="#465663",
    line="#84939D",
    light="#CAD4DD",
    Cedge="#104269",
    Dedge="#76191F",
    independent="#1C6091",
    shared="#A32A36",
    paper="#FFFFFF",
)
INK, GRAY, PALE = (PAL[k] for k in ("ink", "quiet", "light"))
C, D, POOL, ACCENT = (PAL[k] for k in ("C", "D", "pool", "accent"))
IND, SHR = PAL["independent"], PAL["shared"]
WHITE = PAL["paper"]
PANELS = {  # left, top, right, bottom in pt. Extra space surrounds each object.
    "a": (0, 0, W, 121),
    "b": (0, 126, 215, 271),
    "c": (218, 126, W, 271),
    "d": (0, 275, W, H),
}
PANEL_NAMES = {
    "a": "A single update",
    "b": "Two competitors",
    "c": "Three competitors",
    "d": "Equal mean weight, different mean shares",
}


# Scientific calculations
# b,c: identical marginal N(0,1), equal payoffs, sigma=1. In the mixed
# triples only the two same-type responses have correlation rho.
def singleton_share(rho, order):
    """Mean share of the singleton against a pair, after integrating contrasts.
    The two log-weight contrasts have variance 2 and correlation (1+rho)/2.
    """
    z, w = np.polynomial.hermite.hermgauss(order)
    z = z * np.sqrt(2)
    w = w / np.sqrt(np.pi)
    h = (1 + rho) / 2
    # Represent the two contrasts as a common mean plus or minus an independent half-gap.
    a = np.sqrt(1 + h) * z[:, None]
    b = np.sqrt(1 - h) * z[None, :]
    return float(np.sum(w[:, None] * w[None, :] / (1 + np.exp(a + b) + np.exp(a - b))))


def gaussian(order=80):
    answer = {}
    for rho in (0, 1):
        s = singleton_share(rho, order)
        # Q refers to all cooperators in a given group, even if C is repeated.
        answer[rho] = {"CD": 0.5, "CCD": 1 - s, "CDD": s}
    return answer


def share(s):
    return s / (s + 2)


def binary_weights():
    """Enumerate all possible ordered weight pairs using exact fractions."""
    cases = {}
    for key, draws in (("Independent", list(product((1, 3), repeat=2))), ("Shared", [(1, 1), (3, 3)])):
        mass = defaultdict(F)
        for a, b in draws:
            mass[a + b] += F(1, len(draws))
        p = [mass[x] for x in (2, 4, 6)]
        mean_w = sum(x * mass[x] for x in (2, 4, 6))
        # Average the share over totals. Applying share() to the mean weight would hide the effect.
        mean_q = sum(share(F(x)) * mass[x] for x in (2, 4, 6))
        cases[key] = dict(p=p, ew=mean_w, eq=mean_q)
    return cases


G = gaussian()
B = binary_weights()


def verify():
    other = gaussian(100)
    error = max(abs(other[r][k] - G[r][k]) for r in G for k in G[r])
    assert error < 1e-10 and abs(G[0]["CDD"] - 1 / 3) < 1e-12
    assert all(abs(G[r]["CCD"] + G[r]["CDD"] - 1) < 1e-14 for r in G)
    assert G[0]["CD"] == G[1]["CD"] == 0.5
    assert round(100 * (G[0]["CCD"] - G[1]["CCD"]), 2) == 4.30
    assert B["Independent"]["ew"] == B["Shared"]["ew"] == 4
    assert B["Independent"]["eq"] == F(31, 48) and B["Shared"]["eq"] == F(5, 8)
    assert B["Independent"]["eq"] - B["Shared"]["eq"] == F(1, 48)
    return error


# Vector drawing helpers
def start(letter):
    global ax
    ax = fig.add_axes([0, 0, 1, 1], label=letter, frameon=False)
    offset = 18.5 if letter == "a" else EXTRA
    ax.set(xlim=(0, W), ylim=(H - offset, -offset))
    ax.set_axis_off()
    ax.set_gid("panel-" + letter)
    x0, y0, _, _ = PANELS[letter]
    label = txt(x0 + 4, y0 + 8.3 - offset, letter, 10.6, ha="left", weight="bold")
    label.set_gid("letter-" + letter)


def rect(x, y, w, h, fc, lw=0, ec="none", z=2, alpha=1):
    obj = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha, clip_on=False)
    return ax.add_patch(obj)


def blob(pts, color=POOL, opacity=0.44, z=1):
    """Periodic cubic spline through hand-placed boundary points.
    Exact cubic Bezier segments, with no raster mask or interpolation grid.
    """
    p = np.array(pts, dtype=float)
    n = len(p)
    dist = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) ** 0.7
    der = (np.roll(p, -1, axis=0) - p) / dist[:, None]
    lhs = np.diag(2 * (dist + np.roll(dist, 1)))
    i = np.arange(n)
    lhs[i, (i - 1) % n] = np.roll(dist, 1)
    lhs[i, (i + 1) % n] = dist
    sec = np.linalg.solve(lhs, 6 * (der - np.roll(der, 1, axis=0)))
    pts = [p[0]]
    for i in range(n):
        j = (i + 1) % n
        v = p[j] - p[i]
        h = dist[i]
        pts.extend(
            [
                p[i] + v / 3 - h * h * (2 * sec[i] + sec[j]) / 18,
                p[j] - v / 3 - h * h * (sec[i] + 2 * sec[j]) / 18,
                p[j],
            ]
        )
    path = MPath(pts, [MPath.MOVETO] + [MPath.CURVE4] * (3 * n))
    return ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", alpha=opacity, zorder=z))


def group(x, y, pts, scale=1, opacity=0.44):
    return blob(np.array([x, y]) + scale * np.array(pts), opacity=opacity)


def person(x, y, k, r=5.4, label="", faded=False):
    if faded:
        disc(x, y, r, WHITE, PAL[k], 0.62, alpha=0.52)
        if label:
            txt(x, y + 0.25, label, 6.6, PAL[k], weight="bold", alpha=0.58)
        return
    disc(x, y, r, PAL[k], PAL[k + "edge"], 0.55)
    if label:
        txt(x, y + 0.2, label, 6.65, WHITE, weight="bold")


def point(x, y, key, r=2.9):
    if key == "Independent":
        disc(x, y, r, IND, WHITE, 0.68, z=6)
    else:
        r *= 1.21
        poly([(x - r, y), (x, y - r), (x + r, y), (x, y + r)], SHR, WHITE, 0.7, z=6)


# a. One well-mixed update
# First 3 indices form the sample. The last index in this list is the target.
POP = [
    (-11, -6, "C"),
    (8, -6, "C"),
    (-1.5, 10, "D"),
    (-32, -5, "D"),
    (-23, -22, "C"),
    (-5, -25, "D"),
    (15, -23, "C"),
    (-27, 15, "C"),
    (21, 10, "D"),
    (-12, 26, "D"),
    (9, 25, "C"),
    (31, -8, "D"),
]
SAMPLE = [
    (-18, -7),
    (-12, -13),
    (-1, -11),
    (9, -13),
    (15, -7),
    (10, 3),
    (4, 14),
    (-2, 17),
    (-8, 12),
    (-11, 4),
]
# One and the same three individuals in the enlarged group.
ZOOM = [
    (-38, -4),
    (-32, -12),
    (-20, -10),
    (0, -6),
    (22, -10),
    (32, -12),
    (38, -4),
    (31, 4),
    (16, 8),
    (8, 16),
    (0, 21),
    (-8, 16),
    (-16, 8),
    (-29, 5),
]


def population(cx, cy, updated=False):
    if not updated:
        group(cx, cy, SAMPLE, 1, 0.60)
    for i, (dx, dy, k) in enumerate(POP):
        target = i == len(POP) - 1
        if target and updated:
            disc(cx + dx, cy + dy, 7, "none", ACCENT, 1.5)
            k = "C"
        person(cx + dx, cy + dy, k, 4.4)
    if updated:
        arrow(
            (cx - 7.4, cy - 10.9),
            (cx + 23.8, cy - 12.1),
            ACCENT,
            0.96,
            4.9,
            3.8,
            [(cx - 0.7, cy - 18.7), (cx + 12, cy - 17.3)],
            z=5,
        )


def update():
    start("a")
    y = -9.8
    txt(20, y, "One reproductive update", 8.65, ha="left", weight="bold")
    person(183, y, "C", 4.1)
    txt(191, y, "Cooperator (C)", 7.65, ha="left")
    person(265, y, "D", 4.1)
    txt(273, y, "Defector (D)", 7.65, ha="left")
    group(341, y - 1, SAMPLE, 0.39, 0.6)
    txt(352, y, "Competitors", 7.65, ha="left")
    disc(423, y, 4.35, "none", ACCENT, 1.24)
    txt(432, y, "Parent and offspring", 7.65, ha="left")
    cx = [61, 183, 313, 451]
    for x, title in zip(
        cx,
        ["Sample $m$ competitors", "Assign weights", "Choose a parent", "Replace one of $N$ at random"],
    ):
        txt(x, 9, title, 8.3)
    population(cx[0], 50)
    txt(cx[0], 90, r"$N=12,\quad m=3$", 9)
    arrow((105, 49), (135, 49))
    group(cx[1], 52, ZOOM, 1, 0.5)
    for dx, dy, k, w in [(-27, -4, "C", 3), (27, -4, "C", 1), (0, 11, "D", 2)]:
        x, y = cx[1] + dx, 52 + dy
        person(x, y, k, 6.2, k)
        rect(x - 3.25, y - 9 - 4.5 * w, 6.5, 4.5 * w, PAL[k])
        txt(x, y - 14 - 4.5 * w, str(w), 7.25)
    txt(cx[1], 89.8, r"$W_a=\exp(\beta\pi_{s_a}+\sigma z_a)$", 9.5)
    arrow((230, 49), (250, 49))
    # A single roulette draw for weights 3,1,2. The larger blue segment wins.
    left = cx[2] - 50
    for k, w, t in [("C", 3, "1/2"), ("C", 1, "1/6"), ("D", 2, "1/3")]:
        ww = 100 * w / 6
        rect(left, 45, ww, 9.6, PAL[k])
        if left > cx[2] - 50:
            line([(left, 45), (left, 54.6)], WHITE, 0.6, z=3)
        txt(left + ww / 2, 62, t, 7.4)
        left += ww
    # The slate ring marks the individual whose strategy is inherited.
    disc(cx[2] - 25, 29, 8.65, "none", ACCENT, 1.35)
    person(cx[2] - 25, 29, "C", 5.95, "C")
    poly([(cx[2] - 28.3, 38.8), (cx[2] - 21.7, 38.8), (cx[2] - 25, 44)], ACCENT)
    txt(cx[2], 90, r"$p_a=W_a\,/\,\sum_b W_b$", 9.5)
    arrow((374, 49), (404, 49))
    population(cx[3], 50, True)
    txt(cx[3], 90, r"$6\ \rightarrow\ 7$ cooperators", 8.45)
    assert len(POP) == 12 and sum(k == "C" for _, _, k in POP) == 6


# b,c. Matched Gaussian responses
# The little traces are illustrative profiles, not time-series data.
# Only the repeated type changes its synchrony. Trace 0 and the singleton
# are fixed in both rows. The unselected second C is hollow in b.
PROFILES = (
    (-0.35, -0.15, 0.82, 0.61, -0.60, -0.37, 0.05, 0.42, -0.16, -0.78, -0.1, 0.96, 0.34),
    (0.55, -0.1, -0.63, 0.23, 0.81, -0.06, -0.35, -0.15, -0.89, 0.24, 0.52, -0.19, 0.17),
    (-0.6, -0.05, 0.41, 0.2, -0.75, -0.92, 0.11, 0.89, 0.30, -0.31, 0.44, 0.17, -0.36),
)


def schematic_profiles(patterns):
    """Give the schematic discrete profiles zero cross-correlation.
    They are visual keys only. Gaussian integrals above use no traces.
    """
    rows = []
    for a in np.asarray(patterns):
        a = a - a.mean()
        for prev in rows:
            a -= np.dot(a, prev) * prev
        rows.append(a / np.linalg.norm(a))
    signals = np.array(rows)
    assert np.allclose(np.corrcoef(signals), np.eye(3))
    return signals / abs(signals).max()


TRACES = schematic_profiles(PROFILES)
TRI = [
    (-28, -7),
    (-24, -14),
    (-17, -15),
    (-7, -11),
    (0, -10),
    (8, -11),
    (18, -15),
    (25, -13),
    (28, -7),
    (25, 0),
    (15, 5),
    (9, 13),
    (6, 20),
    (0, 23),
    (-6, 20),
    (-9, 13),
    (-15, 5),
    (-25, 0),
]
PAIR = [
    (-28, -7),
    (-25, -14),
    (-17, -15),
    (-10, -10),
    (-8, -3),
    (-3, 4),
    (5, 9),
    (8.7, 15),
    (5, 21),
    (-2, 23),
    (-9, 17),
    (-13, 9),
    (-20, 2),
    (-26, -1),
]


def trace(x, y, k, index, faded=False, small=False):
    vals = TRACES[index]
    xx = np.linspace(-10 if small else -13, 10 if small else 13, len(vals))
    pts = [(x + u, y - (3.9 if small else 4.7) * v) for u, v in zip(xx, vals)]
    line(pts, PAL[k], 0.87, z=5, opacity=0.53 if faded else 1)


def motif(cx, cy, kind, rho):
    pair = kind == "CD"
    k, h = ("D", "C") if kind == "CDD" else ("C", "D")
    group(cx, cy, PAIR if pair else TRI, 1, 0.46)
    for side in (-1, 1):
        faded = pair and side == 1
        x = cx + side * 19.5
        person(x, cy - 6.5, k, 5.65, k, faded=faded)
        trace(x, cy - 20, k, 0 if side == -1 or rho == 1 else 1, faded)
    person(cx, cy + 14, h, 5.65, h)
    trace(cx, cy + 2.4, h, 2, small=True)


def mean_bar(x, y, prob):
    width = 53.0
    txt(x, y - 6.0, f"{prob:.1%}", 9.4, weight="bold")
    left = x - width / 2
    cut = left + width * prob
    rect(left, y + 2.5, width, 5.4, D)
    rect(left, y + 2.5, width * prob, 5.4, C)
    line([(cut, y + 2.5), (cut, y + 7.9)], WHITE, 0.50, z=3)


def contrast(x, y, kind):
    X = x + 69.0
    for k, row in enumerate((y, y + 65)):
        motif(x, row, kind, k)
        mean_bar(X, row, G[k][kind])
    delta = (G[1][kind] - G[0][kind]) * 100
    arrow((X - 21, y + 14), (X - 21, y + 49), PAL["line"], 0.67, 4.4, 3.6)
    change = "0 pp" if not delta else f"{delta:+.2f} pp".replace("-", "−")
    txt(
        X + 5,
        y + 31,
        change,
        7.8,
        INK if not delta else (C if delta > 0 else D),
        weight="bold" if delta else "normal",
    )


def comparison():
    start("b")
    txt(20, 109.5, "Two competitors", 8.6, ha="left", weight="bold")
    for rho, cy in enumerate([148, 213]):
        txt(5, cy - 5, "Shared" if rho else "Independent", 7.8, ha="left")
        txt(5, cy + 7, rf"$\rho={rho}$", 8.8, ha="left")
    txt(176, 109.5, "Mean C share", 7.7, GRAY)
    contrast(107, 148, "CD")
    start("c")
    txt(238, 109.5, "Three competitors", 8.6, ha="left", weight="bold")
    txt(W - 5, 109.5, r"Equal payoffs  ·  Gaussian responses, $\sigma^2 v=1$", 7.7, GRAY, ha="right")
    contrast(259, 148, "CCD")
    contrast(414, 148, "CDD")


# d. Discrete weights and the concavity of the C share
def distributions():
    # Two aligned mass functions for the total weight of the two C individuals.
    xpos = {2: 41, 4: 96, 6: 151}
    txt(8, 334, "Probability", 8.1, rot=90)
    for idx, key in enumerate(("Independent", "Shared")):
        base = 321 + 64 * idx
        color = IND if idx == 0 else SHR
        txt(26, base - 43, key, 7.9, ha="left", col=color, weight="bold")
        line([(26, base), (166, base)], GRAY, 0.58)
        for x, p in zip((2, 4, 6), B[key]["p"]):
            xx = xpos[x]
            if p:
                high = base - 45 * float(p)
                line([(xx, base), (xx, high)], color, 1.28)
                point(xx, high, key, 3.5)
                txt(xx, high - 9.2, str(p), 7.4)
            else:
                txt(xx, base - 8, "0", 7.4, GRAY)
            if idx == 1:
                line([(xx, base), (xx, base + 2.5)], INK, 0.56)
                txt(xx, base + 9, str(x), 7.4)
    txt(96, 407, r"Total C weight, $S_C$", 8.2)


def concavity():
    # Plot in true data coordinates. The two means at x=4 must both lie
    # below the function value there. No jitter is used.
    x0, x1, y0, y1 = 227, W - 11, 385, 280
    xx = lambda s: x0 + (x1 - x0) * (s - 1.75) / 4.5
    yy = lambda q: y0 - (y0 - y1) * (q - 0.44) / 0.34
    xxm = xx(4)
    line([(x0, y1), (x0, y0), (x1, y0)], INK, 0.72)
    for x in range(2, 7):
        line([(xx(x), y0), (xx(x), y0 + 2.6)], INK, 0.63)
        txt(xx(x), y0 + 9, str(x), 7.4)
    for q in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        line([(x0 - 2.7, yy(q)), (x0, yy(q))], INK, 0.63)
        txt(x0 - 5.5, yy(q), f"{q:.2f}", 7.3, ha="right")
    txt(x0 - 30, (y0 + y1) / 2, "Cooperator share, $Q$", 8.2, rot=90)
    txt((x0 + x1) / 2, 407, r"Total C weight, $S_C$", 8.2)
    xs = np.linspace(2, 6, 201)
    path = np.stack((xx(xs), yy(share(xs))), axis=1)
    poly(path, POOL, z=1, alpha=0.32)
    lo, hi = xx(2), xx(6)
    line([(lo, yy(share(2))), (hi, yy(share(6)))], GRAY, 0.87, dash=(3.2, 2.2))
    line([(xxm, yy(share(4))), (xxm, y0)], PAL["line"], 0.65, dash=(2, 2))
    x = np.linspace(1.75, 6.25, 401)
    # Only the observed range from the example and small margins are displayed.
    line(list(zip(xx(x), yy(share(x)))), INK, 1.43, z=4)
    for s in (2, 4, 6):
        disc(xx(s), yy(share(s)), 2.3, WHITE, INK, 0.9, z=5)
    txt(xxm, 289, r"$Q(4)=2/3$", 9.3)
    line([(xxm, 297), (xxm, yy(share(4)) - 3.6)], GRAY, 0.6)
    txt(237, 298, r"$Q(S_C)=\dfrac{S_C}{S_C+2}$", 10.2, ha="left")
    for i, key in enumerate(["Independent", "Shared"]):
        mu = B[key]["eq"]
        y = yy(float(mu))
        color = IND if not i else SHR
        point(xxm, y, key, 2.8)
        dest = 336 + i * 23
        lead = [(xxm + 3.7, y), (xxm + 22, y), (xxm + 15, dest), (xxm + 32, dest)]
        bezier(lead, WHITE, 2.45, z=4)
        bezier(lead, color, 0.78, z=5)
        txt(xxm + 36, dest, key, 8.0, color, ha="left")
        txt(x1 - 11, dest, str(mu), 8.4, color, ha="right", weight="bold")


def illustrate():
    start("d")
    txt(20, 258.5, "Equal mean weight, different mean shares", 8.6, ha="left", weight="bold")
    for xx, who in zip((256, 266, 276), "CCD"):
        person(xx, 258.5, who, 3.9)
    txt(
        W - 5,
        258.5,
        r"Each C draws 1 or 3 with equal probability  ·  $W_D=2$  ·  $\mathrm{E}[S_C]=4$",
        7.65,
        GRAY,
        ha="right",
    )
    distributions()
    concavity()


def compose():
    global fig
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    update()
    comparison()
    illustrate()


def write_data(folder):
    with (folder / "Gaussian_shares.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(
            [
                "contest",
                "rho_within",
                "expected_C_share",
                "expected_D_share",
                "change_in_C_share_percentage_points",
                "log_weight_variance",
                "cross_correlation",
            ]
        )
        for k in ("CD", "CCD", "CDD"):
            for rho in (0, 1):
                q = G[rho][k]
                wr.writerow(
                    [k, rho, round(q, 14), round(1 - q, 14), round(100 * (q - G[0][k]), 12), 1, 0]
                )
    with (folder / "Discrete_weights.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["case", "S_C", "probability", "Q_given_S_C", "mean_S_C", "mean_Q"])
        for key, row in B.items():
            for s, mass in zip((2, 4, 6), row["p"]):
                wr.writerow([key, s, float(mass), float(share(F(s))), float(row["ew"]), float(row["eq"])])


if __name__ == "__main__":
    verify()
    folder = Path.cwd()
    compose()
    fig.savefig(folder.parents[1] / "figures" / "Fig1.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    write_data(folder)
