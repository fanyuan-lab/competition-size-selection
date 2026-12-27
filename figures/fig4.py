"""Figure 4. Trajectories and equilibria with frequency-dependent sharing."""

import csv
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import GRAY, INK, PAL, WHITE, C, D, W, disc, line, poly, rect, txt
from scipy.integrate import solve_ivp

H = 224.0
PANELS = {"a": (0, 0, 244, H), "b": (249, 0, W, H)}
PANEL_NAMES = {
    "a": "Cooperator trajectories from the same initial frequency",
    "b": "Growth interval for frequency-dependent exposure",
}

# Manuscript, Eqs. (6), (7) and the accompanying weak-selection dynamics.
# chi*v=1, u=1, s0=1.36, c=0.11 and eta=1. Only integer m has physical meaning.
COST, S0, X0 = 0.11, 1.36, 0.20
M = tuple(range(2, 29))
END, DT = 70.0, 0.05
TIME = np.arange(round(END / DT) + 1, dtype=float) * DT
# Each result is keyed by (contest size, use feedback).
CASES = ((6, True), (24, True), (6, False))


def alpha(m):
    return (m - 2) / m


def gradient(x, m, feedback=True):
    # The control holds q at 0.5 as the cooperator frequency changes.
    q = x if feedback else 0.5
    return -COST + alpha(m) * q * (1 - S0 * x)


def velocity(x, m, feedback=True):
    """Common clock tau=beta*k/N after k updates. The manuscript's
    size-specific time is t=a_m*tau, where a_m=(m-1)/m.
    """
    return (m - 1) / m * x * (1 - x) * gradient(x, m, feedback)


def equilibria(m):
    """Strict growth interval at q=x. No interval for a nonpositive maximum."""
    a = alpha(m)
    # At equality the two roots coincide and the positive-growth interval has zero width.
    if a <= 4 * S0 * COST:
        return None
    s = sqrt(1.0 - 4 * S0 * COST / a)
    return ((1 - s) / (2 * S0), (1 + s) / (2 * S0))


def trajectory(m, feedback):
    """Classical fourth-order Runge–Kutta integration at a fixed time step."""
    y = np.empty_like(TIME)
    y[0] = X0
    for i in range(1, len(TIME)):
        x = y[i - 1]
        k1 = velocity(x, m, feedback)
        k2 = velocity(x + DT * k1 / 2, m, feedback)
        k3 = velocity(x + DT * k2 / 2, m, feedback)
        k4 = velocity(x + DT * k3, m, feedback)
        y[i] = x + DT * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return y


ROOTS = {m: equilibria(m) for m in M if equilibria(m) is not None}
TRACES = {k: trajectory(*k) for k in CASES}


def g(m, x, fixed=False):
    # The original contrast B=(1-x)*(DD-CD)-x*(CC-CD).
    # omega=0, v*chi=1, kappa=.6 and q=.5 or q=x.
    q = 0.5 if fixed else x
    return -0.11 + (1.0 - 2.0 / m) * ((1.0 - x) * q - x * (0.6**2) * q)


def check_trajectories(OUT):
    a = np.genfromtxt(OUT / "Fig4_trajectories.csv", names=True, delimiter=",")
    tau = a["tau"]
    assert np.allclose(tau, np.linspace(0, 70, 1401))
    for m, fixed, key in [
        (6, False, "x_feedback_m6"),
        (24, False, "x_feedback_m24"),
        (6, True, "x_fixed_half_m6"),
    ]:
        # Integrate on the original size-specific time scale t=a_m*tau.
        t = (1 - 1 / m) * tau
        sol = solve_ivp(
            lambda tt, x: x * (1 - x) * g(m, x, fixed),
            (0.0, t[-1]),
            [0.20],
            t_eval=t,
            method="DOP853",
            rtol=3e-13,
            atol=1e-15,
            max_step=0.5,
        )
        assert sol.success
        err = np.max(abs(sol.y[0] - a[key]))
        assert err < 1e-10 and abs(a[key][0] - 0.2) < 1e-15


def validate_values():
    """Check roots, directions of motion and the change in outcome at the initial frequency."""
    info = dict(
        first_growth_size=min(ROOTS),
        first_growth_from_x0=min(m for m in M if gradient(X0, m) > 0),
        threshold_6=ROOTS[6][0],
        threshold_24=ROOTS[24][0],
        stable_6=ROOTS[6][1],
        stable_24=ROOTS[24][1],
        stable_fixed_6=(1.0 - COST / (0.5 * alpha(6))) / S0,
        final_values={str(k): float(y[-1]) for k, y in TRACES.items()},
    )
    if info["first_growth_size"] != 5 or info["first_growth_from_x0"] != 9:
        raise ValueError("Check parameters and starting frequency.")
    assert ROOTS[6][0] > X0 > ROOTS[24][0] and X0 < ROOTS[24][1]
    assert ROOTS[8][0] > X0 > ROOTS[9][0]
    assert all((velocity(X0, m) > 0) == (m >= info["first_growth_from_x0"]) for m in M)
    info.update(
        threshold_8=ROOTS[8][0],
        threshold_9=ROOTS[9][0],
        neutral_velocity_at_x0=any(velocity(X0, m) == 0 for m in M),
    )
    for m, (lo, hi) in ROOTS.items():
        if max(abs(gradient(r, m)) for r in (lo, hi)) > 1e-14 or not 0 < lo < 0.5 / S0 < hi < 1:
            raise ArithmeticError("Root or stability error")
    for k, y in TRACES.items():
        if not (np.all((y > 0) & (y < 1)) and np.all(np.diff(y) * velocity(X0, *k) > 0)):
            raise ArithmeticError("Nonphysical trajectory")
    return info


CHECKS = validate_values()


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


# Two aligned panels with a single frequency scale
TOP, BOT = 14.0, 189.0
AL, AR = 38.0, 237.0
BL, BR = 276.0, 512.0


def Y(x):
    return BOT - (BOT - TOP) * x / 0.70


def T(t):
    return AL + (AR - AL) * t / END


def B(m):
    return BL + (BR - BL) * (m - M[0] + 0.5) / len(M)


def yaxis(left, right):
    line([(left, TOP), (left, BOT), (right, BOT)], INK, 0.67, z=5)
    for j in range(8):
        y = Y(j * 0.1)
        line([(left - 2.7, y), (left, y)], INK, 0.62, z=5)
        if j in (0, 2, 4, 6):
            txt(left - 5.5, y, "0" if j == 0 else f"{j / 10:.1f}", 7.55, ha="right")


def xticks(xfun, values, strong=()):
    for v in values:
        u = xfun(v)
        c = strong[v] if v in strong else INK
        line([(u, BOT), (u, BOT + 2.8)], c, 0.65, z=5)
        txt(u, BOT + 8.0, str(v), 7.6, c, weight="bold" if v in strong else "normal")


def guide(xa, xb):
    line([(xa, Y(X0)), (xb, Y(X0))], PAL["line"], 0.72, (2.2, 2.15), z=2)


def flow(m, start, end, col, major=False):
    """Vertical phase arrows at integer m. Length has no speed scale."""
    if m not in M or any((end - start) * velocity(x, m) <= 0 for x in np.linspace(start, end, 101)):
        raise ValueError(f"Arrow crosses an equilibrium or has the wrong sign at m={m}")
    px = B(m)
    y0, y1 = Y(start), Y(end)
    orient = 1 if y1 > y0 else -1
    w, h, sw, opacity = (2.52, 6.2, 1.42, 1.0) if major else (1.74, 4.1, 0.8, 0.75)
    line([(px, y0), (px, y1 - h * 0.7 * orient)], col, sw, z=5, opacity=opacity)
    poly(
        [(px, y1), (px - w, y1 - h * orient), (px, y1 - h * 0.8 * orient), (px + w, y1 - h * orient)],
        col,
        z=6,
        alpha=opacity,
    )
    if major:
        disc(px, y0, 2.67, col, WHITE, 0.72, z=7)


def trajectories():
    start("a")
    yaxis(AL, AR)
    xticks(T, range(0, int(END) + 1, 10))
    txt(10, (TOP + BOT) / 2, r"Cooperator frequency, $x$", 8.5, rot=90)
    txt((AL + AR) / 2, BOT + 24.0, r"Rescaled time, $\tau$", 8.5)
    guide(AL, AR)
    for key, colour in [((6, False), GRAY), ((24, True), C), ((6, True), D)]:
        vals = TRACES[key]
        path = np.column_stack((T(TIME[::4]), Y(vals[::4])))
        if key[1]:
            line(path, WHITE, 2.95, z=3)
            line(path, colour, 1.65, z=4)
        else:
            line(path, colour, 1.05, (3.0, 2.65), z=2)
    disc(AL, Y(X0), 2.65, INK, WHITE, 0.62, z=7)

    txt(T(39.0), Y(0.606), r"$m=24,\ q=x$", 9.35, C)
    txt(T(50.0), Y(0.436), r"$m=6,\ q=1/2$", 9.1, GRAY)
    txt(T(42.5), Y(0.134), r"$m=6,\ q=x$", 9.35, D)
    txt(T(18.5), Y(0.236), r"$x_0=0.20$", 8.7, GRAY)
    txt(T(63.0), Y(0.629), rf"$x_+\simeq{ROOTS[24][1]:.3f}$", 8.7, C)
    txt(T(63.0), Y(0.062), r"$x\to 0$", 8.7, D)
    for k, col in [((24, True), C), ((6, True), D)]:
        xf = TRACES[k][-1]
        line([(T(66.5), Y(xf + 0.032)), (T(69.6), Y(xf + 0.009))], col, 0.57)


def branches():
    start("b")
    rect(BL, TOP, BR - BL, BOT - TOP, PAL["redTint"], z=0)
    low = [(B(m), Y(v[0])) for m, v in ROOTS.items()]
    high = [(B(m), Y(v[1])) for m, v in ROOTS.items()]
    # Continuous interpolation via m(x) for ink only. Dots are the integer sizes.
    mid = 0.5 / S0
    x = np.unique(
        np.r_[
            np.linspace(ROOTS[M[-1]][0], ROOTS[M[-1]][1], 421),
            np.array(list(ROOTS.values())).ravel(),
            mid,
        ]
    )
    mplot = 2.0 / (1.0 - COST / (x * (1.0 - S0 * x)))
    guidecurve = np.column_stack((B(mplot), Y(x)))
    poly([(BR, low[-1][1]), *guidecurve, (BR, high[-1][1])], PAL["blueTint"], z=1)
    yaxis(BL, BR)

    first = CHECKS["first_growth_from_x0"]
    xticks(B, [2, 6, first, 12, 16, 20, 24, 28], {6: D, first: INK, 24: C})
    txt((BL + BR) / 2, BOT + 24.0, r"Number of competitors, $m$", 8.5)
    # The dashes on the shared guide are centred on integer sizes.
    for m in M:
        col = C if gradient(X0, m) > 0 else D
        line([(B(m - 0.355), Y(X0)), (B(m + 0.355), Y(X0))], col, 0.85, z=2, opacity=0.72)
    line([(B(first), Y(X0)), (B(first), BOT)], GRAY, 0.62, (1.7, 2.2), z=2, opacity=0.85)
    line(guidecurve[x >= mid], INK, 0.94, z=3)
    line(guidecurve[x <= mid], INK, 0.86, (1.9, 1.6), z=3)
    for m, (lo, hi) in ROOTS.items():
        disc(B(m), Y(lo), 1.50, WHITE, INK, 0.68, z=4)
        disc(B(m), Y(hi), 1.68, INK, WHITE, 0.36, z=4)
    for m, col in ((6, D), (24, C)):
        lo, hi = ROOTS[m]
        disc(B(m), Y(lo), 2.72, WHITE, col, 1.12, z=6)
    flow(6, X0, 0.018, D, True)
    flow(24, X0, ROOTS[24][1] - 0.020, C, True)
    # Away from x_minus, towards x_plus. A single integer size is enough
    # to illustrate both signs, keeping these distinct from the two cases.
    m = 20
    lo, hi = ROOTS[m]
    flow(m, hi + 0.077, hi + 0.017, GRAY)
    flow(m, hi - 0.077, hi - 0.017, GRAY)
    flow(m, lo + 0.023, lo + 0.090, GRAY)
    flow(m, lo - 0.023, lo - 0.090, GRAY)
    txt(B(3.8), Y(ROOTS[6][0]), f"{ROOTS[6][0]:.3f}", 8.35, D, weight="bold")
    txt(B(24), Y(ROOTS[24][0] - 0.044), f"{ROOTS[24][0]:.3f}", 8.35, C, weight="bold")
    txt(B(14.15), Y(0.630), r"Stable coexistence, $x_+$", 8.05)
    txt(B(14.35), Y(0.095), r"Growth threshold, $x_-$", 8.05)
    txt(B(14.15), Y(0.5 / S0), "Cooperator growth", 8.25, C)
    txt(B(3.68), Y(0.093), "Decline", 8.1, D)
    txt(B(4.45), Y(0.5 / S0), rf"$m={min(ROOTS)}$", 8.35, INK, ha="right")
    txt(B(2.45), Y(0.632), r"$q=x$", 8.8, INK, ha="left")
    txt(B(first + 0.05), Y(0.266), rf"$m={first}$", 8.35, C, ha="left")
    line([(B(first), Y(X0) - 1.7), (B(first + 0.9), Y(0.246))], C, 0.65, z=2)
    txt(B(15.1), Y(0.233), r"$x_0=0.20$", 8.70, GRAY)


def compose():
    global fig
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    trajectories()
    branches()


def write_data(folder):
    """Use one column per trajectory and one row per integer contest size."""
    with (folder / "Fig4_trajectories.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["tau", "x_feedback_m6", "x_feedback_m24", "x_fixed_half_m6"])
        for k, t in enumerate(TIME):
            w.writerow([round(t, 8), *(TRACES[case][k] for case in CASES)])
    with (folder / "Fig4_growth_interval.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "m",
                "alpha_m",
                "a_m",
                "x_minus_unstable",
                "x_plus_stable",
                "width",
                "gradient_at_x0",
                "dx_dtau_at_x0",
                "x0_in_growth_interval",
            ]
        )
        for m in M:
            lo, hi = ROOTS.get(m, ("", ""))
            w.writerow(
                [
                    m,
                    alpha(m),
                    (m - 1) / m,
                    lo,
                    hi,
                    hi - lo if m in ROOTS else 0,
                    gradient(X0, m),
                    velocity(X0, m),
                    int(gradient(X0, m) > 0),
                ]
            )


if __name__ == "__main__":
    folder = Path.cwd()
    compose()
    fig.savefig(folder.parents[1] / "figures" / "Fig4.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    write_data(folder)
    check_trajectories(folder)
