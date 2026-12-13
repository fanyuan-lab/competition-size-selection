"""Recompute the finite-intensity checks and draw Supplementary Figure 22."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr
from pool import full_pool, large_pool, mixed, small_pool

OUTPUT = Path(__file__).resolve().parents[1] / "diagnostics"
OUTPUT.mkdir(exist_ok=True)


def endpoints(x, sigma, order):
    cov = mixed(x)
    pair, triple = small_pool(x, cov, sigma=sigma, order=order)
    limit = large_pool(x, cov, sigma=sigma, order=order)[0]
    return np.array([pair, triple, limit])


def scan():
    rows = []
    for sigma in np.arange(1, 17) / 4:
        for x in np.arange(50, 96, 2) / 100:
            coarse = endpoints(x, sigma, 320)
            fine = endpoints(x, sigma, 640)
            pair, triple, limit = fine
            gap = min(-pair, pair - triple, limit)
            change = np.max(abs(fine - coarse))
            # A factor two allows for the difference of two computed values.
            assert abs(gap) > 2 * change
            rows.append([x, sigma, *fine, change, gap])
    data = np.array(rows)
    np.savetxt(
        OUTPUT / "grid.csv",
        data,
        delimiter=",",
        comments="",
        header="x,sigma,bias2,bias3,bias_inf,max_change,margin",
    )
    print(
        "positive margins, grid size, max change:",
        sum(data[:, -1] > 0),
        len(data),
        data[:, -2].max(),
    )
    return data


def pool_curve(x, sigma, sizes, name):
    cov = mixed(x)
    coarse = full_pool(x, sizes, cov, sigma=sigma, order=180, step=0.04, extent=65)
    full = full_pool(x, sizes, cov, sigma=sigma, order=260, step=0.025, extent=72)
    cc, dd, cd = cov
    contrast = (1 - x) * dd - x * cc + (2 * x - 1) * cd
    weak = x * (1 - x) * (1 - 1 / sizes) * (-0.04 + sigma**2 * (1 - 2 / sizes) * contrast)
    data = np.column_stack([sizes, full, coarse, weak, full - weak])
    np.savetxt(
        OUTPUT / name, data, delimiter=",", comments="", header="m,full,coarse,linear,residual"
    )
    print(name, "maximum change", max(abs(full - coarse)))
    return data


def plot(data, curve):
    plt.rcParams.update(
        {"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.65), layout="constrained")
    for ax, label in zip(axes.flat, "abcd"):
        ax.text(-0.17, 1.03, label, transform=ax.transAxes, weight="bold", fontsize=11)
    for ax, column, title, color in zip(
        axes.flat,
        [1, 3, 4],
        ["Full bias", "Linear prediction", "Full minus linear"],
        ["#006D82", "#B54E35", "#694F9E"],
    ):
        ax.axhline(0, lw=0.6, color=".45")
        ax.semilogx(curve[:, 0], curve[:, column], color=color, lw=1.55)
        ax.set(xlabel="Pool size, m", ylabel=title, xlim=(2, 512))
        ax.set_xticks([2, 8, 32, 128, 512], [2, 8, 32, 128, 512])
    axes[0, 0].scatter([19], [curve[17, 1]], color="#B54E35", s=15, zorder=3)
    ax = axes[1, 1]
    for positive, color, label in [
        (False, "#CCD4D9", "Other"),
        (True, "#006D82", "Dip and reversal"),
    ]:
        subset = data[(data[:, -1] > 0) == positive]
        ax.scatter(subset[:, 0], subset[:, 1], c=color, s=12, marker="s", label=label)
    ax.set(xlabel="Cooperator frequency, x", ylabel="Noise amplitude, σ", ylim=(0, 4.85))
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=7, handletextpad=0.25)
    fig.savefig(OUTPUT / "Pool_diagnostics.pdf")


if __name__ == "__main__":
    grid = scan()
    strong = pool_curve(0.9, 4.0, np.arange(2, 513), "strong.csv")
    moderate = pool_curve(0.7, 1.0, np.arange(2, 33), "moderate.csv")
    print(strong[[16, 17, 18, 329, 330]])
    print(moderate[[0, 1, 13, 14]])
    # For scores with means -0.04 or 0 and variance one.
    tail = ndtr(-5 + 0.04) + ndtr(-5 - 0.04)
    print("clipping bound per candidate", tail)
    assert moderate[1, 1] + 5 * tail < moderate[0, 1] < -2 * tail
    assert moderate[13, 1] < -15 * tail
    assert moderate[14, 1] > 16 * tail
    plot(grid, strong)
