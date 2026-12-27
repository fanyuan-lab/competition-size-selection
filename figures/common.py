"""Shared drawing functions. Coordinates are points from the upper left."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path as MPath

WIDTH_MM = 183.0
# Convert millimetres to PDF points so the six figures share a physical scale.
W = WIDTH_MM * 72 / 25.4
SANS = next(
    name
    for name in ("Arial", "Liberation Sans", "DejaVu Sans")
    if name in {ft.name for ft in font_manager.fontManager.ttflist}
)
mpl.rcParams.update(
    {
        "font.family": SANS,
        "font.size": 8,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.hinting": "none",
        "path.simplify": False,
        "axes.unicode_minus": True,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
    }
)
# Two hues for the two strategies. Neutral contours delimit competition.
PAL = dict(
    C="#0071BC",
    D="#C1272D",
    Cedge="#104269",
    Dedge="#76191F",
    paper="#FFFFFF",
    ink="#15212B",
    quiet="#465663",
    line="#84939D",
    light="#CAD4DD",
    pool="#DCE7EF",
    extra="#90A2B1",
    blueTint="#E2F0FA",
    redTint="#FBE6E7",
    area="#EFF3F6",
)
INK, GRAY, PALE = (PAL[k] for k in ("ink", "quiet", "light"))
C, D, WHITE, SEA = (PAL[k] for k in ("C", "D", "paper", "pool"))


def txt(
    x,
    y,
    t,
    size=8,
    col=INK,
    ha="center",
    weight="normal",
    rot=0,
    z=8,
    alpha=1,
    style="normal",
    spacing=1.1,
):
    return plt.gca().text(
        x,
        y,
        t,
        ha=ha,
        va="center",
        rotation=rot,
        fontsize=size,
        color=col,
        weight=weight,
        linespacing=spacing,
        style=style,
        clip_on=False,
        zorder=z,
        alpha=alpha,
    )


def line(points, col=INK, lw=0.7, dash=None, z=2, opacity=1):
    pts = np.asarray(points)
    (a,) = plt.gca().plot(
        *pts.T,
        color=col,
        lw=lw,
        ls="-" if not dash else (0, dash),
        zorder=z,
        alpha=opacity,
        clip_on=False,
        solid_joinstyle="round",
    )
    return a


def disc(x, y, r, fc, ec="none", lw=0, z=4, alpha=1):
    return plt.gca().add_patch(
        Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha, clip_on=False)
    )


def poly(pts, fc, ec="none", lw=0, z=3, alpha=1):
    return plt.gca().add_patch(
        Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, joinstyle="round", zorder=z, alpha=alpha)
    )


def bezier(pts, col=INK, lw=0.7, z=3, alpha=1):
    path = MPath(pts, [MPath.MOVETO] + [MPath.CURVE4] * 3)
    return plt.gca().add_patch(
        PathPatch(path, fc="none", ec=col, lw=lw, zorder=z, alpha=alpha, capstyle="round")
    )


def arrow(p1, p2, col=INK, lw=0.75, head=5, wide=3.9, control=None, z=3):
    """Narrow, notched arrowhead. The shaft stops inside the head."""
    end = np.asarray(p2, float)
    # For a curved shaft, the last control point sets the arrowhead direction.
    v = end - np.asarray(control[-1] if control else p1)
    v /= np.linalg.norm(v)
    right = np.array([-v[1], v[0]]) * (wide / 2)
    neck = end - v * 0.74 * head
    if control:
        bezier([p1, *control, neck], col, lw, z)
    else:
        line([p1, neck], col, lw, z=z)
    poly([end, end - v * head + right, neck, end - v * head - right], col, z=z + 0.1)


def blob(pts, color=SEA, opacity=0.44, z=1, stroke="none", pattern="solid", lw=0.7):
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
    return plt.gca().add_patch(
        PathPatch(
            path, facecolor=color, edgecolor=stroke, linestyle=pattern, lw=lw, alpha=opacity, zorder=z
        )
    )


def person(x, y, k, r=6.0, label=True):
    if k == "either":
        disc(x, y, r, PAL["extra"], GRAY, 0.48)
        return
    disc(x, y, r, PAL[k], PAL[k + "edge"], 0.55)
    if label:
        txt(x, y + 0.25, k, 7.0, WHITE, weight="bold")


def rect(x, y, w, h, fc, z=2):
    return poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc, z=z)


def sign_color(y):
    return C if y > 0 else D if y < 0 else INK
