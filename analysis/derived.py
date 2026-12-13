"""Check derived panels, including basin grids, using the full-run output."""
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis" / "results"


def panel(z, figure, key):
    prefix = "Supplementary_" if figure.startswith("S") else ""
    raw = z.read(prefix+"Figure_"+figure.lstrip("S")+".txt").decode()
    block = raw.split("# Panel "+key, 1)[1].split("\n\n")[0]
    rows = [s for s in block.splitlines()[1:] if s and not s.startswith("#")]
    return np.loadtxt(StringIO("\n".join(rows)), delimiter=",", skiprows=1, unpack=True)


def check(name, observed, predicted, tol=1e-10):
    error = np.nanmax(np.abs(observed-predicted))
    print(name, "max absolute discrepancy", error)
    np.testing.assert_allclose(observed, predicted, atol=tol, rtol=0, equal_nan=True)


def regimes(h, l, b):
    end = h+l-b
    vertex = np.clip(l/(2*b), 0, 1)
    peak = h+l*vertex-b*vertex**2
    return np.select([(h>0)&(end>0), (h>0)&(end<0), (h<0)&(end>0),
                      (h<0)&(end<0)&(peak>0)], [1, 2, 3, 4], default=0)


def main(z):
    m, alpha, factor = panel(z, "1", "d:")
    check("1d", alpha, 1-2/m)
    check("1d product", factor, (1-1/m)*(1-2/m))
    u, low, high = panel(z, "2", "b: limits")
    check("2b", low, np.maximum(u, .09/u))
    check("2b upper", high, np.ones_like(u))
    points = z.read("Figure_2.txt").decode().split("name,u,w\n")[1].split("\n\n")[0]
    for row, (eta, k) in zip(points.splitlines(), [(.5,.8),(.75,.6),(1.,.3)], strict=True):
        check("2b "+row.split(",")[0], np.array(row.split(",")[1:], float), [eta*k*k,eta])
    k, o = panel(z, "4", "b:")
    check("4b", o, k)
    h, *costs = panel(z, "4", "d:")
    for m, cost in zip((2,3,5,10), costs):
        check("4d", cost, (1-2/m)*np.where(h<=.5,.25,h*(1-h)))
    lam, *interior = panel(z, "6", "c:")
    intensities, *founders = panel(z, "6", "g: scaled")
    for i, strength in enumerate(lam.astype(int)):
        assert strength == intensities[i]
        x, fm, fs = np.loadtxt(DATA/f"fig6_limit_{strength}.csv", skiprows=1, delimiter=",", unpack=True)
        check("6c", np.array(interior)[:,i], np.interp([.15,.6], x, fm-fs))
        for n, vals in zip((100,1000), founders):
            row = np.loadtxt(DATA/f"fig6_N{n}_lambda{strength}.csv", skiprows=1, delimiter=",")[1]
            check("6g", vals[i], n*(row[2]-row[3]))

    p, x0, values = panel(z, "S2", "a:")
    destination = np.full_like(values, np.nan)
    for power in np.unique(p):
        peak = min(1., 1.25*power/(power+1))
        def gradient(x):
            return -.04+.2*x**power*(.8-.64*x)
        if gradient(peak)>0:
            lo = brentq(gradient, 0, peak)
            hi = brentq(gradient, peak, 1)
            destination[(p==power)&(x0>lo)] = hi
    check("S2a", values, destination, 1e-8)
    m, eta, value = panel(z, "S16", "d:")
    r = eta*(m-2)/m
    boundary = (abs(r-.16)<1e-13) | (abs(r-.25)<1e-13)
    print("S16d nonhyperbolic cells", boundary.sum())
    assert boundary.sum() == 10
    assert set(value[boundary & (r<.2)]) == {0}
    assert set(value[boundary & (r>.2)]) <= {3,4}
    predicted = np.select([r>.25, r>.16], [3,4], default=0)
    check("S16d open regimes", value[~boundary], predicted[~boundary])
    u, w, value = panel(z, "S17", "a:")
    check("S17a", value, regimes(u, w-u+1, 1.))
    k, o, value = panel(z, "S17", "b:")
    check("S17b", value, regimes(-.12, .08+.875*(1-o*k)/3, .875*(1+k*k-2*o*k)/3))
    omega, boundary = panel(z, "S18", "c:")
    check("S18c", boundary, .48/omega**2)
    x, half, full = panel(z, "S20", "b:")
    with np.load(DATA/"fixation"/"fixation_results.npz") as base:
        check("S20b x", x, base["base_x"])
        for v, name in [(half,"0.5"), (full,"1")]:
            check("S20b", v, base["base_phi_"+name]-base["base_phi_0"])
    ratio, size = panel(z, "S21", "b:")
    check("S21b", size, np.floor(2/(1-ratio))+1)


if __name__ == "__main__":
    folders = [ROOT, ROOT.parent, ROOT.parent/"Upload"]
    with ZipFile(next(p/"Source_Data.zip" for p in folders if (p/"Source_Data.zip").is_file())) as z:
        main(z)
