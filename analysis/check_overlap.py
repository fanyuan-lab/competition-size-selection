"""Check the overlap scan after running compute_fixation.py."""

import json
import numpy as np
import compute_fixation as c

HERE = c.HERE
checks = []
for N in [20, 1000, 3000, 10000]:
    difference = c.approximations(N, 1.0, 1)[1] - c.approximations(N, 1.0, 0)[1]
    j = np.arange(N + 1, dtype=float)
    exact = (2 / 3) * (0.3 / 3) * j * (j * j - 1) * (N - j) / (6 * N * (N - 1) * (N - 2))
    checks.append({"N": N, "max_R_error": float(np.max(abs(difference - exact)))})
rows = []
for N in range(2500, 3020, 20):
    j = round(0.15 * N)
    delta = c.chain(N, 0.01, 1, 25)[j] - c.chain(N, 0.01, 0, 25)[j]
    rows.append([N, delta])
c.save_csv("N_crossover_refinement.csv", ["N", "delta_phi_015"], rows)
crossings = np.flatnonzero(np.array(rows)[:-1, 1] * np.array(rows)[1:, 1] < 0)
brackets = [[rows[t][0], rows[t + 1][0]] for t in crossings]
points = np.genfromtxt(HERE / "representative_points.csv", delimiter=",", names=True)
errors = []
for row in points:
    full = row["phi_w1"] - row["phi_w0"]
    approx = row["cumulative_w1"] - row["cumulative_w0"]
    errors.append(
        {
            "N": int(row["N"]),
            "x0": float(row["x0"]),
            "full_delta": float(full),
            "cumulative_delta": float(approx),
            "absolute_error": float(abs(full - approx)),
        }
    )
grid = np.genfromtxt(HERE / "population_intensity_grid.csv", delimiter=",", names=True)
metadata = {
    "linear_coefficient_checks": checks,
    "N_sign_brackets_integer_step20": brackets,
    "cumulative_effect_errors": errors,
    "grid_min_delta_060": float(grid["delta_060"].min()),
    "grid_max_delta_060": float(grid["delta_060"].max()),
}
(HERE / "additional_checks.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(json.dumps(metadata, indent=2))
