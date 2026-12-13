"""Check the two finite-sampling thresholds and the fixation crossing."""

from finite_sampling import scan
from fixation import exact_fixation


def main():
    # Population zero denotes the independent-label benchmark.
    data = scan(48, 0.08)
    for population, expected in [(0, 38), (100, 59)]:
        rows = data[data[:, 0] == population]
        crossing = int(rows[rows[:, 2] > 0, 1][0])
        if crossing != expected:
            raise AssertionError((population, crossing, expected))
        print("First positive bias:", population, crossing)

    # The comparison is mixed minus fully shared at N beta = 1.
    curves, residuals = exact_fixation(1000, 1, 61)
    delta = curves["M"] - curves["SS"]
    if not delta[233] < 0 < delta[234]:
        raise AssertionError(delta[233:235])
    print("Fixation differences:", delta[233:235])
    print("Backward equation residuals:", residuals)


if __name__ == "__main__":
    main()
