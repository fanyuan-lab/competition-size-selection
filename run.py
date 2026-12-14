"""Execute the selected reproduction workflow from any working directory."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
QUICK = ["analysis/independent", "analysis/verify", "analysis/controls", "analysis/regression"]
FULL = QUICK + [
    "analysis/panels", "analysis/supplement", "analysis/scans", "analysis/finite_sampling",
    "analysis/compute_cyclic", "analysis/matched", "analysis/multistrategy",
    "analysis/check_multistrategy", "analysis/compute_finite_strength",
    "analysis/compute_fixation", "analysis/check_overlap",
    "analysis/pool_diagnostics", "Code/simulate_figure3a", "analysis/noise_controls",
    "analysis/archive_checks", "analysis/compare", "analysis/derived", "redraw",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["quick", "full", "figures"])
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so that convergence checks are enabled.")
    if args.mode != "quick":
        from analysis.compare import preflight
        preflight()
    jobs = {"quick": QUICK, "full": FULL, "figures": ["redraw"]}[args.mode]
    for job in jobs:
        start = time.monotonic()
        subprocess.run([sys.executable, str(ROOT / (job + ".py"))], cwd=ROOT, check=True)
        print(f"Completed {job} in {time.monotonic()-start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
