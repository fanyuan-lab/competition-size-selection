"""Recompute the manuscript data and vector figures without reading archived results."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
THREADS = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", nargs="?", default="all", choices=["all", "main", "supplement", "controls", "simulation"]
    )
    parser.add_argument("--out", type=Path, default=CODE / "output", help="Destination for new results")
    args = parser.parse_args()
    out = args.out.resolve()
    if out in (CODE, CODE.parent) or any(
        p in (CODE.parent / "Manuscript", CODE.parent / "Source_Data") for p in (out, *out.parents)
    ):
        parser.error("Choose an output directory outside the supplied manuscript and data.")
    if not __debug__:
        parser.error("Use standard Python without optimisation so numerical checks run.")
    env = dict(
        os.environ,
        MPLBACKEND="Agg",
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(CODE / "supplement"),
    )
    # Limit each child process to one numerical thread for consistent CPU use.
    env.update(dict.fromkeys(THREADS, "1"))
    (out / "figures").mkdir(parents=True, exist_ok=True)

    def run(script, group):
        folder = out / "Source_Data" / group
        folder.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        print(f"Running {script}", flush=True)
        # Set the working directory so each script writes to its own data folder.
        subprocess.run([sys.executable, "-u", str(CODE / script)], cwd=folder, env=env, check=True)
        print(f"Done in {time.monotonic() - start:.1f} s", flush=True)

    if args.task in ("main", "all"):
        for i in range(1, 7):
            run(f"figures/fig{i}.py", f"Fig{i}")
    # Build the tables before running the checks and plots that read them.
    if args.task in ("supplement", "all"):
        for name in (
            "contests",
            "windows",
            "composition",
            "founder_sizes",
            "check_founder_sizes",
            "sensitivity",
            "small",
            "extend",
            "founder",
            "identities",
            "plots",
            "panels",
        ):
            run(f"supplement/{name}.py", "Supplement")
    if args.task in ("controls", "all"):
        for name in ("slopes", "matched", "by_state", "thresholds", "finite_checks", "lineage"):
            run(f"controls/{name}.py", "Notes")
    if args.task in ("simulation", "all"):
        run("simulation.py", "Simulation")


if __name__ == "__main__":
    main()
