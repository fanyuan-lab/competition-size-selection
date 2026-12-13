"""Redraw the six main figures from the supplied source data."""

from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
for number in range(1, 7):
    script = root / "Code" / f"make_figure{number}.py"
    subprocess.run([sys.executable, str(script)], cwd=root, check=True)
