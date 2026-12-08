import subprocess
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
for number in range(1,7):
    subprocess.run([sys.executable,str(root/"Code"/f"make_figure{number}.py")],cwd=root,check=True)
