from pathlib import Path
from zipfile import ZipFile
import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PACKAGE = Path(__file__).resolve().parent.parent

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "nc-candidate-recruitment",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.unicode_minus": True,
        "text.color": "#1D242B",
    }
)


def open_data(name):
    """Read the published table without unpacking the source archive."""
    path = PACKAGE / "Source_Data.zip"
    if not path.is_file():
        path = PACKAGE.parent / "Source_Data.zip"
    if not path.is_file():
        path = PACKAGE.parent / "Upload" / "Source_Data.zip"
    if not path.is_file():
        raise FileNotFoundError(
            "Place Source_Data.zip beside redraw.py or in its parent directory."
        )
    with ZipFile(path) as archive:
        return io.StringIO(archive.read(name).decode("utf-8-sig"))


def new_figure(width_mm, height_mm):
    return plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), dpi=300, facecolor="white")


def save_figure(fig, number):
    stem = f"Figure_{number}"
    pdf_name = f"{stem}_Column" if number == 5 else stem
    outputs = [
        (PACKAGE / "figures" / f"{pdf_name}.pdf", {}),
        (PACKAGE / "SVG" / f"{stem}.svg", {}),
        (PACKAGE / "PNG_300dpi" / f"{stem}.png", {"dpi": 300}),
    ]
    for path, options in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, **options)
    plt.close(fig)
