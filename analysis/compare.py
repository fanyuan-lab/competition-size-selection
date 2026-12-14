"""Compare recalculated values with Source Data, including missing roots and labels."""
import csv
import hashlib
from io import StringIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "analysis" / "results"


def validate(archive):
    """Require the complete versioned set of tables, independent of ZIP packaging."""
    lines = (ROOT/"Source_Data.sha256").read_text().splitlines()
    expected = {row[66:]: row[:64] for row in lines}
    names = archive.namelist()
    if len(names) != 35 or len(expected) != 35 or set(names) != set(expected):
        raise ValueError("Missing, unexpected or duplicate Source Data members.")
    for name, digest in expected.items():
        if hashlib.sha256(archive.read(name)).hexdigest() != digest:
            raise ValueError(f"Source table differs from the release: {name}")


def compare(text, path, projection=None, tolerance=1e-10):
    columns = path.read_text().splitlines()[0].split(",")
    if projection:
        columns = [columns[i].replace("full_", "delta_phi_") for i in projection]
    if path.name == "figure3_branches.csv":
        columns = [c+"_interior" if c in ("unstable","stable") else c for c in columns]
    if text.strip().splitlines()[0].split(",") != columns:
        raise ValueError(f"Column mismatch in {path.name}")
    original = np.array(list(csv.reader(StringIO(text.strip())))[1:])
    current = np.array(list(csv.reader(StringIO(path.read_text().strip())))[1:])
    if projection:
        current = current[:, projection]
    if original.shape != current.shape:
        raise ValueError(f"Shape mismatch in {path.name}")
    errors = []
    for left, right in zip(original.T, current.T):
        try:
            a, b = left.astype(float), right.astype(float)
        except ValueError:
            # Some columns contain labels mixed with numeric values.
            np.testing.assert_array_equal(left, right, err_msg=path.name)
            continue
        np.testing.assert_allclose(a,b,atol=tolerance,rtol=1e-9,equal_nan=True,err_msg=path.name)
        if np.isfinite(a).any():
            errors.append(np.nanmax(abs(a-b)))
    return max(errors)


def run(archive):
    validate(archive)
    report = []
    files = list(RESULTS.rglob("*.csv"))
    for name in archive.namelist():
        if not name.endswith(".txt"):
            continue
        for block in archive.read(name).decode("utf-8-sig").split("# Archive source: ")[1:]:
            ref,*rest = block.splitlines()
            rows = []
            for row in rest:
                if row.startswith("#") and rows:
                    break
                if row and not row.startswith("#"):
                    rows.append(row)
            candidates = [p for p in files if p.name == Path(ref).name]
            if len(candidates)>1:
                candidates = [p for p in candidates if ("finite_strength" in p.relative_to(RESULTS).parts) == ("step3" in ref)]
            if len(candidates) != 1:
                raise ValueError(f"Missing or ambiguous result for {ref}")
            proj = [0,1,2,5,6] if name=="Supplementary_Figure_7.txt" and ref.endswith("intensity_response.csv") else None
            # At the two double roots, roundoff in the discriminant enters as its square root.
            tol = 2e-8 if ref.endswith("figure3_branches.csv") else 1e-10
            if name == "Supplementary_Table_3.txt":
                tol = 5.1e-9  # published coordinates rounded to eight decimals
            error = compare("\n".join(rows), candidates[0], proj, tol)
            report.append([name,ref,str(candidates[0].relative_to(ROOT)),error])
    for f,path in [("finite_sampling.csv","analysis/finite_sampling.csv"),
                   ("Figure_3a_Conditional_Simulation.csv","Figure_3a_Conditional_Simulation.csv"),
                   ("sobol_replicates.csv","analysis/results/sobol_replicates.csv")]:
        err = compare(archive.read(f).decode(),ROOT/path)
        report.append([f,f,path,err])
    name = "Supplementary_Figure_22.txt"
    blocks = archive.read(name).decode().strip().split("\n\n")[1:]
    if len(blocks) != 3:
        raise ValueError("Incomplete S22 blocks.")
    for block,stem in zip(blocks,["strong","grid","moderate"]):
        path = ROOT/"diagnostics"/(stem+".csv")
        err = compare(block.split("\n",1)[1],path)
        report.append([name,stem,str(path.relative_to(ROOT)),err])
    if len(report) != 84:
        raise ValueError(f"Expected 84 comparisons, got {len(report)}")
    with (RESULTS/"comparison.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["Source Data","Series","Output or scope","Maximum absolute difference"])
        out.writerows(report)
    print("Numerical table comparisons:",sum(row[-1]!="" for row in report))


def preflight():
    folders = [ROOT,ROOT.parent,ROOT.parent/"Upload"]
    with ZipFile(next(folder/"Source_Data.zip" for folder in folders if (folder/"Source_Data.zip").is_file())) as archive:
        validate(archive)


if __name__ == "__main__":
    folders = [ROOT, ROOT.parent, ROOT.parent/"Upload"]
    with ZipFile(next(p/"Source_Data.zip" for p in folders if (p/"Source_Data.zip").is_file())) as archive:
        run(archive)
