"""Compare recalculated values with Source Data, including missing roots and labels."""
import csv
from io import StringIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "analysis" / "results"


def compare(text, path, projection=None, tolerance=1e-10):
    original = np.array(list(csv.reader(StringIO(text.strip())))[1:])
    current = np.array(list(csv.reader(StringIO(path.read_text().strip())))[1:])
    if projection:
        current = current[:, projection]
    assert original.shape == current.shape, path
    errors = []
    for left, right in zip(original.T, current.T):
        try:
            a, b = left.astype(float), right.astype(float)
        except ValueError:
            # Some columns contain labels mixed with numeric values.
            assert np.array_equal(left, right), path
            continue
        np.testing.assert_allclose(a,b,atol=tolerance,rtol=1e-9,equal_nan=True,err_msg=path.name)
        if np.isfinite(a).any():
            errors.append(np.nanmax(abs(a-b)))
    return max(errors)


def run(archive):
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
                candidates = [p for p in candidates if ("finite_strength" in str(p)) == ("step3" in ref)]
            if name=="Supplementary_Table_3.txt":
                report.append([name,ref,"Selected roots printed by archive_checks.py", ""])
                continue
            assert len(candidates)==1, ref
            proj = [0,1,2,5,6] if name=="Supplementary_Figure_7.txt" and ref.endswith("intensity_response.csv") else None
            # At the two double roots, roundoff in the discriminant enters as its square root.
            tol = 2e-8 if ref.endswith("figure3_branches.csv") else 1e-10
            error = compare("\n".join(rows), candidates[0], proj, tol)
            report.append([name,ref,str(candidates[0].relative_to(ROOT)),error])
    for f,path in [("finite_sampling.csv","analysis/finite_sampling.csv"),
                   ("Figure_3a_Conditional_Simulation.csv","Figure_3a_Conditional_Simulation.csv"),
                   ("sobol_replicates.csv","analysis/results/sobol_replicates.csv")]:
        err = compare(archive.read(f).decode(),ROOT/path)
        report.append([f,f,path,err])
    name = "Supplementary_Figure_22.txt"
    blocks = archive.read(name).decode().strip().split("\n\n")[1:]
    assert len(blocks)==3
    for block,stem in zip(blocks,["strong","grid","moderate"]):
        path = ROOT/"diagnostics"/(stem+".csv")
        err = compare(block.split("\n",1)[1],path)
        report.append([name,stem,str(path.relative_to(ROOT)),err])
    with (RESULTS/"comparison.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["Source Data","Series","Output or scope","Maximum absolute difference"])
        out.writerows(report)
    print("Numerical table comparisons:",sum(row[-1]!="" for row in report))


if __name__ == "__main__":
    folders = [ROOT,ROOT.parent,ROOT.parent/"Upload"]
    with ZipFile(next(folder/"Source_Data.zip" for folder in folders if (folder/"Source_Data.zip").is_file())) as archive:
        run(archive)
