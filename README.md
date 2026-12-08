# Competition size shapes selection under correlated environmental responses

Install the primary workflow dependencies with `python -m pip install -r requirements.txt`. Run from the extracted root.

- `python redraw.py` redraws the six main figures from the final source tables. Outputs are written to figures/, SVG/ and PNG_300dpi/.
- `python verify.py` recomputes finite-pool recruitment from composition-specific quadrature and finite-population fixation from the Gaussian recruitment kernel. Population 0 denotes independent labels. Expected first positive biases occur at pool sizes 38 and 59 (N=100); at N=1000 and Nβ=1 the fixation difference crosses between counts 233 and 234.
- `python finite_sampling.py` recomputes the full finite-population sampling comparison. For the moderate-noise experiment x=.75, κ=.55 and σ=1.
- `python Code/simulate_figure3a.py --help` documents the conditional simulation. Seed 2026, 120 pools per size, shared fields fixed at zero, conditional on both strategies being present.
- `python longitudinal_revision/build.py` recalculates the pool-size and fixation scans; `python longitudinal_revision/manuscript/compute_panels.py` computes additional panel inputs. Supplementary source tables are indexed under the final 1–21 numbering in FIGURES.md. Internal numerical scripts retain their original file numbering.
- The historical numerical scripts are provided for provenance. The verified entry points are redraw.py and verify.py. No public release identifier or reuse licence has yet been assigned.

Verification on Darwin arm64, Python 3.14.7: all six final main figures rendered in 12.3 s including cold font cache. Numerical checks took 1.3 s. A temporary copy was run with a fresh virtual environment inheriting installed scientific packages. The fixation differences at j=233 and 234 were -1.10369654e-5 and +3.60565369e-6. Runtime depends on hardware.
