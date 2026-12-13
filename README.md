# Competition size shapes selection under correlated environmental responses

## Reproduce the study

Clone this repository or download and extract its ZIP file. Run the commands below in the directory containing `run.py`. Keep the included `Source_Data.zip` compressed. The code was tested with Python 3.14.7 on macOS arm64.

The Python files and numerical archive match the manuscript software and Source Data. To use the separate journal attachments, unpack Supplementary Software 1 and put Source_Data.zip beside run.py.

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py quick
python run.py full
```

On Windows activate the environment with .venv\Scripts\activate. The direct dependencies are pinned. Tested_environment.txt lists the resolved packages. Numerical results may differ in the last digits depending on BLAS, extended precision and fonts. Keep assertions enabled. No network access is needed after installation. On one Apple silicon computer, allow a few seconds for quick and roughly 1–3 minutes for full. Reserve 1 GB of available memory and 100 MB of working disk beyond the interpreter, libraries and archive. These are planning estimates. No GPU is used.

* quick runs independent small-chain enumeration, neutrality, a Green-function sum, direct versus Laplace integration, founder and cyclic checks, and tests the two sampling thresholds and the finite fixation crossing. It needs no input archive.
* full runs quick, recomputes numerical series, compares them to Source Data, and writes graphics. A failure stops the run. Generated output in this folder is replaced on subsequent runs. The archive remains untouched.
* python run.py figures redraws the six main figures from the distributed values. Use python Code/make_figure2.py for the horizontal second figure alone. Output goes to figures/, SVG/ and PNG_300dpi/. Fonts fall back from Arial to Liberation Sans to DejaVu Sans.
* python analysis/compare.py repeats the data comparison after full. The report is analysis/results/comparison.csv. Numeric columns use absolute tolerance 1e-10 and relative tolerance 1e-9. For the weak branch file alone the absolute tolerance is 2e-8 because of two double roots. Missing roots and categorical labels must agree. The two Table 3 coordinate blocks are checked separately by solving the indicated equations. The report counts tested blocks, not statistically independent samples.

### Additional plots

After the full run, use the first command for S9 and S20. The second command only requires Source Data and can be run independently.

```
python analysis/draw_overlap.py
python analysis/draw_checks.py
```

The full run draws S3 and S22. The second command writes 18 supplementary plots to checks/ for S1, S2, S4–S8, S10–S19 and S21. Each plot reads the matching Supplementary_Figure_i.txt. These figures reproduce the numerical panels in a new layout. For S16d ten boundary cells are masked. For S18d the plotted values of χ are 0.5, 1 and 2. The archive also contains 0.25 and 4. S19c uses the first positive frequency for the inset. The retained publication artwork differs in typography and styling. Use the numerical comparisons to test the calculations.

## Inputs, scales and outputs

Parameters are explicit in each script. The paper and captions define the intervention for each panel. Unless marked otherwise, C and D denote candidate types, x is the C frequency, m the number of candidates and N the population size. N=0 in finite_sampling.csv flags independent labels. In a finite population the target is independent of the candidate pool and the candidate sample is without replacement. Full kernels use numerical quadrature of normalized shares. Deterministic curves have no sampling error bars.

The file Figure_i.txt or Supplementary_Figure_i.txt in Source_Data.zip holds each figure's input tables and transformations. Only lines starting with # are comments. The source names in comments identify series, including historical names. No original folder tree is needed. Numerical outputs are under analysis/results/, except for analysis/finite_sampling.csv, diagnostics/ and the Figure 3a sample in the root. Keep distinct files in their original subdirectories. Some names recur across experiments.

| Figure | Calculation under analysis/ unless specified | Scope |
|---|---|---|
| 1 | panels.py and Code/make_figure1.py | Matched recruitment, explanatory drawings and analytical factors |
| 2 | panels.py and Code/make_figure2.py | Constrained loading region and triple recruitment |
| 3 | Code/simulate_figure3a.py, scans.py, finite_sampling.py | Conditional samples, large-pool expansion, intensity scan and separate finite sampling example |
| 4 | panels.py and Code/make_figure4.py | Full and weak critical costs, phase grid and ceiling |
| 5 | compute_cyclic.py, controls.py | Trajectories, stability threshold and independent overlap control |
| 6 | scans.py, fixation.py, matched.py | Weak response, full finite chains, joint limit and founder boundary |
| S1, S2 | archive_checks.py | Gradients on archived frequency grids and variance asymmetry |
| S3 | noise_controls.py | Scrambles, means, numerical standard errors and PDF |
| S4, S5 | archive_checks.py | Weak ODE trajectories and branches |
| S6, S7 | archive_checks.py, compute_fixation.py | Finite derivatives, passage and overlap responses |
| S8 | archive_checks.py, independent.py | Triple density, parity control and fourth-order term |
| S9 | compute_fixation.py, check_overlap.py | Intensity and population grids |
| S10–S14 | supplement.py | Ordering, optimum, errors, finite fraction and feedback, stems figS1–figS5 |
| S15 | panels.py | Rare-frequency ratio, stem fig4d |
| S16 | archive_checks.py, compute_finite_strength.py | Full kernels, finite response grid and boundary |
| S17, S18 | archive_checks.py | Weak and finite branches, decomposition and noise rays |
| S19 | matched.py | Matched finite fixation |
| S20 | archive_checks.py, compute_fixation.py | Basin map and overlap responses |
| S21 | panels.py | Cyclic examples, stems fig5_m3 and fig5_m6 |
| S22 | pool_diagnostics.py | Strong and moderate scans, grid and diagnostics/Pool_diagnostics.pdf |
| Tables 3, 5, 6 | archive_checks.py, controls.py, panels.py | Reported folds and closures, finite three-strategy chain, affine example |

The separate derived.py step checks analytical factors, boundaries, basin grids, and derived contrasts. It treats ten nonhyperbolic cells in S16d separately from the strict regimes. Neither test checks page layout. archive_checks.py reads the abscissae and parameter grids for selected supplementary series. It solves separately for ordinates and prints the fold and closure coordinates. It does not certify absence of other roots. S3, S9, S20 and S22 include supplementary PDF drawing routines. After full, run python analysis/draw_overlap.py to create the S9 and S20 vector PDFs from analysis/results/. Supplementary Tables 1, 2 and 4 are analytical. check_overlap.py consumes outputs of compute_fixation.py.

## Randomness and precision

Figure 3a uses NumPy default_rng(2026) and a separate stream 2027 for horizontal jitter. For a different numerical seed and display seed one larger, run python Code/simulate_figure3a.py alternate.csv --seed 42. Each of 52 sizes has 120 pools conditional on both labels being present and the shared fields being zero. Display offsets never enter the calculations.

S3 uses seeds 31001 through 31008. Each scramble contributes 16384 Gaussian vectors paired with their negatives for each composition. The same points are used across the curves within a scramble. Standard errors use eight replicate gradients. sobol_replicates.csv stores these gradients. controls.py uses seed 31009 for algebraic checks. Individual variates are generated in memory. The sample and replicate summaries are the recorded observations.

The shared kernels are pool.py, fixation.py, matched.py and panels.py. The code is calibrated for the stated parameter ranges. Refinement differences measure numerical sensitivity. Retest orders, integration ranges and grid resolution for new regimes. Zero entries at absorbing boundaries and NaN for absent branches have different meanings.

See [CITATION.cff](CITATION.cff) for authorship. No reuse licence has been assigned.
