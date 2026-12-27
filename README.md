# Scale-dependent selection under correlated environmental responses

## Reproduction

Extract this archive into a writable directory. In a fresh Python 3.14 virtual environment, run the following commands from the directory containing this file.

    python -m pip install -r requirements.txt
    python reproduce.py all

No input files or downloads are needed after installation. The scripts calculate all values from the model. They write new tables to "output/Source_Data" and vector PDFs to "output/figures". To choose another output directory, append "--out results". Repeating a run replaces the generated files at that destination.

| Command | Work performed |
|---|---|
| python reproduce.py main | Calculate and draw Figs. 1–6, including quadrature and backward-equation checks. |
| python reproduce.py supplement | Calculate Supplementary Figs. 1–7 and Tables 1–3. Check the theory and numerical methods in Note 7. |
| python reproduce.py controls | Generate the additional comparisons in Supplementary Notes 3–7. |
| python reproduce.py simulation | Repeat the auxiliary random sampling and scrambled Sobol integrations. |

The four commands are independent. The "all" command runs them in order. Recreate the manuscript by placing the 18 regenerated PDFs in the LaTeX source directory's "figures" folder and following its build instructions.

## Where to find the calculations

- Each script in "figures" calculates one main figure. Common drawing functions are in common.py.
- In "supplement", contests.py covers finite sampling, feedback and fixation. windows.py enumerates discrete environments. composition.py computes covariance contrasts and cost boundaries. small.py checks derivatives in small populations. extend.py evaluates size changes, thresholds and independent sampling.
- founder.py and identities.py check occupation sums, limiting signs and exact identities. founder_sizes.py computes the population scan. check_founder_sizes.py uses a second integration rule and a linear system. sensitivity.py evaluates the derivative with respect to sharing. plots.py and panels.py assemble the supplementary figures.
- In "controls", slopes.py tests predictions at positive intensities. matched.py and by_state.py evaluate the discrete examples. thresholds.py, finite_checks.py and lineage.py check frequency dynamics, finite intensities and the contribution of each count to fixation.

## Reproducibility

Tested on macOS with Python 3.14.7 and the versions in requirements.txt. Allow about 15–25 minutes for a full CPU run and 50 MB for outputs, excluding the Python environment. Runtime varies with hardware. The population scan and the independent quadrature are the longest steps. The driver limits numerical library threads to one. Keep assertions enabled. Arial was used for plotting. A fallback font can change label metrics on other computers.

Parameters and numerical orders are set in the individual scripts. The figures use analytical results and deterministic calculations. The auxiliary simulations in simulation.py use seed 2026 and eight Sobol scrambles with seeds 31001–31008. The random occupation-identity check in founder.py uses seed 1712. The Source Data archive includes a file guide.

Please cite the article and Supplementary Software 1 when using these results.
