# How many competitors does it take to reverse selection?

Run these commands from this folder in a Python 3.14 virtual environment.

```bash
python -m pip install -r requirements.txt
python reproduce.py all
```

Results go to `output/figures/` and `output/Source_Data/`. A full run takes about 15–25 minutes and writes about 50 MB. No input files are needed.

For a partial run, replace `all` with one of the following.

- `main` — Figures 1–6
- `supplement` — Supplementary Figures 1–7 and Tables 1–3
- `controls` — Additional numerical checks
- `simulation` — Monte Carlo and Sobol checks

Use `--out results` to change the output folder. Keep assertions enabled. The scripts include all parameters and seeds. Use Arial to match the manuscript figures.
