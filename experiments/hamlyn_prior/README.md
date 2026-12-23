# Organ prior on Hamlyn surfaces, fixed background

Earlier comparison on the same two Hamlyn surfaces (32 lesion scenes, seed 0, single-hypothesis map) where every
patient's background equals the literature mean. `experiments/hamlyn_final/` is the main result; this folder is
kept because its `surface_truth.npz` is the base that the final ground truth is built from.

| Presses | Dice, no prior | Dice, organ known | RMSE, no prior | RMSE, organ known |
| --- | --- | --- | --- | --- |
| 0 | 0.000 | 0.000 | 0.083 | 0.029 |
| 5 | 0.120 | 0.111 | 0.026 | 0.026 |
| 10 | 0.201 | 0.310 | 0.021 | 0.020 |
| 15 | 0.356 | 0.471 | 0.017 | 0.015 |
| 20 | 0.643 | 0.658 | 0.011 | 0.010 |
| 40 | 0.725 | 0.709 | 0.004 | 0.004 |

When the prior matches the patient it helps at 10–15 presses; the final evaluation shows what happens when it does not.

```
python -m explore.fem_surface_truth --config configs/hamlyn_prior_scenes.yaml --out experiments/hamlyn_prior/surface_truth.npz --workers 5
python -m explore.hamlyn_prior_eval --out experiments/hamlyn_prior/rows.csv --tag gp_straddle_budget --workers 6
python scripts/make_hamlyn_prior_figure.py
```
Surface-truth measurement uses about 2.7 GB of memory per worker. `--policy '{"name": "grid_geodesic"}'` swaps the exploration policy.

Files: `surface_truth.npz` (FEM-measured surface stiffness, log10 Pa), `rows*.csv` (scene × condition × press),
`summary*.csv`, `threshold_sensitivity.csv`.
