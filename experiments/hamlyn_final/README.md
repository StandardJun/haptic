# Final evaluation on Hamlyn surfaces

## Conditions to read first
- Two surfaces only (Hamlyn sequences 14 and 19). Tissue stiffness, lesions and presses are simulated with FEM.
  Only the surface shape and the organ probabilities come from the video.
- Every scene is built as liver tissue. The true organ in the video frames is not labelled.
- For the Hamlyn 14 frame the liver probability is 1.000, so `perception` and `organ_known` coincide there.
  The two conditions differ only on Hamlyn 19 (liver 0.772, other 0.228).
- Background stiffness varies per patient (liver literature mean +0.08, spread ×1.5, 30 % of patients +0.35).
  The prior table is the literature table as is, so its standard deviation is narrow (0.066 log10 Pa).
- Seeds matter (they change the press order). Each scene is run with seeds 0, 1, 2 and averaged; tables report
  the mean ± standard error across scenes.
- The anomaly decision is a threshold on the apparent stiffness ratio, not a learned model.

## Scenes
| Set | Config | Lesion scenes | Lesion-free scenes |
| --- | --- | --- | --- |
| Evaluation | `configs/hamlyn_final_eval.yaml` | 32 (Hamlyn 14: 20, Hamlyn 19: 12) | 16 (10, 6) |
| Threshold selection | `configs/hamlyn_final_threshold.yaml` | 10 (6, 4) | 4 (2 per surface) |

Lesion positions and background draws of the threshold set do not overlap with the evaluation set.
One lesion per scene, radius 4.5 mm, 6× stiffer, top at 1.5 or 3 mm depth. FEM block 40 mm deep, probe radius 3 mm,
indentation 0.5 mm, 40 presses.

## Reproduce
```
python scripts/hamlyn_frame_organs.py            # organ probabilities for the 11 frames -> frame_organs.json (needs SegFormer weights)
python scripts/make_hamlyn_final_configs.py      # the two scene configs and perception/ records
python -m explore.hamlyn_final_eval --truth      # surface_truth.npz
python -m explore.hamlyn_final_eval --config configs/hamlyn_final_threshold.yaml --out experiments/hamlyn_final/threshold --conditions no_prior --seeds 0 1 2
python scripts/select_hamlyn_threshold.py        # picks the threshold; never reads evaluation results
python -m explore.hamlyn_final_eval --config configs/hamlyn_final_eval.yaml --out experiments/hamlyn_final/eval --seeds 0 1 2 --maps results/hamlyn_final/maps_eval
python scripts/summarize_hamlyn_final.py
python scripts/make_hamlyn_final_figures.py      # -> docs/figs/hamlyn_final/
```
432 episodes (48 scenes × 3 conditions × 3 seeds), about 44 min on 9 workers.

## Sanity checks
- The press order does not depend on the threshold: one scene run separately at thresholds 1.03, 1.102 and 1.30
  gave the same order, and Dice from per-threshold maps within one run matched the separate runs exactly.
- Ground truth built by adding the background shift matches direct FEM measurement (30 vertices in 3 scenes,
  difference ≤ 4e-15; lesion-free scenes 23 vertices, ≤ 1e-15).

## Threshold (`threshold/selection.csv`, `selected.json`)
Rule fixed before running: among candidates 1.03–1.30, take the one with the highest 40-press Dice on the threshold
lesion scenes, subject to zero false positives on the threshold lesion-free scenes.
- Selected: **1.05** (threshold-set Dice 0.798; 0.683 at the config default 1.102).
- Cross-surface check: Hamlyn 14 alone gives 1.05, Hamlyn 19 alone 1.04.
- No candidate produced false positives on the threshold lesion-free scenes, so that constraint did not bind.

## Result 1: Dice / false-alarm rate / clean-scene false positives vs. presses (threshold 1.05)
Dice over 32 lesion scenes; false-alarm rate = % of normal vertices marked abnormal (48 scenes);
false positives = lesion-free scenes (of 16) with any abnormal mark in any seed.

| Presses | No prior Dice | FA % | FP | Perception Dice | FA % | FP | Organ known Dice | FA % | FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.000 | 0.00 | 0/16 | 0.000 | 0.00 | 0/16 | 0.000 | 0.00 | 0/16 |
| 1 | 0.000 ± 0.000 | 0.05 ± 0.05 | 1/16 | 0.041 ± 0.011 | 16.6 ± 2.1 | 10/16 | 0.045 ± 0.011 | 18.7 ± 2.1 | 11/16 |
| 5 | 0.181 ± 0.027 | 3.5 ± 0.8 | 0/16 | 0.170 ± 0.024 | 16.4 ± 2.4 | 8/16 | 0.187 ± 0.021 | 21.3 ± 2.5 | 10/16 |
| 10 | 0.384 ± 0.027 | 4.3 ± 0.7 | 0/16 | 0.321 ± 0.033 | 12.7 ± 2.3 | 6/16 | 0.303 ± 0.033 | 15.1 ± 2.5 | 8/16 |
| 20 | 0.617 ± 0.026 | 4.2 ± 0.5 | 0/16 | 0.549 ± 0.031 | 6.6 ± 1.2 | 2/16 | 0.550 ± 0.029 | 6.9 ± 1.3 | 4/16 |
| 40 | 0.780 ± 0.030 | 1.9 ± 0.3 | 0/16 | 0.760 ± 0.030 | 2.9 ± 0.8 | 1/16 | 0.760 ± 0.029 | 3.0 ± 0.8 | 1/16 |

Paired Dice difference (Perception − no prior): 10 presses −0.063 ± 0.030, 20 presses −0.068 ± 0.024, 40 presses −0.020 ± 0.011.
**The organ prior did not help and was worse at 10–20 presses.** False alarms are large only in the prior conditions.

## Result 2: threshold comparison (40 presses)
| Threshold | No prior Dice | FA % | FP | Perception Dice | FA % | FP |
| --- | --- | --- | --- | --- | --- | --- |
| 1.05 (selected) | 0.780 ± 0.030 | 1.9 ± 0.3 | 0/16 | 0.760 ± 0.030 | 2.9 ± 0.8 | 1/16 |
| 1.102 (config default) | 0.710 ± 0.036 | 0.6 ± 0.2 | 0/16 | 0.730 ± 0.035 | 0.9 ± 0.2 | 1/16 |
| Cross-surface (1.04 on 14, 1.05 on 19) | 0.766 ± 0.031 | 2.2 ± 0.4 | 0/16 | 0.741 ± 0.030 | 3.4 ± 1.0 | 3/16 |

Per surface (1.05, no prior, 40 presses): Hamlyn 14 0.860 ± 0.022, Hamlyn 19 0.647 ± 0.053 (the steeper surface is harder).

## Result 3: map RMSE [log10 Pa] (48 scenes, independent of threshold)
| Presses | No prior: all vertices | unpressed | Perception: all | unpressed | Organ known: all |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.167 ± 0.022 | 0.167 ± 0.022 | 0.190 ± 0.027 | 0.190 ± 0.027 | 0.198 ± 0.027 |
| 1 | 0.024 ± 0.002 | 0.024 ± 0.002 | 0.172 ± 0.025 | 0.173 ± 0.025 | 0.188 ± 0.026 |
| 5 | 0.017 ± 0.002 | 0.017 ± 0.002 | 0.127 ± 0.023 | 0.129 ± 0.023 | 0.151 ± 0.024 |
| 10 | 0.013 ± 0.002 | 0.014 ± 0.002 | 0.081 ± 0.018 | 0.083 ± 0.018 | 0.097 ± 0.019 |
| 20 | 0.007 ± 0.001 | 0.008 ± 0.001 | 0.036 ± 0.011 | 0.039 ± 0.011 | 0.040 ± 0.011 |
| 40 | 0.003 ± 0.001 | 0.003 ± 0.001 | 0.027 ± 0.010 | 0.031 ± 0.011 | 0.030 ± 0.010 |

Why the prior hurts: the literature standard deviation for liver (0.066) is narrow. When a patient's background is
far from the literature mean, the map explains the measured difference as a local deviation instead of a background
shift, and unpressed vertices stay near the prior mean. Per-scene 1-press RMSE correlates 1.00 with
|patient background − literature mean| in the organ-known condition. The 20 scenes whose background is off by ≥ 0.15
have 40-press RMSE 0.064; the other 28 have 0.005 (no prior: 0.002 and 0.004).

## Result 4: comparison with simple interpolation (RMSE on unpressed vertices, same presses and measurements)
| Presses | Graph GP (no prior) | Inverse distance | Nearest | Median of measurements | Graph GP (Perception prior) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.024 | 0.020 | 0.020 | 0.020 | 0.173 |
| 5 | 0.017 | 0.017 | 0.020 | 0.019 | 0.129 |
| 10 | 0.014 | 0.014 | 0.017 | 0.019 | 0.083 |
| 20 | 0.008 | 0.011 | 0.012 | 0.018 | 0.039 |
| 40 | 0.003 | 0.012 | 0.008 | 0.011 | 0.031 |

Without a prior the graph GP ties inverse-distance interpolation up to 10 presses and then pulls ahead (about 1/3
of its error at 40). With the Perception prior it is worse than every simple interpolator up to 40 presses.
Press locations are those chosen by the policy on the graph-GP map.

## What the policy chose (`eval/actions.csv`, no prior)
A press is counted as "uncertainty" if it was the highest-uncertainty candidate and "boundary" otherwise.
Boundary share: presses 1–10 42 %, 11–20 76 %, 21–30 97 %, 31–40 100 %.

## Limitations
- The policy searches for a boundary at the prior's anomaly ratio 2.0, while the contrast visible at the surface is
  1.05–1.2× and the reporting threshold is 1.05, so the policy's "boundary" is not the reported boundary.
- Two surfaces, one lesion size/stiffness, two depths. The 16 lesion-free scenes share surfaces and differ only in
  background, so they are not independent; read false positives as n/16.
- Threshold and evaluation scenes share the two surfaces; only the cross-surface row separates them.
- The harmful-prior result is specific to "narrow literature prior + patient-specific background". With background
  equal to the literature mean (see `experiments/hamlyn_prior/`), the prior gave higher Dice at 10–15 presses.

## Files
- `frame_organs.json`, `perception/`: organ probabilities. `surface_truth.npz`: surface stiffness ground truth.
- `threshold/`: rows (`steps.csv`, `thresholds.csv.gz`), `selection.csv`, `selected.json`.
- `eval/`: `steps.csv`, `thresholds.csv.gz`, `summary.csv`, `map_rmse.csv`, `prior_differences.csv`, `actions.csv`, `median_scene.json`.
- Figures: `docs/figs/hamlyn_final/`.
