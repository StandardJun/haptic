# HAPTIC

**H**ierarchical **A**nomaly detection via **P**rior-guided **T**actile **I**nference on **C**urved organs

A simulation study of robotic palpation: with a small budget of probe presses, map the stiffness of an organ surface
and find a stiff lesion underneath it. The question we tested is whether a **prior from vision** (which organ is
the camera looking at, and what is normal stiffness for that organ) lets the robot find the lesion with fewer presses.

Team project for *Machine Learning for Mechanical Engineering*, Seoul National University (Fall 2026, 4 people).

<p align="center">
  <img src="docs/figs/hamlyn_final/stiffness_mapping_hamlyn_median.png" width="100%"><br>
  <em>Stiffness map on a surface reconstructed from a laparoscopic video, after 0–40 simulated presses.
  Top: graph-GP mean; bottom: uncertainty. White dots are presses, the dashed circle is the lesion.</em>
</p>

## Pipeline

<p align="center"><img src="docs/figs/hamlyn_final/schematic_overview_hamlyn.png" width="100%"></p>

| Stage | What it does | Code |
| --- | --- | --- |
| **Perception** | SegFormer-B0 segments the organ in a laparoscopic frame and outputs organ-class probabilities; these are combined with literature stiffness values into a per-organ prior. Stereo depth inside the mask gives the 3D surface. | [`perception/`](perception) |
| **Contact physics** | Quasi-static linear-elastic FEM of a tissue block (surface mesh on top, 40 mm deep). Each press gives a force–indentation curve; a Hertz least-squares fit returns the local apparent stiffness, with a homogeneous-tissue press at the same vertex subtracted to remove the effect of shape. | [`contact/`](contact) |
| **Stiffness mapping** | Hierarchical Gaussian process on the mesh graph: `log E(v) = b + g(v)`, a patient-level background `b` plus a local deviation `g` with a graph-Laplacian (spectral) kernel. Gives a mean, an uncertainty and an anomaly probability at every vertex. | [`mapping/graph_gp.py`](mapping/graph_gp.py) |
| **Exploration** | Chooses the next vertex to press. `gp_straddle_budget` trades off uncertainty against closeness to the lesion boundary, and shifts toward the boundary as the remaining budget runs out. | [`explore/policies.py`](explore/policies.py) |

All stages talk through typed contracts ([`haptic/contracts.py`](haptic/contracts.py)) and are selected by name
from YAML configs ([`haptic/registry.py`](haptic/registry.py)), so a mock, an analytic surrogate and the FEM
backend can be swapped without touching the other stages.

## Final evaluation

Two surfaces reconstructed from the [Hamlyn](https://hamlyn.doc.ic.ac.uk/vision/) laparoscopic stereo videos,
48 scenes (32 with one lesion, 16 without), 3 seeds, 40 presses, and three prior conditions:
*no prior*, *Perception prior* (organ probabilities from SegFormer on that frame), and *organ known*.
The anomaly threshold was fixed on 14 separate scenes before the evaluation was run.
Tissue, lesions and presses are simulated; only the surface shape and the organ probabilities come from the video.

<p align="center"><img src="docs/figs/hamlyn_final/hamlyn_final_curves.png" width="85%"></p>

| Presses | Dice, no prior | Dice, Perception prior | Map RMSE, no prior | Map RMSE, Perception prior |
| --- | --- | --- | --- | --- |
| 10 | 0.384 ± 0.027 | 0.321 ± 0.033 | 0.013 | 0.081 |
| 20 | 0.617 ± 0.026 | 0.549 ± 0.031 | 0.007 | 0.036 |
| 40 | **0.780 ± 0.030** | 0.760 ± 0.030 | **0.003** | 0.027 |

Mean ± standard error over scenes; RMSE in log10 Pa. False positives on lesion-free scenes at 40 presses: 0/16 without prior, 1/16 with the Perception prior.

**What we found**

- The tactile loop works: with 40 presses the lesion is recovered at Dice 0.78 with no false positives on clean scenes,
  and the graph GP beats inverse-distance and nearest-neighbour interpolation once more than ~10 presses are available.
- The organ-level prior **did not help**. It improves the map only before the first press. After that, a
  literature prior that is narrow (liver σ = 0.066 in log10 Pa) but wrong for the individual patient keeps the map
  anchored to the population mean, so map error is ~10× larger and detection is worse at 10–20 presses.
- What would help, in our view, is a prior that says **where** to look (e.g. a suspicious region from pre-operative
  imaging) rather than how stiff an organ is on average, together with area contact instead of point presses.

Full tables, threshold selection, sanity checks and limitations: [`experiments/hamlyn_final/README.md`](experiments/hamlyn_final/README.md).

## Repository layout

```
haptic/        contracts (data types, interfaces) and the name → implementation registry
perception/    organ segmentation / classification, organ stiffness priors, surface reconstruction
contact/       tissue backends (mock, analytic surrogate, FEM), Hertz stiffness estimation, interactive viewers
mapping/       hierarchical graph GP and map visualisation
explore/       exploration policies, episode loop, metrics, experiment runners
configs/       experiment configurations (YAML)
experiments/   final results (hamlyn_final, hamlyn_prior) and frozen method bundles used by the FEM pipeline
assets/        Hamlyn 14 surface → FEM block conversion kit, Hamlyn frames and masks
scripts/       figure and table generation
tests/         pytest suite
docs/figs/     figures
```

## Running it

Python 3.11. [uv](https://docs.astral.sh/uv/) is the easiest way to get it.

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements/base.txt -r contact/requirements-fem.txt
pytest -q
```

Quick end-to-end run with the mock backends, then the analytic-surrogate baseline:

```bash
python -m explore.run_episode --config configs/smoke.yaml        # -> results/smoke/
python scripts/make_figures.py --rerun                           # -> results/baseline/
python scripts/view_episode.py --scene 6                         # one scene in 3D (PNG + GIF)
```

Final Hamlyn evaluation (432 FEM episodes, ~45 min on 9 workers). The organ probabilities from SegFormer are
already stored in `experiments/hamlyn_final/perception/`, so this does not need the model weights.

```bash
python -m explore.hamlyn_final_eval --truth
python -m explore.hamlyn_final_eval --config configs/hamlyn_final_threshold.yaml --out experiments/hamlyn_final/threshold --conditions no_prior --seeds 0 1 2
python scripts/select_hamlyn_threshold.py
python -m explore.hamlyn_final_eval --config configs/hamlyn_final_eval.yaml --out experiments/hamlyn_final/eval --seeds 0 1 2
python scripts/summarize_hamlyn_final.py
python scripts/make_hamlyn_final_figures.py
```

Interactive FEM viewer in the browser (served on 127.0.0.1 only):

```bash
python -m contact.interactive_organ --surfaces --open
```

The perception training and benchmarking scripts need PyTorch (`requirements/torch.txt`), the
`requirements/perception-*.txt` extras, and the public datasets below. Trained weights and datasets are not included
in this repository; tests that need them are skipped automatically.

## Team

| | Area |
| --- | --- |
| Kijun Kim ([@StandardJun](https://github.com/StandardJun)), team lead | Stiffness mapping (graph GP), system integration, final evaluation |
| [@jamm2525](https://github.com/jamm2525) | Perception (organ segmentation, priors, surface reconstruction) |
| [@Won-Young-Jang](https://github.com/Won-Young-Jang) | Contact physics (FEM, Hertz estimation) |
| [@suna03](https://github.com/suna03) | Exploration policies and anomaly decision |

This is a cleaned public snapshot of the team's working repository.

## Data

- **Hamlyn Centre laparoscopic video datasets** (Imperial College London): stereo frames and reconstructed surfaces.
- **AMOS** (abdominal CT/MRI multi-organ segmentation): organ meshes for simulation.
- **DSAD** (Dresden Surgical Anatomy Dataset): laparoscopic organ segmentation for perception training.

Please follow each dataset's own license and citation requirements.
