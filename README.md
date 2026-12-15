# Conditional Flow Matching for Airfoil Inverse Design

ENM 5310 (Data-driven Modeling and Probabilistic Scientific Computing) final project, Fall 2026.
Shannon Dooley, University of Pennsylvania.

**Question.** With the same data and model budget, does conditional flow matching (CFM) produce
airfoils that meet prescribed lift and drag targets $(C_L, C_D)$ more reliably than deterministic
regression or design-library retrieval, and how does the guidance weight trade target accuracy
against design diversity?

**Short answer** (3 seeds, typical test targets, all candidates re-scored with NeuralFoil):

| Method | Success per sample | Success best of 32 | Valid geometry |
|---|---|---|---|
| Retrieval (32 nearest training designs) | 95.3% | 97.5% | 100% |
| MSE regression (1 design) | 57.5 ± 1.3% | 57.5 ± 1.3% | 99.0% |
| CFM, w = 1, 32 Euler steps | 64.1 ± 2.2% | 100% | 85.1 ± 3.5% |
| CFM, w = 1, 2 Euler steps | 83.3 ± 3.0% | 100% | 97.5% |

- In sparse regions of target space, regression drops to 26.0% and CFM keeps 55.1% per sample.
- One Euler step of the learned flow returns the conditional mean, which is the regression answer
  (derived in the report, checked in `tests/test_core.py`).
- Retrieval wins on this dataset because a median of 147 distinct training airfoils already meet
  each target. See the report's failure analysis.

## Reproduce everything

```bash
conda env create -f environment.yml
conda activate airfoil-cfm
./run_all.sh
```

`run_all.sh` rebuilds the dataset, runs the toy check, trains 3 seeds of each model, evaluates,
and regenerates every figure and table, in about 3 minutes on a laptop CPU. Results are
deterministic: rerunning from scratch reproduces the report's tables exactly.

## Repository layout

```
configs/            cfm.yaml, regression.yaml (all training hyperparameters)
src/airfoil_cfm/
  geometry.py       CST (Kulfan) surfaces, validity check, shape vectors for diversity
  aero.py           NeuralFoil evaluation at alpha = 4 deg, Re = 1e6
  data.py           loading, splits, normalization (x z-scored; c = (CL, log CD) z-scored)
  models.py         MLP velocity field with null-condition token; MSE regression baseline
  cfm.py            CFM loss, classifier-free guidance, fixed-step Euler/midpoint sampler
  metrics.py        success, validity, failure categories, diversity
scripts/
  01_build_dataset.py   UIUC airfoils -> CST fits -> perturbed copies -> labels -> splits
  02_toy_2d.py          2D two-mode sanity check
  train.py              one model, one seed (early stopping on validation loss)
  evaluate.py           baselines, guidance and step sweeps, region breakdown
  make_figures.py       figures/ and report/tables/
tests/              pytest checks (CST matches AeroSandbox, validity, one-step property)
proposal/           LaTeX source of the project proposal
report/             LaTeX source of the final report (self-contained; upload to Overleaf)
```

`data/` and `results/` are not tracked; `run_all.sh` regenerates them.

## Changes from the proposal

- **NeuralFoil instead of XFOIL** for labels and re-evaluation. NeuralFoil is a neural network
  trained to reproduce XFOIL; its `analysis_confidence < 0.9` is treated as non-convergence. This
  is the main limitation: success is measured by a learned surrogate.
- **18-dimensional CST vector** (8 weights per surface plus leading-edge weight and trailing-edge
  thickness), the parameterization NeuralFoil uses, instead of 16.
- **The "sanity floor" is trivially 100%**: labels are computed from the CST vectors themselves,
  so the representation causes no label error, and every failure is a model failure.
- **Euler solver** for all sampling, so the number of steps equals the number of network
  evaluations.
- The minibatch optimal-transport stretch goal was not attempted.

## References

Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023 ·
Ho & Salimans, *Classifier-Free Diffusion Guidance*, 2022 ·
Kulfan, *Universal Parametric Geometry Representation Method*, J. Aircraft 2008 ·
Sharpe, [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil) and
[AeroSandbox](https://github.com/peterdsharpe/AeroSandbox) ·
Selig, UIUC Airfoil Coordinates Database. Full list in `report/refs.bib`.
