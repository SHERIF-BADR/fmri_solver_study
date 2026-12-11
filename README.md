# fMRI Logistic-Regression Solver Study

An empirical study of logistic-regression optimization methods for binary task-based fMRI decoding using the Haxby face-versus-house task.

## Research scope

The project compares four scikit-learn solvers:

- `lbfgs`
- `newton-cg`
- `liblinear`
- `saga`

The study investigates solver behavior as training sample size, voxel-feature dimensionality, L2 regularization, numerical conditioning, initialization, and estimator random state vary. Predictive performance and optimization behavior are recorded separately.

**Primary analysis unit:** each subject is modeled independently. Results are reported per subject; the study does not claim generalization to unseen people. Subjects are never combined into a shared voxel-feature matrix.

## Project structure

```text
src/fmri_solver_study/
├── datasets/        # Haxby loading and subject data preparation
├── preprocessing/  # VT masking, run-wise detrending, label alignment, condition selection
├── validation/     # repeated run-held-out splits
├── models/          # reusable sklearn pipeline helper
├── experiments/    # E1-E4 and E6 experiment runner
└── evaluation/     # metrics, conditioning analysis, summaries, plots
scripts/
└── run_full_study.py  # complete experiment orchestrator
notebooks/           # exploratory work and previous results
results/             # generated CSVs, plots, and run manifest
 tests/              # automated tests
```

## Installation

Python 3.10 or newer is required. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Preprocessing

For each requested subject, the pipeline:

1. Fetches the Haxby functional image, VT mask, and behavioral targets.
2. Extracts voxel time series inside the VT mask.
3. Detrends each run independently.
4. Shifts labels by two volumes within each run to approximate the hemodynamic delay.
5. Selects face and house observations.
6. Scales features using training observations only within each validation split.

The two-volume shift is an approximation, not an estimated hemodynamic-response model. Run-wise detrending is currently performed before the outer split, so it uses the complete run signal, including held-out runs; document this as a transductive preprocessing step. High-pass filtering is optional and disabled by default (`high_pass=None`). Spatial smoothing and motion-confound regression are not enabled.

## Validation

The outer validation repeatedly holds out complete runs within each subject. A group represents one subject-run pair. The default is 50 repeated splits with three held-out runs per subject. The same split seed and split-generation procedure are used across solvers and conditions.

Repeated splits overlap and are not independent replicates. Split-level standard deviations and E5 correlations are descriptive; do not treat 50 splits as 50 independent subjects or apply naive independent-sample significance tests.

## Experiments

| ID | Experiment | Default conditions |
|---|---|---|
| E1 | Baseline solver comparison | All four solvers, `C=1` |
| E2 | Training sample size | 3, 5, 7, 8 complete training runs per subject |
| E3 | Feature dimensionality | 10%, 25%, 50%, 75%, 100% nested random voxel subsets |
| E4 | L2 regularization sensitivity | `C = 0.01, 0.1, 1, 10, 100` |
| E5 | Conditioning analysis | Observational correlations between training-design conditioning and solver diagnostics from E1-E4 |
| E6a | Initialization sensitivity | Feature-coefficient initialization norms 0, 0.1, 1, 5; intercept initialized to zero for `lbfgs`, `newton-cg`, `saga` |
| E6b | Estimator random-state sensitivity | Seeds 0, 1, 2, 3, 4 for all four solvers |

E2 selects nested subsets of complete training runs. E3 selects nested feature subsets independently of the labels. E4 is a sensitivity analysis, not nested hyperparameter tuning. E5 is observational and does not establish causation. E6a excludes `liblinear` because scikit-learn's `liblinear` wrapper does not expose warm-start initialization.

## Preprocessing quality control

Run the QC checks independently before launching the full experiment suite:

```powershell
python scripts/run_preprocessing_qc.py --subjects 2
```

The script writes integrity, signal-variance, run-class, label-alignment, outer-split, and representative time-series reports to `results/preprocessing_qc/` by default. It reports warnings without silently removing voxels or observations.

## Run the full study

From the project root, after installation and with access to the Haxby dataset:

```powershell
python scripts/run_full_study.py --subjects 1 2 3 4 5 6
```

Useful options:

```powershell
python scripts/run_full_study.py --subjects 2 --n-splits 50 --test-runs-per-subject 3
python scripts/run_full_study.py --subjects 1 2 3 --results-dir results --data-dir C:\data\nilearn
python scripts/run_full_study.py --subjects 1 2 --skip-initialization --skip-random-state
```

The orchestrator runs E1-E4, E6a, and E6b (unless skipped), then runs E5 using the E1-E4 outputs. It writes split-level CSVs, descriptive summaries, per-subject figures (including paired solver differences), a conditioning-analysis CSV, and a JSON manifest with configuration and software versions. Optional high-pass filtering can be requested with `--high-pass 0.01`; the cutoff must be selected and justified scientifically.

You can also run an individual experiment:

```python
from fmri_solver_study.experiments.runner import run_experiment

results, summary = run_experiment(
    subjects=(2, 3),
    experiment="baseline",
)
```

Supported experiment names are `baseline`, `sample_size`, `feature_dimensionality`, `regularization`, `initialization`, and `random_state`.

## Results interpretation

See [RESULTS_GUIDE.md](RESULTS_GUIDE.md) for the output schema, figure conventions, paired-difference interpretation, and statistical cautions.

## Inspect existing results

```python
from fmri_solver_study.evaluation.visualization import inspect_results

results, summary = inspect_results(
    "results/baseline_metrics_subjects_1_2_3_4_5_6.csv",
    "E1 - Baseline",
)
```

## Tests

```powershell
python -m pytest
```

Unit tests use synthetic arrays and do not download Haxby data. Passing unit tests verifies the tested software behavior; it does not prove that the full real-data study has completed successfully. Run the orchestrator to produce real-data results.

## Interpretation and implementation limitations

- `liblinear` handles its intercept using a synthetic feature that is regularized differently from the intercept treatment in `lbfgs`, `newton-cg`, and `saga`.
- The reported objective is mean binary log loss plus an L2 penalty evaluated at fitted parameters. For `liblinear`, the synthetic intercept penalty is included; the other solvers leave the intercept unpenalized. Objective values therefore reflect this solver-specific parameterization difference.
- `n_iter` is solver-specific and is not a universal unit of computational work.
- Wall-clock timings depend on hardware and system load; interpret them with variability and convergence diagnostics.
- Repeated run-held-out validation estimates generalization to unseen runs from represented subjects, not unseen-subject generalization.
- The primary runner uses dense subject-specific matrices and `StandardScaler(with_mean=True)`, fitted only on the training rows in each split. Test rows never influence centering or scaling.
- Numerical conditioning uses the nonzero singular spectrum of the fold-scaled training design. E5 correlations are descriptive and non-causal.
