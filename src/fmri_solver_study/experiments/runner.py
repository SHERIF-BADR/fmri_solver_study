from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from fmri_solver_study.datasets.multi_subject import preprocess_subjects
from fmri_solver_study.validation.splitting import create_outer_splits
from fmri_solver_study.evaluation.visualization import create_summary


SOLVERS = ("lbfgs", "newton-cg", "liblinear", "saga")
DEFAULT_SAMPLE_SIZE_RUNS = (3, 5, 7, 8)
DEFAULT_FEATURE_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)
DEFAULT_REGULARIZATION_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0)
DEFAULT_INITIALIZATION_SCALES = (0.0, 0.1, 1.0, 5.0)
INITIALIZATION_SUPPORTED_SOLVERS = {"lbfgs", "newton-cg", "saga"}
INITIALIZATION_SOLVERS = ("lbfgs", "newton-cg", "saga")


def calculate_metrics(y_true, predictions, probabilities):
    """Calculate binary-classification metrics with face encoded as 1."""
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    auc = (
        roc_auc_score(y_true, probabilities)
        if np.unique(y_true).size == 2
        else np.nan
    )

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": auc,
        "log_loss": log_loss(y_true, probabilities, labels=[0, 1]),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def build_feature_slices(subject_data):
    """Map each subject to its contiguous block of combined features."""
    feature_slices = {}
    start = 0

    for subject_id, (X_subject, _, _) in subject_data.items():
        stop = start + X_subject.shape[1]
        feature_slices[subject_id] = (start, stop)
        start = stop

    return feature_slices


def select_training_runs(
    train_indices,
    groups,
    subject_ids,
    runs_per_subject,
    random_state,
):
    """Select a nested random subset of complete training runs per subject."""
    if not isinstance(runs_per_subject, (int, np.integer)) or runs_per_subject < 1:
        raise ValueError("runs_per_subject must be a positive integer.")

    rng = np.random.default_rng(random_state)
    selected_indices = []

    for subject_id in np.unique(subject_ids):
        subject_train_indices = train_indices[
            subject_ids[train_indices] == subject_id
        ]
        available_groups = np.unique(groups[subject_train_indices])

        if len(available_groups) < runs_per_subject:
            raise ValueError(
                f"Subject {subject_id} has only {len(available_groups)} "
                f"available training runs; {runs_per_subject} requested."
            )

        selected_groups = rng.permutation(available_groups)[:runs_per_subject]
        selected = subject_train_indices[
            np.isin(groups[subject_train_indices], selected_groups)
        ]
        selected_indices.extend(selected.tolist())

    return np.sort(np.asarray(selected_indices, dtype=int))


def select_features(feature_slices, fractions, random_state):
    """Create nested, label-independent feature subsets per subject."""
    rng = np.random.default_rng(random_state)
    selected_features = {}

    for subject_id, (start, stop) in feature_slices.items():
        n_features = stop - start
        permutation = rng.permutation(n_features)
        selected_features[subject_id] = {}

        for fraction in fractions:
            if not 0 < fraction <= 1:
                raise ValueError("Feature fractions must be in (0, 1].")
            n_selected = max(1, int(round(fraction * n_features)))
            selected_features[subject_id][fraction] = np.sort(
                permutation[:n_selected]
            )

    return selected_features


def scale_fold(X, subject_ids, feature_slices, train_indices, test_indices,
               selected_features, return_scales=False):
    """Center and scale features using training observations only."""
    if len(feature_slices) != 1:
        raise ValueError("The primary analysis fits one subject at a time.")
    subject_id = next(iter(feature_slices))
    columns = selected_features[subject_id]
    scaler = StandardScaler(with_mean=True)
    X_train = X[train_indices][:, columns]
    X_test = X[test_indices][:, columns]
    scaler.fit(X_train)
    scaled_train = scaler.transform(X_train)
    scaled_test = scaler.transform(X_test)
    if return_scales:
        return scaled_train, scaled_test, scaler.scale_
    return scaled_train, scaled_test


def calculate_design_conditioning(X_train, train_subject_ids=None, feature_slices=None):
    """Calculate SVD conditioning and record the numerical-rank tolerance."""
    singular_values = np.linalg.svd(np.asarray(X_train), compute_uv=False)
    largest = float(singular_values.max()) if singular_values.size else 0.0
    tolerance = max(X_train.shape) * np.finfo(float).eps * largest
    nonzero = singular_values[singular_values > tolerance]
    if nonzero.size == 0:
        raise ValueError("Training design has numerical rank zero.")
    return {
        "design_condition_number": float(nonzero.max() / nonzero.min()),
        "design_numerical_rank": int(nonzero.size),
        "design_rank_tolerance": float(tolerance),
        "design_largest_singular_value": largest,
        "design_smallest_nonzero_singular_value": float(nonzero.min()),
        "subject_condition_number_min": float(nonzero.max() / nonzero.min()),
        "subject_condition_number_mean": float(nonzero.max() / nonzero.min()),
        "subject_condition_number_max": float(nonzero.max() / nonzero.min()),
    }


def calculate_optimization_diagnostics(model, X_train, y_train, C, solver):
    """Evaluate the solver-specific L2-logistic objective and its gradient.

    The feature penalty is shared. liblinear additionally penalizes its
    synthetic intercept feature at intercept_scaling=1; other solvers do not.
    Values are calculated in the fold-scaled feature coordinates.
    """
    y_train = np.asarray(y_train, dtype=float)
    n_samples = len(y_train)
    coefficients = model.coef_.ravel()
    intercept = float(model.intercept_[0])
    logits = np.asarray(X_train @ coefficients).ravel() + intercept
    probabilities = expit(logits)

    mean_log_loss = np.mean(np.logaddexp(0.0, logits) - y_train * logits)
    regularization = float(np.dot(coefficients, coefficients))
    intercept_scaling = 1.0
    if solver == "liblinear":
        regularization += (intercept / intercept_scaling) ** 2

    penalty = regularization / (2.0 * C * n_samples)
    objective_value = float(mean_log_loss + penalty)

    residual = probabilities - y_train
    gradient_weights = np.asarray(X_train.T @ residual).ravel() / n_samples
    gradient_weights += coefficients / (C * n_samples)
    gradient_intercept = float(np.mean(residual))
    if solver == "liblinear":
        gradient_intercept += intercept / (
            C * n_samples * intercept_scaling**2
        )

    gradient_norm = float(np.sqrt(
        np.dot(gradient_weights, gradient_weights)
        + gradient_intercept**2
    ))

    return {
        "objective_value": objective_value,
        "gradient_norm": gradient_norm,
        "mean_train_log_loss": float(mean_log_loss),
        "l2_penalty": float(penalty),
    }

def evaluate_solver(
    solver,
    X_train,
    y_train,
    X_test,
    y_test,
    C,
    max_iter,
    tol,
    random_state,
    initial_coefficients=None,
    initial_intercept=None,
):
    """Fit one solver and return train/test predictions and diagnostics."""
    if np.unique(y_train).size != 2:
        raise ValueError("Every training fold must contain both classes.")

    model = LogisticRegression(
        solver=solver,
        penalty="l2",
        C=C,
        max_iter=max_iter,
        tol=tol,
        fit_intercept=True,
        class_weight=None,
        intercept_scaling=1.0,
        random_state=random_state,
    )

    if initial_coefficients is not None:
        if solver not in INITIALIZATION_SUPPORTED_SOLVERS:
            raise ValueError(
                f"Solver {solver!r} does not support the requested warm-start initialization."
            )
        model.warm_start = True
        model.classes_ = np.array([0, 1])
        model.coef_ = np.asarray(initial_coefficients, dtype=float).reshape(1, -1)
        model.intercept_ = np.asarray([float(initial_intercept)], dtype=float)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start

    convergence_warning = any(
        issubclass(item.category, ConvergenceWarning) for item in caught
    )

    start = time.perf_counter()
    test_predictions = model.predict(X_test)
    test_probabilities = model.predict_proba(X_test)[:, 1]
    prediction_time = time.perf_counter() - start

    train_predictions = model.predict(X_train)
    train_probabilities = model.predict_proba(X_train)[:, 1]
    n_iter = int(np.max(model.n_iter_))

    optimization = calculate_optimization_diagnostics(
        model, X_train, y_train, C, solver
    )

    diagnostics = {
        **optimization,
        "fit_time": fit_time,
        "prediction_time": prediction_time,
        "n_iter": n_iter,
        "convergence_warning": convergence_warning,
        # A warning is the authoritative sklearn signal. Reaching max_iter
        # without a warning is recorded separately, not automatically failed.
        "max_iter_reached": n_iter >= max_iter,
        "convergence_status": (
            "warning" if convergence_warning else
            "iteration_limit_without_warning" if n_iter >= max_iter else
            "finished_without_warning"
        ),
        "finished_without_warning": not convergence_warning and n_iter < max_iter,
        "coefficient_norm": float(np.linalg.norm(model.coef_)),
        "intercept": float(model.intercept_[0]),
    }

    return (
        model,
        calculate_metrics(y_train, train_predictions, train_probabilities),
        calculate_metrics(y_test, test_predictions, test_probabilities),
        diagnostics,
    )


def run_condition(
    records,
    experiment,
    condition_name,
    condition_value,
    split_number,
    X,
    y,
    subject_ids,
    feature_slices,
    train_indices,
    test_indices,
    selected_features,
    solvers,
    C,
    max_iter,
    tol,
    random_state,
    coefficient_store=None,
    initialization_scale=None,
    initialization_seed=None,
    split_random_state=None,
):
    X_train, X_test, feature_scales = scale_fold(
        X=X,
        subject_ids=subject_ids,
        feature_slices=feature_slices,
        train_indices=train_indices,
        test_indices=test_indices,
        selected_features=selected_features,
        return_scales=True,
    )
    y_train = y[train_indices]
    y_test = y[test_indices]
    train_subject_ids = subject_ids[train_indices]
    test_subject_ids = subject_ids[test_indices]
    if split_random_state is None:
        split_random_state = random_state
    scaled_feature_slices = {}
    feature_offset = 0
    for subject_id in feature_slices:
        width = len(selected_features[subject_id])
        scaled_feature_slices[subject_id] = (feature_offset, feature_offset + width)
        feature_offset += width

    design_conditioning = calculate_design_conditioning(
        X_train, train_subject_ids, scaled_feature_slices
    )

    initial_coefficients = None
    initial_intercept = None
    if initialization_scale is not None:
        rng = np.random.default_rng(initialization_seed)
        initial_coefficients = rng.standard_normal(X_train.shape[1])
        norm = np.linalg.norm(initial_coefficients)
        if norm > 0:
            initial_coefficients *= initialization_scale / norm
        else:
            initial_coefficients[:] = 0.0
        initial_intercept = 0.0

    for solver in solvers:
        model, train_metrics, test_metrics, diagnostics = evaluate_solver(
            solver=solver,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            C=C,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            initial_coefficients=initial_coefficients,
            initial_intercept=initial_intercept,
        )

        if coefficient_store is not None:
            # Convert coefficients from fold-scaled coordinates back to the
            # original voxel-intensity coordinates before comparing splits.
            raw_coefficients = model.coef_.ravel() / feature_scales
            coefficient_store.setdefault((condition_name, solver), []).append(
                raw_coefficients.copy()
            )

        common = {
            "experiment": experiment,
            "condition": condition_name,
            "condition_value": condition_value,
            "split": split_number,
            "solver": solver,
            "C": C,
            "n_features": int(X_train.shape[1]),
            "solver_random_state": random_state,
            "split_random_state": split_random_state,
            "initialization_scale": initialization_scale,
            "initialization_seed": initialization_seed,
            **design_conditioning,
        }

        records.append({
            **common,
            **diagnostics,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **test_metrics,
            "scope": "subject_independent",
            "subject_id": next(iter(feature_slices)),
            "n_train": len(train_indices),
            "n_test": len(test_indices),
            "train_face": int(np.sum(y_train == 1)),
            "train_house": int(np.sum(y_train == 0)),
            "test_face": int(np.sum(y_test == 1)),
            "test_house": int(np.sum(y_test == 0)),
        })


def _summarize_results(results):
    return create_summary(results)


def _run_experiment_core(
    subjects=(2,),
    experiment="baseline",
    n_splits=50,
    test_runs_per_subject=3,
    random_state=42,
    C=1.0,
    C_values=DEFAULT_REGULARIZATION_VALUES,
    initialization_scales=DEFAULT_INITIALIZATION_SCALES,
    solver_random_states=(0, 1, 2, 3, 4),
    max_iter=3000,
    tol=1e-4,
    solvers=SOLVERS,
    data_dir=None,
    results_dir="results",
    subject_data=None,
    high_pass=None,
):
    """Run E1-E4 and E6 initialization/random-state sensitivity studies.

    The ``initialization`` experiment warm-starts lbfgs, newton-cg, or saga
    from controlled initial parameter vectors. sklearn's liblinear wrapper
    does not support this. The ``random_state`` experiment varies the
    estimator seed while keeping the outer splits fixed.
    """
    subjects = tuple(subjects)
    solvers = tuple(solvers)

    if not subjects:
        raise ValueError("At least one subject must be selected.")
    if len(set(subjects)) != len(subjects):
        raise ValueError("Subject IDs must be unique.")
    if not solvers:
        raise ValueError("At least one solver must be selected.")
    if not np.isfinite(C) or C <= 0:
        raise ValueError("C must be a finite positive number.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be a finite positive number.")

    if experiment == "baseline":
        conditions = ("baseline",)
    elif experiment == "sample_size":
        conditions = DEFAULT_SAMPLE_SIZE_RUNS
    elif experiment == "feature_dimensionality":
        conditions = DEFAULT_FEATURE_FRACTIONS
    elif experiment == "regularization":
        conditions = tuple(C_values)
        if not conditions or any(not np.isfinite(value) or value <= 0 for value in conditions):
            raise ValueError("C_values must contain finite positive values.")
    elif experiment == "initialization":
        conditions = tuple(initialization_scales)
        if solvers == SOLVERS:
            solvers = INITIALIZATION_SOLVERS
        if not conditions or any(not np.isfinite(value) or value < 0 for value in conditions):
            raise ValueError("initialization_scales must be finite and non-negative.")
        unsupported = set(solvers) - INITIALIZATION_SUPPORTED_SOLVERS
        if unsupported:
            raise ValueError(
                "Custom warm-start initialization is not supported by: "
                + ", ".join(sorted(unsupported))
                + ". Exclude these solvers from this experiment."
            )
    elif experiment == "random_state":
        conditions = tuple(solver_random_states)
        if not conditions or any(not isinstance(seed, (int, np.integer)) for seed in conditions):
            raise ValueError("solver_random_states must contain integer seeds.")
    else:
        raise ValueError(
            "experiment must be 'baseline', 'sample_size', "
            "'feature_dimensionality', 'regularization', 'initialization', or 'random_state'."
        )

    if subject_data is None:
        subject_data = preprocess_subjects(subjects=subjects, data_dir=data_dir, high_pass=high_pass)
    elif set(subject_data) != set(subjects):
        raise ValueError("subject_data keys must match the requested subjects.")

    subject_id = subjects[0]
    X, labels, run_ids = subject_data[subject_id]
    X = np.asarray(X, dtype=float)
    subject_ids = np.full(len(labels), subject_id)
    groups = np.asarray(run_ids)
    if set(np.unique(labels).tolist()) != {"face", "house"}:
        raise ValueError("The combined dataset must contain exactly face and house labels.")
    y = (labels == "face").astype(int)

    feature_slices = {subject_id: (0, X.shape[1])}
    outer_splits = create_outer_splits(
        groups=groups,
        subject_ids=subject_ids,
        n_splits=n_splits,
        test_size=test_runs_per_subject,
        random_state=random_state,
    )
    for split_number, (train_indices, test_indices) in enumerate(outer_splits):
        if np.unique(y[train_indices]).size != 2:
            raise ValueError(
                f"Outer split {split_number} has a training partition missing a class."
            )
        if np.unique(y[test_indices]).size != 2:
            raise ValueError(
                f"Outer split {split_number} has a test partition missing a class."
            )

    records = []
    coefficient_store = {} if experiment != "feature_dimensionality" else None
    full_features = {
        subject_id: np.arange(stop - start)
        for subject_id, (start, stop) in feature_slices.items()
    }

    for split_number, (base_train_indices, test_indices) in enumerate(outer_splits):
        split_seed = random_state + split_number

        if experiment == "sample_size":
            for runs_per_subject in conditions:
                train_indices = select_training_runs(
                    train_indices=base_train_indices,
                    groups=groups,
                    subject_ids=subject_ids,
                    runs_per_subject=runs_per_subject,
                    random_state=split_seed,
                )
                condition_name = f"{runs_per_subject}_training_runs_per_subject"
                run_condition(
                    records, experiment, condition_name, runs_per_subject,
                    split_number, X, y, subject_ids, feature_slices,
                    train_indices, test_indices, full_features, solvers,
                    C, max_iter, tol, random_state, coefficient_store,
                )

        elif experiment == "feature_dimensionality":
            nested_features = select_features(
                feature_slices, conditions, split_seed
            )
            for fraction in conditions:
                chosen = {
                    subject_id: nested_features[subject_id][fraction]
                    for subject_id in feature_slices
                }
                condition_name = f"{fraction:.2f}_feature_fraction"
                run_condition(
                    records, experiment, condition_name, fraction,
                    split_number, X, y, subject_ids, feature_slices,
                    base_train_indices, test_indices, chosen, solvers,
                    C, max_iter, tol, random_state, None,
                )

        elif experiment == "regularization":
            for current_C in conditions:
                condition_name = f"C_{current_C:g}"
                run_condition(
                    records, experiment, condition_name, current_C,
                    split_number, X, y, subject_ids, feature_slices,
                    base_train_indices, test_indices, full_features, solvers,
                    current_C, max_iter, tol, random_state, coefficient_store,
                )

        elif experiment == "initialization":
            for scale in conditions:
                condition_name = (
                    "zero_initialization" if scale == 0
                    else f"random_initialization_norm_{scale:g}"
                )
                run_condition(
                    records, experiment, condition_name, scale,
                    split_number, X, y, subject_ids, feature_slices,
                    base_train_indices, test_indices, full_features, solvers,
                    C, max_iter, tol, random_state, coefficient_store,
                    initialization_scale=scale,
                    initialization_seed=split_seed,
                    split_random_state=random_state,
                )

        elif experiment == "random_state":
            for solver_seed in conditions:
                condition_name = f"solver_seed_{solver_seed}"
                run_condition(
                    records, experiment, condition_name, solver_seed,
                    split_number, X, y, subject_ids, feature_slices,
                    base_train_indices, test_indices, full_features, solvers,
                    C, max_iter, tol, solver_seed, coefficient_store,
                    split_random_state=random_state,
                )

        else:  # E1 baseline
            run_condition(
                records, experiment, "baseline", 1.0,
                split_number, X, y, subject_ids, feature_slices,
                base_train_indices, test_indices, full_features, solvers,
                C, max_iter, tol, random_state, coefficient_store,
            )

    results = pd.DataFrame(records)
    summary = _summarize_results(results)

    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    subject_tag = "_".join(map(str, subjects))
    detailed_path = output_dir / f"{experiment}_metrics_subjects_{subject_tag}.csv"
    summary_path = output_dir / f"{experiment}_summary_subjects_{subject_tag}.csv"
    results.to_csv(detailed_path, index=False)
    summary.to_csv(summary_path, index=False)

    if coefficient_store is not None:
        stability_rows = []
        for (condition_name, solver), coefficient_vectors in coefficient_store.items():
            coefficient_matrix = np.vstack(coefficient_vectors)
            if len(coefficient_matrix) >= 2:
                similarities = cosine_similarity(coefficient_matrix)
                pairwise = similarities[np.triu_indices_from(similarities, k=1)]
            else:
                pairwise = np.asarray([], dtype=float)
            norms = np.linalg.norm(coefficient_matrix, axis=1)
            stability_rows.append({
                "experiment": experiment,
                "condition": condition_name,
                "solver": solver,
                "n_splits": len(coefficient_matrix),
                "mean_pairwise_coefficient_cosine": float(np.mean(pairwise)) if pairwise.size else np.nan,
                "std_pairwise_coefficient_cosine": float(np.std(pairwise)) if pairwise.size else np.nan,
                "mean_coefficient_norm_original_units": float(np.mean(norms)),
                "std_coefficient_norm_original_units": float(np.std(norms)),
            })
        stability = pd.DataFrame(stability_rows)
        stability_path = output_dir / f"{experiment}_coefficient_stability_subjects_{subject_tag}.csv"
        stability.to_csv(stability_path, index=False)
        print(f"Coefficient stability: {stability_path}")

    print(f"Dataset shape: {X.shape}")
    print(f"Subjects: {subjects}")
    print(f"Outer splits: {len(outer_splits)}")
    print(f"Detailed results: {detailed_path}")
    print(f"Summary results: {summary_path}")

    return results, summary


def run_experiment(
    subjects=(2,), experiment="baseline", n_splits=50,
    test_runs_per_subject=3, random_state=42, C=1.0,
    C_values=DEFAULT_REGULARIZATION_VALUES,
    initialization_scales=DEFAULT_INITIALIZATION_SCALES,
    solver_random_states=(0, 1, 2, 3, 4), max_iter=3000, tol=1e-4,
    solvers=SOLVERS, data_dir=None, results_dir="results",
    subject_data=None, high_pass=None,
):
    """Run the requested experiment independently for each subject."""
    subjects = tuple(subjects)
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError("subjects must be a non-empty sequence of unique IDs.")
    if subject_data is None:
        subject_data = preprocess_subjects(
            subjects=subjects, data_dir=data_dir, high_pass=high_pass
        )
    elif set(subject_data) != set(subjects):
        raise ValueError("subject_data keys must match the requested subjects.")

    output_dir = Path(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_frames = []
    stability_frames = []
    for subject_id in subjects:
        results, _ = _run_experiment_core(
            subjects=(subject_id,), experiment=experiment,
            n_splits=n_splits, test_runs_per_subject=test_runs_per_subject,
            random_state=random_state, C=C, C_values=C_values,
            initialization_scales=initialization_scales,
            solver_random_states=solver_random_states, max_iter=max_iter,
            tol=tol, solvers=solvers, data_dir=data_dir,
            results_dir=output_dir,
            subject_data={subject_id: subject_data[subject_id]},
            high_pass=high_pass,
        )
        result_frames.append(results)
        stability_path = output_dir / (
            f"{experiment}_coefficient_stability_subjects_{subject_id}.csv"
        )
        if stability_path.exists():
            stability = pd.read_csv(stability_path)
            stability["subject_id"] = subject_id
            stability_frames.append(stability)

    combined = pd.concat(result_frames, ignore_index=True)
    summary = _summarize_results(combined)
    subject_tag = "_".join(map(str, subjects))
    combined.to_csv(output_dir / f"{experiment}_metrics_subjects_{subject_tag}.csv", index=False)
    summary.to_csv(output_dir / f"{experiment}_summary_subjects_{subject_tag}.csv", index=False)
    if stability_frames:
        pd.concat(stability_frames, ignore_index=True).to_csv(
            output_dir / f"{experiment}_coefficient_stability_subjects_{subject_tag}.csv",
            index=False,
        )
    return combined, summary
