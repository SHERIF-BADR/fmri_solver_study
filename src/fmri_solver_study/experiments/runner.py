
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    confusion_matrix,
)

from fmri_solver_study.datasets.multi_subject import (
    preprocess_subjects,
    combine_subjects,
)

from fmri_solver_study.validation.splitting import (
    create_outer_splits,
)


SOLVERS = (
    "lbfgs",
    "newton-cg",
    "liblinear",
    "saga",
)


def calculate_metrics(y_true, predictions, probabilities):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    if len(np.unique(y_true)) == 2:
        auc = roc_auc_score(y_true, probabilities)
    else:
        auc = np.nan

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": auc,
        "log_loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1],
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def build_feature_slices(subject_data):
    feature_slices = {}
    start = 0

    for subject_id, (X, _, _) in subject_data.items():
        stop = start + X.shape[1]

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
    rng = np.random.default_rng(random_state)

    selected_indices = []

    for subject_id in np.unique(subject_ids):
        subject_train_indices = train_indices[
            subject_ids[train_indices] == subject_id
        ]

        available_groups = np.unique(
            groups[subject_train_indices]
        )

        if len(available_groups) < runs_per_subject:
            raise ValueError(
                f"Subject {subject_id} has only "
                f"{len(available_groups)} available training runs."
            )

        selected_groups = rng.permutation(
            available_groups
        )[:runs_per_subject]

        selected = subject_train_indices[
            np.isin(
                groups[subject_train_indices],
                selected_groups,
            )
        ]

        selected_indices.extend(selected)

    return np.sort(np.asarray(selected_indices, dtype=int))


def select_features(
    feature_slices,
    fractions,
    random_state,
):
    rng = np.random.default_rng(random_state)

    selected_features = {}

    for subject_id, (start, stop) in feature_slices.items():
        n_features = stop - start

        permutation = rng.permutation(n_features)

        selected_features[subject_id] = {}

        for fraction in fractions:
            n_selected = max(
                1,
                int(round(fraction * n_features)),
            )

            selected_features[subject_id][fraction] = np.sort(
                permutation[:n_selected]
            )

    return selected_features


def scale_fold(
    X,
    subject_ids,
    feature_slices,
    train_indices,
    test_indices,
    selected_features,
):
    X_train_blocks = []
    X_test_blocks = []

    for subject_id, (start, stop) in feature_slices.items():

        local_features = selected_features[subject_id]
        columns = start + local_features

        subject_train_mask = (
            subject_ids[train_indices] == subject_id
        )

        if not np.any(subject_train_mask):
            raise ValueError(
                f"No training observations for subject {subject_id}."
            )

        scaler = StandardScaler(with_mean=False)

        X_subject_train = X[
            train_indices[subject_train_mask]
        ][:, columns]

        scaler.fit(X_subject_train)

        X_train_blocks.append(
            scaler.transform(
                X[train_indices][:, columns]
            )
        )

        X_test_blocks.append(
            scaler.transform(
                X[test_indices][:, columns]
            )
        )

    X_train_scaled = hstack(
        X_train_blocks,
        format="csr",
    )

    X_test_scaled = hstack(
        X_test_blocks,
        format="csr",
    )

    return X_train_scaled, X_test_scaled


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
):
    model = LogisticRegression(
        solver=solver,
        C=C,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)

        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - start_time

    convergence_warning = any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    )

    start_time = time.perf_counter()

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    prediction_time = time.perf_counter() - start_time

    n_iter = int(np.max(model.n_iter_))

    metrics = calculate_metrics(
        y_test,
        predictions,
        probabilities,
    )

    metrics.update({
        "fit_time": fit_time,
        "prediction_time": prediction_time,
        "n_iter": n_iter,
        "convergence_warning": convergence_warning,
        "converged": (
            not convergence_warning and n_iter < max_iter
        ),
        "coefficient_norm": float(
            np.linalg.norm(model.coef_)
        ),
    })

    return metrics, predictions, probabilities


def run_condition(
    records,
    experiment,
    condition_name,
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
):
    X_train, X_test = scale_fold(
        X=X,
        subject_ids=subject_ids,
        feature_slices=feature_slices,
        train_indices=train_indices,
        test_indices=test_indices,
        selected_features=selected_features,
    )

    y_train = y[train_indices]
    y_test = y[test_indices]

    for solver in solvers:

        metrics, predictions, probabilities = evaluate_solver(
            solver=solver,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            C=C,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        )

        common = {
            "experiment": experiment,
            "condition": condition_name,
            "split": split_number,
            "solver": solver,
            "n_train": len(train_indices),
            "n_test": len(test_indices),
            "n_features": X_train.shape[1],
        }

        records.append({
            **common,
            **metrics,
            "scope": "pooled",
            "subject_id": None,
        })

        for subject_id in np.unique(subject_ids[test_indices]):

            subject_mask = (
                subject_ids[test_indices] == subject_id
            )

            subject_metrics = calculate_metrics(
                y_test[subject_mask],
                predictions[subject_mask],
                probabilities[subject_mask],
            )

            records.append({
                **common,
                **subject_metrics,
                "scope": "subject",
                "subject_id": subject_id,
                "n_test": int(np.sum(subject_mask)),
            })


def run_experiment(
    subjects=(2,),
    experiment="sample_size",
    n_splits=50,
    test_runs_per_subject=3,
    random_state=42,
    C=1.0,
    max_iter=3000,
    tol=1e-4,
    solvers=SOLVERS,
    data_dir=None,
    results_dir="results",
):
    subjects = tuple(subjects)
    solvers = tuple(solvers)

    if not subjects:
        raise ValueError("At least one subject must be selected.")

    if experiment == "sample_size":
        conditions = (3, 5, 7, 8)

    elif experiment == "feature_dimensionality":
        conditions = (0.10, 0.25, 0.50, 0.75, 1.00)

    else:
        raise ValueError(
            "experiment must be 'sample_size' "
            "or 'feature_dimensionality'."
        )

    # Preprocess the selected subjects.
    subject_data = preprocess_subjects(
        subjects=subjects,
        data_dir=data_dir,
    )

    # Combine subjects into a block-diagonal feature matrix.
    X, y, subject_ids, run_ids, groups = combine_subjects(
        subject_data
    )

    # Face = 1, house = 0.
    y = (y == "face").astype(int)

    feature_slices = build_feature_slices(subject_data)

    # Generate outer splits once.
    # All conditions and solvers share the same test sets.
    outer_splits = create_outer_splits(
        groups=groups,
        subject_ids=subject_ids,
        n_splits=n_splits,
        test_size=test_runs_per_subject,
        random_state=random_state,
    )

    records = []

    for split_number, (base_train_indices, test_indices) in enumerate(
        outer_splits
    ):

        split_seed = random_state + split_number

        if experiment == "sample_size":

            selected_features = {
                subject_id: np.arange(stop - start)
                for subject_id, (start, stop)
                in feature_slices.items()
            }

            for runs_per_subject in conditions:

                train_indices = select_training_runs(
                    train_indices=base_train_indices,
                    groups=groups,
                    subject_ids=subject_ids,
                    runs_per_subject=runs_per_subject,
                    random_state=split_seed,
                )

                condition_name = (
                    f"{runs_per_subject}_training_runs_per_subject"
                )

                run_condition(
                    records=records,
                    experiment=experiment,
                    condition_name=condition_name,
                    split_number=split_number,
                    X=X,
                    y=y,
                    subject_ids=subject_ids,
                    feature_slices=feature_slices,
                    train_indices=train_indices,
                    test_indices=test_indices,
                    selected_features=selected_features,
                    solvers=solvers,
                    C=C,
                    max_iter=max_iter,
                    tol=tol,
                    random_state=random_state,
                )

        else:

            selected_features = select_features(
                feature_slices=feature_slices,
                fractions=conditions,
                random_state=split_seed,
            )

            for fraction in conditions:

                fraction_features = {
                    subject_id: selected_features[subject_id][fraction]
                    for subject_id in feature_slices
                }

                condition_name = (
                    f"{fraction:.2f}_feature_fraction"
                )

                run_condition(
                    records=records,
                    experiment=experiment,
                    condition_name=condition_name,
                    split_number=split_number,
                    X=X,
                    y=y,
                    subject_ids=subject_ids,
                    feature_slices=feature_slices,
                    train_indices=base_train_indices,
                    test_indices=test_indices,
                    selected_features=fraction_features,
                    solvers=solvers,
                    C=C,
                    max_iter=max_iter,
                    tol=tol,
                    random_state=random_state,
                )

    results = pd.DataFrame(records)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    subject_tag = "_".join(map(str, subjects))

    detailed_path = (
        results_path
        / f"{experiment}_metrics_subjects_{subject_tag}.csv"
    )

    summary_path = (
        results_path
        / f"{experiment}_summary_subjects_{subject_tag}.csv"
    )

    results.to_csv(detailed_path, index=False)

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "log_loss",
        "fit_time",
        "prediction_time",
        "n_iter",
        "coefficient_norm",
    ]

    summary = (
        results
        .groupby(
            ["experiment", "condition", "solver", "scope"],
            dropna=False,
        )[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(summary_path, index=False)

    print(f"Dataset shape: {X.shape}")
    print(f"Subjects: {subjects}")
    print(f"Number of outer splits: {len(outer_splits)}")
    print(f"Detailed results: {detailed_path}")
    print(f"Summary results: {summary_path}")

    return results, summary
