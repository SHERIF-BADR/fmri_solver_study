
import numpy as np
from scipy.sparse import block_diag


def combine_subjects(subject_data):
    """
    Combine multiple subjects into one block-diagonal feature matrix.

    Parameters
    ----------
    subject_data : dict
        Maps each subject ID to (X, y, runs), where:
        X    : subject's processed feature matrix
        y    : corresponding labels
        runs : corresponding run IDs

    Returns
    -------
    X_combined : sparse CSR matrix
    y_combined : concatenated labels
    subject_ids : subject ID for every observation
    run_ids : original run ID for every observation
    groups : unique group ID for every subject-run combination
    """

    if not subject_data:
        raise ValueError("No subject data provided.")

    matrices = []
    labels = []
    all_subject_ids = []
    all_run_ids = []

    reference_classes = None

    for subject_id, (X, y, runs) in subject_data.items():

        X = np.asarray(X)
        y = np.asarray(y)
        runs = np.asarray(runs)

        if X.ndim != 2 or y.ndim != 1 or runs.ndim != 1:
            raise ValueError("Invalid dimensions in subject data.")

        if not (X.shape[0] == len(y) == len(runs)):
            raise ValueError(
                f"Observation mismatch for subject {subject_id}."
            )

        classes = set(y.tolist())

        if reference_classes is None:
            reference_classes = classes
        elif classes != reference_classes:
            raise ValueError(
                "All subjects must have the same classification labels."
            )

        matrices.append(X)
        labels.append(y)

        all_subject_ids.append(
            np.full(len(y), subject_id)
        )
        all_run_ids.append(runs)

    X_combined = block_diag(matrices, format="csr")

    y_combined = np.concatenate(labels)
    subject_ids = np.concatenate(all_subject_ids)
    run_ids = np.concatenate(all_run_ids)

    # Each subject-run pair receives a unique group ID.
    group_lookup = {}
    groups = np.empty(len(y_combined), dtype=int)

    for i, (subject_id, run_id) in enumerate(
        zip(subject_ids, run_ids)
    ):
        key = (subject_id, run_id)

        if key not in group_lookup:
            group_lookup[key] = len(group_lookup)

        groups[i] = group_lookup[key]

    return (
        X_combined,
        y_combined,
        subject_ids,
        run_ids,
        groups,
    )
