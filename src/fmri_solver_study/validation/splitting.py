import numpy as np
from sklearn.model_selection import GroupShuffleSplit





def create_outer_splits(
    groups,
    subject_ids,
    n_splits=50,
    test_size=3,
    random_state=42,
):
    """
    Generate repeated train/test splits while keeping
    complete runs together within each subject.
    """

    groups = np.asarray(groups)
    subject_ids = np.asarray(subject_ids)

    if groups.ndim != 1 or subject_ids.ndim != 1:
        raise ValueError("groups and subject_ids must be one-dimensional.")

    if len(groups) != len(subject_ids):
        raise ValueError("groups and subject_ids must have equal lengths.")

    subjects = np.unique(subject_ids)
    subject_groups = {}

    for subject in subjects:
        mask = subject_ids == subject
        unique_groups = np.unique(groups[mask])

        if len(unique_groups) <= test_size:
            raise ValueError(
                f"Subject {subject} has too few groups for test_size={test_size}."
            )

        subject_groups[subject] = unique_groups

    rng = np.random.default_rng(random_state)
    splits = []

    for _ in range(n_splits):
        test_groups = []

        for subject in subjects:
            selected_groups = rng.choice(
                subject_groups[subject],
                size=test_size,
                replace=False,
            )
            test_groups.extend(selected_groups)

        test_mask = np.isin(groups, test_groups)

        train_indices = np.flatnonzero(~test_mask)
        test_indices = np.flatnonzero(test_mask)

        splits.append((train_indices, test_indices))

    return splits
