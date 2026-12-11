import numpy as np


def create_outer_splits(
    groups,
    subject_ids,
    n_splits=50,
    test_size=3,
    random_state=42,
):
    """Create repeated splits holding out complete runs per subject.

    ``groups`` must contain globally unique IDs for subject-run pairs.
    Exactly ``test_size`` groups are sampled independently for each
    subject in every split.
    """
    groups = np.asarray(groups)
    subject_ids = np.asarray(subject_ids)

    if groups.ndim != 1 or subject_ids.ndim != 1:
        raise ValueError("groups and subject_ids must be one-dimensional.")
    if groups.size == 0 or subject_ids.size == 0:
        raise ValueError("groups and subject_ids must not be empty.")
    if len(groups) != len(subject_ids):
        raise ValueError("groups and subject_ids must have equal lengths.")
    if _contains_missing(groups) or _contains_missing(subject_ids):
        raise ValueError("groups and subject_ids must not contain missing values.")
    if not isinstance(n_splits, (int, np.integer)) or n_splits < 1:
        raise ValueError("n_splits must be a positive integer.")
    if not isinstance(test_size, (int, np.integer)) or test_size < 1:
        raise ValueError("test_size must be a positive integer.")

    subjects = np.unique(subject_ids)
    subject_groups = {}

    # Every group must belong to exactly one subject.
    for group in np.unique(groups):
        owners = np.unique(subject_ids[groups == group])
        if len(owners) != 1:
            raise ValueError(
                f"Group {group!r} occurs in more than one subject. "
                "Use globally unique subject-run group IDs."
            )

    for subject in subjects:
        subject_mask = subject_ids == subject
        unique_groups = np.unique(groups[subject_mask])

        if len(unique_groups) <= test_size:
            raise ValueError(
                f"Subject {subject} has {len(unique_groups)} groups; "
                f"at least {test_size + 1} are required."
            )

        subject_groups[subject] = unique_groups

    rng = np.random.default_rng(random_state)
    splits = []

    for _ in range(n_splits):
        test_groups = []

        for subject in subjects:
            selected = rng.choice(
                subject_groups[subject],
                size=test_size,
                replace=False,
            )
            test_groups.extend(selected.tolist())

        test_mask = np.isin(groups, test_groups)
        train_indices = np.flatnonzero(~test_mask)
        test_indices = np.flatnonzero(test_mask)

        # Defensive invariants: every observation appears exactly once.
        if np.intersect1d(train_indices, test_indices).size:
            raise RuntimeError("Train and test indices overlap.")
        if len(train_indices) + len(test_indices) != len(groups):
            raise RuntimeError("A split omitted one or more observations.")

        splits.append((train_indices, test_indices))

    return splits


def _contains_missing(values):
    """Return whether an identifier array contains None or NaN."""
    for value in values:
        if value is None:
            return True
        try:
            if bool(np.isnan(value)):
                return True
        except (TypeError, ValueError):
            pass
    return False
