import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def create_outer_splits(
    groups,
    n_splits=50,
    test_size=3,
    random_state=42,
):
    """
    Generate repeated grouped train/test splits.

    test_size is the number of complete groups held out per split.
    """

    groups = np.asarray(groups)

    if len(np.unique(groups)) <= test_size:
        raise ValueError("test_size must be smaller than the number of groups.")

    splitter = GroupShuffleSplit(
        n_splits=n_splits,
        test_size=test_size,
        random_state=random_state,
    )

    splits = list(
        splitter.split(
            np.zeros(len(groups)),
            groups=groups,
        )
    )

    return splits