import numpy as np


def shift_labels(labels, run_labels, shift=2):
    """
    Shift labels forward within each run to account for the
    approximate hemodynamic response delay.

    The first `shift` labels of each run are set to rest.
    """

    shifted = np.full(len(labels), "rest", dtype=labels.dtype)

    for run in np.unique(run_labels):
        indices = np.where(run_labels == run)[0]
        shifted[indices[shift:]] = labels[indices[:-shift]]

    return shifted