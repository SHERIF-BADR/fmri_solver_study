import numpy as np


def shift_labels(labels, run_labels, shift=2):
    """Shift labels forward within each run by ``shift``observations.

    The first ``shift`` labels in each run are marked as ``rest``.
    A shift of zero leaves the labels unchanged.
    """
    labels = np.asarray(labels)
    run_labels = np.asarray(run_labels)

    if labels.ndim != 1 or run_labels.ndim != 1:
        raise ValueError("labels and run_labels must be one-dimensional.")
    if len(labels) != len(run_labels):
        raise ValueError("labels and run_labels must have equal lengths.")
    if not isinstance(shift, (int, np.integer)) or shift < 0:
        raise ValueError("shift must be a non-negative integer.")
    if shift == 0:
        return labels.copy()

    shifted = np.full(len(labels), "rest", dtype=labels.dtype)
    for run in np.unique(run_labels):
        indices = np.flatnonzero(run_labels == run)
        if shift < len(indices):
            shifted[indices[shift:]] = labels[indices[:-shift]]

    return shifted
