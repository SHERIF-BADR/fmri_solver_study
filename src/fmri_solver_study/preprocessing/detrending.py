from nilearn.signal import clean


def detrend_runs(X, run_labels, high_pass=None):
    """Remove run-wise linear trends, optionally applying a high-pass filter.

    """
    if high_pass is not None and high_pass <= 0:
        raise ValueError("high_pass must be positive or None.")
    return clean(
        X, runs=run_labels, detrend=True, standardize=None,
        filter=high_pass is not None, high_pass=high_pass,
    )
