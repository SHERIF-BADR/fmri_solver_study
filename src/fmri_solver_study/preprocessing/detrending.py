from nilearn.signal import clean


def detrend_runs(X, run_labels):
    """
    Remove linear trends separately within each run.
    """

    X_detrended = clean(
        X,
        runs=run_labels,
        detrend=True,
        standardize=None,
        filter=False,
    )

    return X_detrended