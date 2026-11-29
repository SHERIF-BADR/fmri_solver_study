import numpy as np


def select_conditions(X, labels, run_labels):
    """
    Select face and house observations for binary classification.
    """

    selected = np.isin(labels, ["face", "house"])

    X_selected = X[selected]
    y_selected = labels[selected]
    runs_selected = run_labels[selected]

    return X_selected, y_selected, runs_selected