from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def create_logistic_pipeline(solver):
    """
    Create a leakage-safe logistic regression pipeline.
    """

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver=solver,
            max_iter=1000,
            random_state=42
        )
    )