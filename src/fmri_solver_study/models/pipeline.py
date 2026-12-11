from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def create_logistic_pipeline(solver, **model_params):
    """Create a centered, scaled logistic-regression pipeline for dense X.

    In the main experiment runner, scaling is performed explicitly within
    each outer training fold so the fitted scaler can also be inspected.
    """
    parameters = {"max_iter": 3000, "random_state": 42}
    parameters.update(model_params)
    return make_pipeline(
        StandardScaler(with_mean=True),
        LogisticRegression(solver=solver, **parameters),
    )
