import numpy as np
import pandas as pd

from src.models.ridge import HuberRidgeRegressor


def test_ridge_feature_contributions_sum_to_prediction():
    rng = np.random.default_rng(51)
    X = pd.DataFrame(rng.normal(size=(30, 3)), columns=["a", "b", "c"])
    y = rng.normal(size=30)
    model = HuberRidgeRegressor(alpha=1.0)
    model.fit(X, y)
    transformed = model.preprocessor.transform(X.iloc[:5])
    design = np.column_stack([np.ones(5), transformed])
    prediction = model.predict(X.iloc[:5])
    coefficients = model.coef_
    assert np.max(np.abs(design @ coefficients - prediction)) < 1e-12
