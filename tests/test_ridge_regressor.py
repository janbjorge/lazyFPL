from __future__ import annotations

import pickle

import numpy as np
import pytest

from lazyfpl.adapters.ridge_regressor import RidgeRegressor

COEF = np.array([2.0, -1.0, 0.5])


def data(rows: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    """y = x . COEF + 3, plus a little noise."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(rows, len(COEF)))
    return x, x @ COEF + 3.0 + rng.normal(scale=0.1, size=rows)


def test_recovers_a_linear_target() -> None:
    x, y = data()
    regressor = RidgeRegressor()
    predict = regressor.predictor(regressor.fit(x, y))
    probe = np.random.default_rng(1).normal(size=(50, len(COEF)))
    np.testing.assert_allclose(predict(probe), probe @ COEF + 3.0, atol=0.05)


def test_nan_features_take_the_training_mean() -> None:
    x, y = data()
    x[::7, 1] = np.nan  # gaps in training too
    regressor = RidgeRegressor()
    predict = regressor.predictor(regressor.fit(x, y))
    assert predict(np.full((1, len(COEF)), np.nan))[0] == pytest.approx(y.mean())


def test_an_all_nan_training_column_is_ignored() -> None:
    x, y = data()
    regressor = RidgeRegressor()
    plain = regressor.predictor(regressor.fit(x, y))
    padded = regressor.predictor(regressor.fit(np.c_[x, np.full(len(x), np.nan)], y))
    np.testing.assert_allclose(padded(np.c_[x, x[:, 0]]), plain(x))


def test_a_feature_width_mismatch_raises() -> None:
    x, y = data(100)
    regressor = RidgeRegressor()
    predict = regressor.predictor(regressor.fit(x, y))
    with pytest.raises(ValueError, match="fpl update"):
        predict(x[:, :2])


@pytest.mark.parametrize("model", [b"junk", pickle.dumps({"w": [1.0]})])
def test_junk_models_raise_value_error(model: bytes) -> None:
    with pytest.raises(ValueError, match="fpl update"):
        RidgeRegressor().predictor(model)
