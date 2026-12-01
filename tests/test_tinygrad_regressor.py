from __future__ import annotations

import io
import pickle
from typing import Any

import numpy as np
import pytest
from tinygrad import Tensor, nn

from lazyfpl.adapters.tinygrad_regressor import TinygradRegressor, _Net


def lists(a: np.ndarray) -> Any:
    return a.tolist()


def test_learns_a_linear_target() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(512, 3, 16)).astype(np.float32)
    y = 2 * x[:, -1, -1] + 1

    regressor = TinygradRegressor()
    predict = regressor.predictor(
        regressor.fit(lists(x), lists(y), epochs=20, lr=0.01, batch_size=16)
    )

    mse = float(np.mean((np.array(predict(lists(x))) - y) ** 2))
    assert mse < 0.25 * float(np.var(y))


def test_reused_trainer_starts_each_fit_from_fresh_weights() -> None:
    rng = np.random.default_rng(1)
    x = lists(rng.normal(size=(64, 3, 16)).astype(np.float32))
    regressor = TinygradRegressor()
    first = regressor.fit(x, [0.0] * 64, epochs=1, lr=0.01, batch_size=16)
    second = regressor.fit(x, [100.0] * 64, epochs=1, lr=0.01, batch_size=16)
    a, b = regressor.predictor(first)(x[:1]), regressor.predictor(second)(x[:1])
    assert b[0] - a[0] > 1  # the second fit was not anchored to the first


def test_numpy_forward_matches_tinygrad() -> None:
    regressor = TinygradRegressor()
    rng = np.random.default_rng(2)
    x = rng.normal(size=(96, 3, 16)).astype(np.float32)
    model = regressor.fit(
        lists(x), lists(rng.normal(size=96)), epochs=3, lr=0.05, batch_size=16
    )

    net = _Net(48, 2)
    weights = {k: Tensor(v) for k, v in np.load(io.BytesIO(model)).items()}
    nn.state.load_state_dict(net, weights, strict=False, verbose=False)
    expected = net(Tensor(x)).numpy()  # TRAINING is off: BatchNorm uses running stats

    np.testing.assert_allclose(
        regressor.predictor(model)(lists(x)), expected, atol=1e-5
    )


def test_legacy_torch_pickles_are_rejected_as_value_error() -> None:
    # Databases from before tinygrad hold pickled torch state dicts.
    with pytest.raises(ValueError):
        TinygradRegressor().predictor(pickle.dumps({"weights": {}}))
