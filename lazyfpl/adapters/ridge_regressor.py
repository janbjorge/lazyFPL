"""Regressor port as ridge regression in numpy (research/harness/evaluate.py).

Features are standardised over the training rows, NaN is filled with the training
mean and the intercept is not penalised. Saved as .npz (no pickle).
"""

from __future__ import annotations

import io
import zipfile
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from lazyfpl.domain.prediction import Predict

LAMBDA = 1.0


class RidgeRegressor:
    def fit(self, x: np.ndarray, y: np.ndarray) -> bytes:
        keep = ~np.isnan(x).all(0)  # a column with no value in training says nothing
        x = x[:, keep]
        mu = np.nanmean(x, 0)
        x = np.where(np.isnan(x), mu, x)
        sd = x.std(0)
        sd[sd == 0] = 1.0
        z = np.c_[np.ones(len(x)), (x - mu) / sd]
        penalty = LAMBDA * np.eye(z.shape[1])
        penalty[0, 0] = 0.0
        w = np.linalg.solve(z.T @ z + penalty, z.T @ y)
        buffer = io.BytesIO()
        np.savez(buffer, keep=keep, mu=mu, sd=sd, w=w)
        return buffer.getvalue()

    def predictor(self, model: bytes) -> Predict:
        try:
            with np.load(io.BytesIO(model), allow_pickle=False) as saved:
                keep, mu, sd, w = (saved[k] for k in ("keep", "mu", "sd", "w"))
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
            msg = "Not a ridge model; run `fpl update`."
            raise ValueError(msg) from e

        def predict(x: np.ndarray) -> np.ndarray:
            if x.shape[1] != len(keep):
                msg = (
                    f"The model takes {len(keep)} features, got {x.shape[1]};"
                    " run `fpl update`."
                )
                raise ValueError(msg)
            x = x[:, keep]
            return w[0] + ((np.where(np.isnan(x), mu, x) - mu) / sd) @ w[1:]

        return predict
