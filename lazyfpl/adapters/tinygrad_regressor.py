"""Regressor port on tinygrad.

tinygrad only trains. Weights are stored as .npz (no pickle), and predictions
run as a numpy forward pass: one tinygrad call costs ~6-9 ms, and every read
command predicts a few hundred times.
"""

from __future__ import annotations

import io
from typing import Sequence

import numpy as np
from tinygrad import Context, Tensor, TinyJit, nn

from lazyfpl.domain.prediction import Predict, Window

EPS = 1e-5  # BatchNorm epsilon, shared by training and the numpy forward pass.
STEPS_PER_CALL = 8  # Optimizer steps per JIT replay; 1 per call trains ~2.5x slower.
SCALE_DOWN = 8  # hidden units = features per game // SCALE_DOWN


class _Net:
    def __init__(self, nin: int, nhidden: int) -> None:
        self.l1 = nn.Linear(nin, nhidden)
        self.bn = nn.BatchNorm(nhidden, eps=EPS)
        self.l2 = nn.Linear(nhidden, 1)

    def __call__(self, x: Tensor) -> Tensor:
        return self.l2(self.bn(self.l1(x.flatten(1))).elu()).flatten()


def _weights(net: _Net) -> dict[str, Tensor]:
    # num_batches_tracked is unused (momentum is fixed) and rebuilt lazily by tinygrad.
    return {
        k: v for k, v in nn.state.get_state_dict(net).items() if "num_batches" not in k
    }


class _Trainer:
    """One net whose JIT-captured steps are replayed for every player: a fresh
    capture per player costs more than the training itself."""

    def __init__(self, nin: int, nhidden: int, lr: float) -> None:
        self.shape = (nin, nhidden)
        self.net = _Net(nin, nhidden)
        self.opt = nn.optim.SGD(nn.state.get_parameters(self.net), lr=lr)
        self.many = TinyJit(self._steps)
        self.one = TinyJit(self._steps)

    def _steps(self, xs: Tensor, ys: Tensor) -> None:
        with Context(TRAINING=1):
            for k in range(xs.shape[0]):
                self.opt.zero_grad()
                ((self.net(xs[k]) - ys[k]) ** 2).mean().backward()
                self.opt.step()

    def fit(
        self, x: np.ndarray, y: np.ndarray, epochs: int, batch_size: int
    ) -> dict[str, np.ndarray]:
        fresh = _weights(_Net(*self.shape))
        current = _weights(self.net)
        Tensor.realize(*(current[k].assign(fresh[k]) for k in current))

        rng = np.random.default_rng()
        nbatches = len(x) // batch_size  # drop_last, as torch's DataLoader did
        full = nbatches - nbatches % STEPS_PER_CALL
        for _ in range(epochs):
            order = rng.permutation(len(x))[: nbatches * batch_size]
            batches = order.reshape(nbatches, batch_size)
            for i in range(0, full, STEPS_PER_CALL):
                b = batches[i : i + STEPS_PER_CALL]
                self.many(Tensor(x[b]), Tensor(y[b]))
            for i in range(full, nbatches):
                b = batches[i : i + 1]
                self.one(Tensor(x[b]), Tensor(y[b]))
        return {k: v.numpy() for k, v in _weights(self.net).items()}


class TinygradRegressor:
    def __init__(self) -> None:
        self._trainers: dict[tuple[int, int, float, int], _Trainer] = {}

    def fit(
        self,
        x: Sequence[Window],
        y: Sequence[float],
        *,
        epochs: int,
        lr: float,
        batch_size: int,
    ) -> bytes:
        xs = np.asarray(x, dtype=np.float32)  # (samples, backtrace, features)
        ys = np.asarray(y, dtype=np.float32)
        nin, nhidden = xs.shape[1] * xs.shape[2], xs.shape[2] // SCALE_DOWN
        key = (nin, nhidden, lr, batch_size)  # a JIT capture is tied to its shapes
        if key not in self._trainers:
            self._trainers[key] = _Trainer(nin, nhidden, lr)
        buffer = io.BytesIO()
        weights = self._trainers[key].fit(xs, ys, epochs, batch_size)
        np.savez(buffer, **weights)  # type: ignore[arg-type]  # stubs: may hit allow_pickle
        return buffer.getvalue()

    def predictor(self, model: bytes) -> Predict:
        w = dict(np.load(io.BytesIO(model), allow_pickle=False))
        scale = w["bn.weight"] / np.sqrt(w["bn.running_var"] + EPS)

        def predict(windows: Sequence[Window]) -> list[float]:
            x = np.asarray(windows, dtype=np.float32).reshape(len(windows), -1)
            h = x @ w["l1.weight"].T + w["l1.bias"]
            h = (h - w["bn.running_mean"]) * scale + w["bn.bias"]
            h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))  # ELU
            return (h @ w["l2.weight"].T + w["l2.bias"]).reshape(-1).tolist()

        return predict
