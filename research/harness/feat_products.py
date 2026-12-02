"""Product features: x__<a>__<b> = feature a times feature b. Both factors are as-of, so the product is too.

Import this module to register the prefix (Features.register); features.py stays unedited.
"""

from __future__ import annotations

from features import Features


def _product(f: Features, name: str, q: dict):
    _, a, b = name.split("__")
    return f.matrix([a], q)[:, 0] * f.matrix([b], q)[:, 0]


Features.register("x__", _product)
