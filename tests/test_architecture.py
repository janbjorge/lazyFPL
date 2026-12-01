"""The dependency rule: domain <- application <- adapters <- cli."""

from __future__ import annotations

import ast
import pathlib
from typing import Iterator

import pytest

PACKAGE = pathlib.Path(__file__).parent.parent / "lazyfpl"
IO = ("requests", "sqlite3", "tinygrad", "tabulate", "tqdm", "typer")
OUTER = ("lazyfpl.adapters", "lazyfpl.cli", "lazyfpl.conf")
FORBIDDEN = {
    "domain": (*IO, *OUTER, "lazyfpl.application"),
    "application": (*IO, *OUTER),
    "adapters": ("lazyfpl.cli", "lazyfpl.conf"),
}


def imports(path: pathlib.Path) -> Iterator[str]:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


@pytest.mark.parametrize("layer", sorted(FORBIDDEN))
def test_layer_imports_only_inward(layer: str) -> None:
    modules = sorted((PACKAGE / layer).glob("*.py"))
    assert modules
    assert [
        f"{path.name} imports {name}"
        for path in modules
        for name in imports(path)
        if name.startswith(FORBIDDEN[layer])
    ] == []
