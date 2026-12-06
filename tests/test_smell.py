"""The code-health counts (tools/smell.py, #290) only go down: one that grows past tools/smell.json fails here.

Lowered one? Run `uv run python tools/smell.py --write` so the new count is the one held.
"""

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import smell  # noqa: E402

HELD = json.loads(smell.BASELINE.read_text())
WHERE = smell.found()
NOW = {k: len(v) for k, v in WHERE.items()}


def test_every_count_is_held():
    assert set(NOW) == set(HELD), "tools/smell.json and tools/smell.py count different things: run tools/smell.py --write"


@pytest.mark.parametrize("name", sorted(HELD))
def test_the_count_does_not_grow(name):
    assert NOW[name] <= HELD[name], (f"{name} went up from {HELD[name]} to {NOW[name]} (tools/smell.py says what it "
                                     f"counts): " + "; ".join(WHERE[name]))


def test_the_counts_see_what_they_are_for():
    assert smell.PATCH.search("# (it was drawn twice)") and not smell.PATCH.search("# (drawn once, at the feet)")
    src = "import os, json\nfrom x import a, b\n\ndef f(n: 'Path'):\n    return json.dumps(a)\n"
    p = smell.SRC / "m.py"                               # (a module of the package, never written)
    got = smell.unused_imports(p, ast.parse(src), taken=set())
    assert [g.rsplit(" ", 1)[1] for g in got] == ["os", "b"], got
    long = "def g():\n" + "    x = 1\n" * (smell.LONG_FN + 1)
    assert smell.long_functions(p, long, ast.parse(long)) and not smell.long_functions(p, src, ast.parse(src))
