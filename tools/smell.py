"""The agent's code-health counts (#290, as nexel-worlds' tools/smell.py), and a ratchet on them.

    uv run python tools/smell.py            # the counts, and where each one is
    uv run python tools/smell.py --write    # after lowering a count: store the new counts in tools/smell.json
                                            # (it refuses to raise one without --force)
    uv run python tools/smell.py --check    # exit 1 when a count is over what tools/smell.json holds

tests/test_smell.py fails when a count goes over what tools/smell.json holds, so a smell can only go down.
What each count is, over the hand-written Python of src/:
- long_functions: functions (methods too) over LONG_FN lines or LONG_FN_CHARS characters.
- big_files: files over BIG_FILE characters (the owners to split first).
- dead_defs: module-level functions and classes whose name the code reads nowhere, in src/, tests/ or tools/.
- patch_comments: comments telling the story of a past fix ("no longer", "used to", "as before"...), where a comment
  should say what the code does now. ("it was", "they were" are not read: here they say when it was trained, what
  it was told.)
Unused imports and variables are ruff's (F401, F841, pyproject.toml), not counted here.
Only the standard library: ast and a word count, no new dependency.
"""

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "nexel_agent"
BASELINE = Path(__file__).with_name("smell.json")
LONG_FN, LONG_FN_CHARS, BIG_FILE = 60, 6000, 24_000

PATCH = re.compile(r"\b(no longer|used to|before:|as before|the old way)\b")
WORD = re.compile(r"[A-Za-z_]\w*")


def sources() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def long_functions(path: Path, text: str, tree: ast.AST) -> list[str]:
    lines = text.splitlines()
    out = []
    def walk(node, owner):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef):
                body = lines[n.lineno - 1:n.end_lineno]
                if len(body) > LONG_FN or sum(map(len, body)) > LONG_FN_CHARS:
                    out.append(f"{path.relative_to(ROOT)}:{n.lineno} {owner}{n.name} ({len(body)} lines)")
                walk(n, f"{owner}{n.name}.")
            else:
                walk(n, f"{owner}{n.name}." if isinstance(n, ast.ClassDef) else owner)
    walk(tree, "")
    return out


def used_names(trees: dict[Path, ast.AST]) -> Counter:
    """Each name as the code reads it (a name, an attribute, an import, a string naming it: getattr's), in src/, tests/
    and tools/, and the entry points pyproject.toml names. A comment or a docstring naming a function does not use it."""
    c = Counter(WORD.findall((ROOT / "pyproject.toml").read_text()))
    for d in ("src", "tests", "tools"):
        for p in (ROOT / d).rglob("*.py"):
            for n in ast.walk(trees.get(p) or ast.parse(p.read_text())):
                if isinstance(n, ast.Name):
                    c[n.id] += 1
                elif isinstance(n, ast.Attribute):
                    c[n.attr] += 1
                elif isinstance(n, ast.alias):
                    c[n.name.split(".")[-1]] += 1
                elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier():
                    c[n.value] += 1
    return c


def dead_defs(trees: dict[Path, ast.AST], words: Counter) -> list[str]:
    out = []
    for path, tree in trees.items():
        for n in tree.body:
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and not n.name.startswith("__") \
                    and not words[n.name]:                      # (read nowhere)
                out.append(f"{path.relative_to(ROOT)}:{n.lineno} {n.name}")
    return out


def patch_comments(path: Path, text: str) -> list[str]:
    return [f"{path.relative_to(ROOT)}:{i}" for i, line in enumerate(text.splitlines(), 1)
            if "#" in line and PATCH.search(line[line.index("#"):])]


def found() -> dict[str, list[str]]:
    """Each smell, where it is."""
    texts = {p: p.read_text() for p in sources()}
    trees = {p: ast.parse(t) for p, t in texts.items()}
    words = used_names(trees)
    return {
        "long_functions": [x for p in texts for x in long_functions(p, texts[p], trees[p])],
        "big_files": [f"{p.relative_to(ROOT)} ({len(t)} chars)" for p, t in texts.items() if len(t) > BIG_FILE],
        "dead_defs": dead_defs(trees, words),
        "patch_comments": [x for p in texts for x in patch_comments(p, texts[p])],
    }


def counts() -> dict[str, int]:
    return {k: len(v) for k, v in found().items()}


def main():
    where = found()
    for k, v in where.items():
        print(f"{k}: {len(v)}")
        for x in v:
            print(f"    {x}")
    held, now = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}, {k: len(v) for k, v in where.items()}
    up = [f"{k} {held[k]} -> {now[k]}" for k in now if k in held and now[k] > held[k]]
    if "--check" in sys.argv and up:                    # (as tests/test_smell.py: a count over the held one fails)
        sys.exit("smell.py --check: " + ", ".join(up) + " (over tools/smell.json)")
    if "--write" in sys.argv:
        if up and "--force" not in sys.argv:            # (a count goes down only: raising one is the owner's call)
            sys.exit("smell.py --write: would raise " + ", ".join(up) + " (lower it instead, or --force)")
        BASELINE.write_text(json.dumps(now, indent=2) + "\n")


if __name__ == "__main__":
    main()
