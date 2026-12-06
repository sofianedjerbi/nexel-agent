"""The agent's code-health counts (#290, as nexel-worlds' tools/smell.py), and a ratchet on them.

    uv run python tools/smell.py            # the counts, and where each one is
    uv run python tools/smell.py --write    # after lowering a count: store the new counts in tools/smell.json

tests/test_smell.py fails when a count goes over what tools/smell.json holds, so a smell can only go down.
What each count is, over the hand-written Python of src/:
- long_functions: functions (methods too) over LONG_FN lines or LONG_FN_CHARS characters.
- big_files: files over BIG_FILE characters (the owners to split first).
- unused_imports: names a module imports and never reads (ruff's F401 is off here, pyproject.toml); a package's
  __init__.py re-exports and is not counted.
- dead_defs: module-level functions and classes whose name the code reads nowhere, in src/, tests/ or tools/.
- patch_comments: comments telling the story of a past fix ("it was", "no longer", "used to"...), where a comment
  should say what the code does now.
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

PATCH = re.compile(r"\b(It was|it was|It went|it went|They were|they were|stayed|no longer|used to|before:|as before"
                   r"|the old way)\b")
WORD = re.compile(r"[A-Za-z_]\w*")


def sources() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def long_functions(path: Path, text: str, tree: ast.AST) -> list[str]:
    lines = text.splitlines()
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef):
            body = lines[n.lineno - 1:n.end_lineno]
            if len(body) > LONG_FN or sum(map(len, body)) > LONG_FN_CHARS:
                out.append(f"{path.relative_to(ROOT)}:{n.lineno} {n.name} ({len(body)} lines)")
    return out


def module_of(path: Path) -> str:
    return ".".join(path.relative_to(ROOT / "src").with_suffix("").parts)


def taken_from(trees: dict[Path, ast.AST]) -> set[tuple[str, str]]:
    """(module, name) each file imports from a module of the package: a name imported there to be taken from there."""
    out = set()
    for d in ("src", "tests", "tools"):
        for p in (ROOT / d).rglob("*.py"):
            tree = trees.get(p) or ast.parse(p.read_text())
            here = module_of(p).split(".") if d == "src" else []
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    base = ".".join(here[:len(here) - n.level] + ([n.module] if n.module else [])) if n.level else n.module
                    out |= {(base, a.name) for a in n.names}
    return out


def unused_imports(path: Path, tree: ast.AST, taken: set) -> list[str]:
    if path.name == "__init__.py":
        return []
    bound = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import | ast.ImportFrom):
            for a in n.names:
                if a.name != "*":
                    bound[a.asname or a.name.split(".")[0]] = n.lineno
    read = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {   # (a quoted annotation: its names)
        w for n in ast.walk(tree) for a in (getattr(n, "annotation", None), getattr(n, "returns", None))
        if isinstance(a, ast.Constant) and isinstance(a.value, str) for w in WORD.findall(a.value)}
    mod = module_of(path)
    exported = {e.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets)
                for e in getattr(n.value, "elts", []) if isinstance(e, ast.Constant)}
    return [f"{path.relative_to(ROOT)}:{line} {name}" for name, line in bound.items() if name not in read | exported and (mod, name) not in taken]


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
    taken = taken_from(trees)
    return {
        "long_functions": [x for p in texts for x in long_functions(p, texts[p], trees[p])],
        "big_files": [f"{p.relative_to(ROOT)} ({len(t)} chars)" for p, t in texts.items() if len(t) > BIG_FILE],
        "unused_imports": [x for p in texts for x in unused_imports(p, trees[p], taken)],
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
    if "--write" in sys.argv:
        BASELINE.write_text(json.dumps({k: len(v) for k, v in where.items()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
