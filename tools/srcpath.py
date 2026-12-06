"""Which nexel_agent a tool measures: the caller's PYTHONPATH first, else this checkout's own src, never a stray editable install."""
import importlib.util
import os
import sys


def put_src(src, path=None, environ=None) -> int:
    """Puts `src` on `path` (sys.path) right after the caller's PYTHONPATH entries, before site-packages: a nexel_agent the
    caller named wins, else this checkout's. Returns the index it went in at."""
    pp = [p for p in (environ if environ is not None else os.environ).get("PYTHONPATH", "").split(os.pathsep) if p]
    path = sys.path if path is None else path
    at = min(1 + len(pp), len(path))
    path.insert(at, str(src))
    return at


def say_where() -> None:
    """Once, on stderr: the files nexel_agent and nexel_worlds come from, so a run says what it measured."""
    where = {n: (importlib.util.find_spec(n) or None) for n in ("nexel_agent", "nexel_worlds")}
    print("imports: " + ", ".join(f"{n} from {s.origin if s else 'nowhere'}" for n, s in where.items()), file=sys.stderr)
