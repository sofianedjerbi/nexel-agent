"""Every stuck loop the body falls into, found in one batch run (#339): short silent sessions (no model server), one after
another on QA copies of several worlds, each ended early once a refusal came back --stop-loop times. One table of every
loop found, per world; exit 1 if there is any.

    .venv/bin/python tools/loop_hunt.py --minutes 10

The sessions are tools/rl_live_scorecard.py's (a QA copy on its own port, never :7777), run at nice 10 one at a time.
The loops are the body's own count of identical refusals (rl/live.py LiveBody.loops_over): measurement only."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rl_live_scorecard as card   # noqa: E402  (its checkouts(), GAME_SAVES: where the real worlds are)

LIVE_WORLDS = card.checkouts() / "local" / "live291" / "w"      # (the world the live sessions of #291 ran on)


def worlds() -> list:
    """The saves of nexel-worlds (not its backups) and the live291 world: each a folder with a world.sqlite."""
    found = sorted(p for p in card.GAME_SAVES.iterdir() if p.is_dir() and "backup" not in p.name and (p / "world.sqlite").exists())
    return found + ([LIVE_WORLDS] if (LIVE_WORLDS / "world.sqlite").exists() else [])


def loops_of(out: str) -> list:
    """The loops the player's report (its last stdout line, rl/live.py main) lists, from a session's printed scorecard."""
    where = re.search(r"all of it in (\S+?)[;)]", out)
    if not where:
        return []
    report = Path(where.group(1)) / "Rook" / "report.json"
    try:
        return json.loads(report.read_text().strip().splitlines()[-1]).get("loops", [])
    except (OSError, ValueError, IndexError):
        return []


def table(rows: list) -> str:
    """rows: (world name, loop dict): one line a loop, the most repeated first; 'no loop' when there is none."""
    if not rows:
        return "no loop found"
    lines = ["| world | asked | refused | times | first tick | last tick |", "|---|---|---|---|---|---|"]
    for world, x in sorted(rows, key=lambda r: -r[1]["n"]):
        asked = f"{x['loop'][0]} {json.dumps(x['loop'][1], sort_keys=True)}"
        lines.append(f"| {world} | {asked} | {x['error']} | {x['n']} | {x['first']} | {x['last']} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--minutes", type=float, default=10, help="one session's longest (it ends early on a loop)")
    ap.add_argument("--stop-loop", type=int, default=30, help="a session ends once one refusal came back this often")
    ap.add_argument("--port", type=int, default=7810, help="the QA server's port (its brain feed is the next)")
    ap.add_argument("--world", action="append", default=[], help="a world folder to hunt in (default: the saves and live291's)")
    a = ap.parse_args()
    rows = []
    for w in map(Path, a.world) if a.world else worlds():
        r = subprocess.run(["nice", "-n", "10", sys.executable, str(ROOT / "tools" / "rl_live_scorecard.py"), "--world", str(w),
                            "--minutes", str(a.minutes), "--port", str(a.port), "--model-url", "", "--stop-loop", str(a.stop_loop), "--no-kpis"],
                           capture_output=True, text=True)
        found = loops_of(r.stdout)
        print(f"{w.name}: {len(found)} loop(s)" + ("" if r.returncode == 0 else f" (the session exited {r.returncode}: {r.stderr[-200:]})"),
              file=sys.stderr, flush=True)
        rows += [(w.name, x) for x in found]
    print(table(rows))
    sys.exit(1 if rows else 0)


if __name__ == "__main__":
    main()
