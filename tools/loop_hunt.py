"""Every stuck loop the body falls into, found in one batch run (#339): short silent sessions (no model server), one after
another on QA copies of several worlds, each ended early once a refusal came back --stop-loop times. One table of every
loop found, per world; exit 1 if there is any.

    .venv/bin/python tools/loop_hunt.py --minutes 10

The sessions are tools/rl_live_scorecard.py's (a QA copy on its own port, never :7777), run at nice 10 one at a time.
The loops are the body's own count of identical refusals (rl/loops.py over): measurement only."""

import argparse
import contextlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import judge_builds   # noqa: E402
import rl_live_scorecard as card   # noqa: E402  (its checkouts(), GAME_SAVES: where the real worlds are)

RUNS = card.checkouts() / "local" / "loop_hunt"                  # (every run folder is kept here, per world)
LIVE_WORLDS = card.checkouts() / "local" / "live291" / "w"      # (the world the live sessions of #291 ran on)


def worlds() -> list:
    """The saves of nexel-worlds (not its backups) and the live291 world: each a folder with a world.sqlite."""
    found = sorted(p for p in card.GAME_SAVES.iterdir() if p.is_dir() and "backup" not in p.name and (p / "world.sqlite").exists())
    return found + ([LIVE_WORLDS] if (LIVE_WORLDS / "world.sqlite").exists() else [])


def run_of(out: str) -> Path | None:
    """The run's folder, from the session's printed scorecard (rl_live_scorecard.py's last line)."""
    where = re.search(r"all of it in (\S+?)[;)]", out)
    return Path(where.group(1)) if where else None


def report_of(run: Path | None) -> dict:
    """The player's report of the session (its last line of Rook/report.json): {} if there is none."""
    try:
        return json.loads((run / "Rook" / "report.json").read_text().strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, TypeError):
        return {}


def loops_of(out: str) -> list:
    """The loops the player's report lists, from a session's printed scorecard."""
    return report_of(run_of(out)).get("loops", [])


STALL = 100                   # the same act this many decisions in a row, nothing crafted or laid meanwhile: a loop
#                               with no refusal (qa2: pursue x165 for 8 min; qa: jump_S x424 on one tile, #298) - the
#                               longest such streak in a good session's build is 113, but it lays pieces all along


def stalls(run: Path | None) -> list:
    """The streaks of one act, STALL decisions or more, during which the session's reports (rl.jsonl's minute lines,
    then report.json) show nothing more crafted or placed: [loop dict, as the report's, error 'no refusal']."""
    try:
        lines = [json.loads(x) for x in (run / "Rook" / "rl.jsonl").read_text().splitlines() if x.strip()]
    except (OSError, ValueError, TypeError):
        return []
    made = lambda r: (r.get("crafted") or 0) + (r.get("placed") or 0)
    reps = [(r["t"], made(r)) for r in lines if "fail_pct" in r] + [(float("inf"), made(report_of(run)))]
    acts = [r for r in lines if "act" in r]
    t0, out, i = acts[0]["t"] if acts else 0, [], 0
    while i < len(acts):
        j = i
        while j + 1 < len(acts) and acts[j + 1]["act"] == acts[i]["act"]:
            j += 1
        if j - i + 1 >= STALL:
            before = max((m for t, m in reps if t <= acts[i]["t"]), default=0)
            after = next(m for t, m in reps if t >= acts[j]["t"])
            if after <= before:
                out.append({"loop": [acts[i]["act"], {"from": acts[i]["pos"], "to": acts[j]["pos"]}],
                            "error": "no refusal: nothing crafted or laid", "n": j - i + 1,
                            "first": round(acts[i]["t"] - t0), "last": round(acts[j]["t"] - t0)})
        i = j + 1
    return out


UNDONE = 10                   # the same tile laid and dug back this many times by the player: a loop that makes
#                               nothing (qa, #365: a workbench put down and dug up 130 times, `placed` climbing to 162)


def undone(run: Path | None) -> list:
    """The tiles the player laid a thing on and dug it back up from, UNDONE times or more (the QA save's events.jsonl,
    the game's own log of each tile changed): [loop dict, as the report's, error 'no refusal: laid and dug back'].
    The counts of #360 miss it: something is placed all along."""
    try:
        lines = (run / "saves" / "qa" / "events.jsonl").read_text().splitlines()
    except (OSError, TypeError):
        return []
    laid, back = {}, {}                 # (x, y) -> the block it laid there last; (x, y) -> [times, first tick, last tick, the block]
    for raw in lines:
        try:
            e = json.loads(raw)
        except ValueError:
            continue
        if e.get("type") != "tile" or e.get("by") != "Rook":
            continue
        at = (e.get("x"), e.get("y"))
        if e.get("cause") == "place":
            laid[at] = e.get("block")
        elif e.get("cause") == "dig" and (block := laid.pop(at, None)) is not None:
            n = back.setdefault(at, [0, e.get("tick"), e.get("tick"), block])
            n[0], n[2] = n[0] + 1, e.get("tick")
    return [{"loop": ["place then dig", {"at": list(at), "block": block}], "error": "no refusal: laid and dug back", "n": n,
             "first": first, "last": last} for at, (n, first, last, block) in sorted(back.items()) if n >= UNDONE]


def old_schema(world: Path) -> str:
    """Why the QA server cannot load this save ('' if it can): a save from before the game's present creature fields."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), judge_builds.opened(world / "world.sqlite"):      # (the game's loader prints its migrations)
            return ""
    except Exception as e:      # (whatever the game's loader raises on a save it no longer reads)
        return f"{type(e).__name__}: {e}"[:160]


def home_of(run: Path | None, report: dict) -> dict:
    """One world's home row: pieces built (v1 of its 6), crafted, placed, and what v1 finds missing."""
    try:
        h = judge_builds.its_home(run, "Rook")
    except Exception as e:      # (no save to judge: the session did not run)
        return {"home": f"? ({type(e).__name__})", "crafted": report.get("crafted"), "placed": report.get("placed"), "lacks": ""}
    built = f"{h['v1']}/{h['of'][0]}" if h.get("at") else "no home chosen"
    return {"home": built, "crafted": report.get("crafted"), "placed": report.get("placed"),
            "lacks": ", ".join(map(str, h.get("v1_failed") or [])) if h.get("at") else ""}


def home_table(rows: list) -> str:
    """rows: (world name, home_of dict): one line a world."""
    lines = ["| world | home built | crafted | placed | home lacks |", "|---|---|---|---|---|"]
    lines += [f"| {w} | {h['home']} | {h['crafted']} | {h['placed']} | {h['lacks'] or '-'} |" for w, h in rows]
    return "\n".join(lines)


def table(rows: list) -> str:
    """rows: (world name, loop dict): one line a loop, the most repeated first; 'no loop' when there is none."""
    if not rows:
        return "no loop found"
    lines = ["| world | asked | refused | times | first | last |", "|---|---|---|---|---|---|"]     # (a refusal's ticks; a stall's seconds in)
    for world, x in sorted(rows, key=lambda r: -r[1]["n"]):
        asked = f"{x['loop'][0]} {json.dumps(x['loop'][1], sort_keys=True)}"
        lines.append(f"| {world} | {asked} | {x['error']} | {x['n']} | {x['first']} | {x['last']} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--minutes", type=float, default=10, help="one session's longest (it ends early on a loop)")
    ap.add_argument("--home", action="store_true", help="the player is set the goal build, as the mind sets it (rl/live.py --home)")
    ap.add_argument("--stop-loop", type=int, default=30, help="a session ends once one refusal came back this often")
    ap.add_argument("--port", type=int, default=7810, help="the QA server's port (its brain feed is the next)")
    ap.add_argument("--world", action="append", default=[], help="a world folder to hunt in (default: the saves and live291's)")
    a = ap.parse_args()
    rows, homes, skipped = [], [], []
    for w in map(Path, a.world) if a.world else worlds():
        why = old_schema(w)
        if why:
            skipped.append(f"{w.name}: skipped, the save is of an older game ({why})")
            print(skipped[-1], file=sys.stderr, flush=True)
            continue
        r = subprocess.run(["nice", "-n", "10", sys.executable, str(ROOT / "tools" / "rl_live_scorecard.py"), "--world", str(w),
                            "--minutes", str(a.minutes), "--port", str(a.port), "--model-url", "", "--stop-loop", str(a.stop_loop),
                            "--no-kpis", "--runs", str(RUNS / w.name), *(["--home"] if a.home else [])], capture_output=True, text=True)
        run = run_of(r.stdout)
        found = report_of(run).get("loops", []) + stalls(run) + undone(run)
        print(f"{w.name}: {len(found)} loop(s)" + ("" if r.returncode == 0 else f" (the session exited {r.returncode}: {r.stderr[-200:]})"),
              file=sys.stderr, flush=True)
        rows += [(w.name, x) for x in found]
        homes.append((w.name, home_of(run, report_of(run))))
    print(table(rows))
    print("\n" + home_table(homes))
    print("".join(f"\n{x}" for x in skipped))
    sys.exit(1 if rows else 0)


if __name__ == "__main__":
    main()
