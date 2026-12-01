"""The build judge (rl/judge.py) on the builds a save holds: every closed room a door or gate leads into, judged by
v1 (verdict), v2 (sense) and v3's rules (looks), as the reference the body's homes are read against (#31). With the
save's events and a name, each room is the player's (a piece of its walls laid by them, and still standing) or the
real players' (#27: the live scorecard, tools/rl_live_scorecard.py, and its KPIs, tools/kpis.py).
It reads a COPY of a save, never the live game's own file (it writes there), and judges on a copy of that:

    python3 -c "import sqlite3; s = sqlite3.connect('file:../nexel-worlds/saves/caves/world.sqlite?mode=ro', uri=True); \\
        d = sqlite3.connect('/tmp/copy/world.sqlite'); s.backup(d)"
    python tools/judge_builds.py /tmp/copy/world.sqlite [--events <its events.jsonl> --who Rook]"""

import argparse
import contextlib
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

from nexel_worlds.sim.core import Simulation
from nexel_worlds.tiles import BLOCKS, GROUNDS
from nexel_worlds.world import CHUNK

from nexel_agent.rl import judge
from nexel_agent.rl.walls import HIGH, WALL_OF

PLAYERS = "players"           # the rooms nobody named laid: the world's real people's
BLOCK_CH, GROUND_CH = {b.name: b.char for b in BLOCKS}, {g.name: g.char for g in GROUNDS}


def homes(sim, db: Path):
    """Each closed room a door or gate opens into, once: (x, y) a tile inside it beside its door. (By the bed, it
    found none: the live save had no bed, 2026-11-26)"""
    seen = set()
    for cx, cy in sqlite3.connect(db).execute("select cx, cy from chunks"):
        for i in range(CHUNK):
            for j in range(CHUNK):
                x, y = cx * CHUNK + i, cy * CHUNK + j
                if sim.world.block(x, y) not in ("door", "gate"):
                    continue
                for n in judge._beside((x, y)):
                    if judge.walkable(sim.world, *n) and judge.report(sim.world, *n)["closed"]:
                        key = frozenset(judge.inside(sim.world, *n))
                        if key not in seen:
                            seen.add(key)
                            yield n


def placed_by(events: Path, who: str) -> set:
    """The tiles where `who` laid a piece that closes a room (judge.ENCLOSE) and it still stands: the last change to
    each tile is theirs, laying it."""
    last = {}
    for line in events.read_text().splitlines():
        e = json.loads(line)
        if e.get("type") == "tile" and "x" in e:
            last[(e["x"], e["y"])] = e
    return {p for p, e in last.items() if e.get("by") == who and e.get("cause") == "place" and e.get("block") in judge.ENCLOSE}


def judged(db: Path, events: Path | None = None, who: str | None = None) -> list:
    """Every closed room of the save, judged: {"at", "by": who or PLAYERS, "v1", "v2", "v3" (grades), "of" (each's
    checks), the failed checks of each, the facts}. On a copy of `db` (opening a world may write to it)."""
    mine = placed_by(events, who) if events and who else set()
    with opened(db) as (sim, copy):
        rows = []
        for x, y in homes(sim, copy):
            v1, v2, v3 = judge.verdict(sim.world, x, y), judge.sense(sim.world, x, y), judge.looks(sim.world, x, y)
            walls = {n for p in judge.inside(sim.world, x, y) for n in judge._beside(p)}
            rows.append({"at": [x, y], "by": who if walls & mine else PLAYERS, "map": tiles(sim.world, judge.inside(sim.world, x, y)),
                         "v1": v1["grade"], "v2": v2["grade"], "v3": v3["grade"], "of": [v1["of"], v2["of"], v3["of"]],
                         "v1_failed": v1["failed"], "v2_failed": v2["failed"], "v3_failed": v3["failed"],
                         "facts": v2["facts"], "looks": v3["facts"]})
    return rows


@contextlib.contextmanager
def opened(db: Path):
    """The save as a sim, on a copy of it (opening a world may write to it): -> (sim, the copy's path)."""
    seed = dict(sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute("select key, value from meta")).get("seed", 12)
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "world.sqlite"
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as a, sqlite3.connect(copy) as b:
            a.backup(b)
        yield Simulation(copy, seed=int(seed), event_log=Path(tmp) / "events.jsonl"), copy


class AtLevel:
    """A save's world as the judge reads it at a home's level: a tile is a wall where the game has its two body cells
    over that floor solid and built (rl/walls.py HIGH: laid pieces, not the land's own rock or earth, as the flat
    layer's walls are), named after what the lower one is. The flat block layer alone holds no wall of stacked
    pieces: a plank house laid live read 0 of 6 there while the game had it closed (#219)."""

    def __init__(self, sim, floor: int):
        self.sim, self.world, self.floor = sim, sim.world, floor

    def block(self, x, y):
        b = self.world.block(x, y)
        if b in judge.ENCLOSE:
            return b
        kinds = [(self.sim.floors.get(x, y, z) or [None])[0] or self.sim.placed.kind(x, y, z) if self.world.solid(x, y, z)
                 else None for z in (self.floor + h for h in HIGH)]
        return WALL_OF.get(kinds[0], WALL_OF["plank"]) if all(kinds) else b

    def __getattr__(self, name):
        return getattr(self.world, name)


def its_home(run_dir: Path, who: str) -> dict:
    """The player's own home (the mind's memory.json home, rl/mind.py) on a live scorecard's QA copy, judged where the
    mind reads it (rl/home.py reading): {"at", "v1", "v2", "v3", "of", "v1_failed"}, {"at": None} with none chosen;
    and the share of its decisions that were builds the mind steered (rl.jsonl's "steered", rl/live.py)."""
    logs = run_dir / who
    try:
        mem = json.loads((logs / "memory.json").read_text())
    except (OSError, ValueError):
        mem = {}
    at = mem.get("home")
    acts = []
    if (logs / "rl.jsonl").exists():
        acts = [d for ln in (logs / "rl.jsonl").read_text().splitlines() if ln.strip() and "act" in (d := json.loads(ln))]
    row = {"at": at, "decisions": len(acts), "steered": sum(bool(d.get("steered")) for d in acts)}
    if at:
        with opened(run_dir / "saves" / "qa" / "world.sqlite") as (sim, _):
            lvl = mem.get("home_at", [None, None])[1]
            world = AtLevel(sim, sim.world.level(*at) if lvl is None else lvl)
            v = [f(world, *at) for f in (judge.verdict, judge.sense, judge.looks)]
        row.update(v1=v[0]["grade"], v2=v[1]["grade"], v3=v[2]["grade"], of=[x["of"] for x in v], v1_failed=v[0]["failed"])
    return row


def home_table(h: dict, who: str) -> str:
    """Its home as a scorecard row: where, v1/v2/v3, what v1 finds missing, and the share of steered builds."""
    share = f"{h['steered']} of {h['decisions']} ({h['steered'] / h['decisions']:.0%})" if h["decisions"] else "-"
    out = ["", f"| {who}'s home (memory.json) | at | v1 (works) | v2 (makes sense) | v3 (looks) | v1 lacks | steered builds |",
           "|---|---|---|---|---|---|---|"]
    if not h["at"]:
        out.append(f"| none chosen | - | - | - | - | - | {share} |")
    else:
        lacks = ", ".join(h["v1_failed"]) or "-"
        out.append(f"| {who} | {h['at'][0]}, {h['at'][1]} | {h['v1']}/{h['of'][0]} | {h['v2']}/{h['of'][1]} | "
                   f"{h['v3']}/{h['of'][2]} | {lacks} | {share} |")
    return "\n".join(out) + "\n"


def tiles(world, inside: set, pad: int = 2) -> dict:
    """The room and PAD tiles round it, as rows from its NW corner: each tile's block and ground (their chars in the
    game's tables) and 1 where something is over it (a roof), and which are inside (tools/build_review.py draws it)."""
    xs, ys = [p[0] for p in inside], [p[1] for p in inside]
    x0, y0, x1, y1 = min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
    rows = [[(x, y) for x in range(x0, x1 + 1)] for y in range(y0, y1 + 1)]
    return {"x0": x0, "y0": y0,
            "blocks": ["".join(BLOCK_CH.get(world.block(*p), "?") for p in r) for r in rows],
            "grounds": ["".join(GROUND_CH.get(world.ground(*p), "?") for p in r) for r in rows],
            "roofs": ["".join("1" if world.roof(*p) else "0" for p in r) for r in rows],
            "inside": ["".join("1" if p in inside else "0" for p in r) for r in rows]}


def builds(run_dir: Path, who: str) -> list:
    """A live scorecard's builds (rl_runs/score/<run>: its QA copy and events), judged once: kept in builds.json."""
    kept = run_dir / "builds.json"
    if kept.exists():
        return json.loads(kept.read_text())
    qa = run_dir / "saves" / "qa"
    rows = judged(qa / "world.sqlite", qa / "events.jsonl", who)
    kept.write_text(json.dumps(rows, default=list))
    return rows


def summary(rows: list, by: str) -> dict:
    """Of the rooms of `by`: how many, and the best grade by each judge (None: none)."""
    mine = [r for r in rows if r["by"] == by]
    best = lambda k: max((r[k] for r in mine), default=None)            # noqa: E731
    return {"builds": len(mine), "best_grade": best("v1"), "best_sense": best("v2"), "best_looks": best("v3")}


def table(rows: list, who: str) -> str:
    """The builds as a scorecard table: the player's rooms beside the real players'."""
    of = rows[0]["of"] if rows else [len(judge.CHECKS), len(judge.SENSE), len(judge.LOOKS)]
    cell = lambda v, n: "-" if v is None else f"{v}/{n}"                 # noqa: E731
    out = ["", "", "| builds (closed rooms, rl/judge.py) | rooms | best v1 (works) | best v2 (makes sense) | best v3 (looks) |",
           "|---|---|---|---|---|"]
    for by, name in ((who, who), (PLAYERS, "real players")):
        s = summary(rows, by)
        out.append(f"| {name} | {s['builds']} | {cell(s['best_grade'], of[0])} | {cell(s['best_sense'], of[1])} | "
                   f"{cell(s['best_looks'], of[2])} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("db", type=Path, help="a COPY of a save's world.sqlite")
    ap.add_argument("--events", type=Path, help="its events.jsonl: who laid what")
    ap.add_argument("--who", help="the player whose rooms are told apart from the real players'")
    a = ap.parse_args()
    rows = judged(a.db, a.events, a.who)
    for r in rows:
        print(json.dumps(r, default=list))
    print(f"\n{len(rows)} closed rooms behind a door or gate")
    for k in ("v1", "v2", "v3"):
        print(f"{k} grades:", dict(sorted(Counter(r[k] for r in rows).items())))
        print(f"{k} failed:", dict(Counter(c for r in rows for c in r[f"{k}_failed"]).most_common()))
    if a.who:
        print(table(rows, a.who))


if __name__ == "__main__":
    main()
