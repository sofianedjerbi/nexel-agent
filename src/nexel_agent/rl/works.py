"""What is made over time (nexel-worlds#547, #178): a furnace smelts ore, a campfire cooks, and the ingot or the dish
is taken out a few seconds later. Ingots, cooked meat and bread are no recipes: ore or food and something to burn are
`store`d in the worker, what it made `take`n. Read from the game's own table (works.py: WORKS, what a work takes and
gives and where; FUEL, what burns and for how many works; WORKERS, the blocks that work).

MAKES is the game's recipes and its works in one table, a work as a recipe whose station is its worker: the recipe
tree (what a thing takes, down to the land) reads both the same way. The worker's state is what the game said of it
last (its "works" events: what is in, the fuel, what came out), kept by rl/social.py."""

import math

from nexel_worlds.recipes import Recipe
from nexel_worlds.sim.constants import TICK_HZ
from nexel_worlds.tiles import BLOCKS, RECIPES, REACH
from nexel_worlds.works import FUEL, WORKERS, WORKS

WORKED = {w.out: Recipe(w.out, {k: w.n}, {w.out: w.gives}, round(w.s * TICK_HZ), kind)
          for kind, table in WORKS.items() for k, w in table.items() if w.out not in RECIPES}
MAKES = {**RECIPES, **WORKED}
WORKER_CH = {kind: frozenset(b.char for b in BLOCKS if WORKERS.get(b.name) == kind) for kind in WORKS}
BURNS = tuple(sorted(FUEL, key=lambda f: -FUEL[f]))      # (what burns, the longest-lasting first: FUEL)


def how(r) -> str:
    """How a thing is made, in words: "2 iron_ingot, 1 wood at a workbench", "1 iron_ore in a furnace, over time,
    with coal or wood burning"."""
    from .facts import counted
    if r.name in WORKED:
        return f"{counted(r.inputs)} in a {r.station}, over time, with {' or '.join(BURNS)} burning"
    return counted(r.inputs) + (f" at a {r.station}" if r.station else "")


def near(obs, kind) -> tuple | None:
    """The nearest worker of `kind` within reach, as the game's x, y; None."""
    grid, me = obs.get("grid") or [], obs["self"]
    vr, r = len(grid) // 2, REACH["use"]
    at = [(abs(dx) + abs(dy), dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
          if grid and grid[vr + dy][vr + dx] in WORKER_CH.get(kind, ())]
    return (me["x"] + min(at)[1], me["y"] + min(at)[2]) if at else None


def held(social, at) -> dict:
    """What the worker at `at` holds, as the game last said: {"in", "fuel", "out", "burn", ...}; {} unheard of."""
    return (getattr(social, "works", None) or {}).get(at, {}) if at is not None else {}


def lacks(r, inv: dict, state: dict) -> list:
    """What a work still lacks from the pack: its input (less what the worker holds already), and something to burn
    when nothing burns or waits in it and the pack holds none (the longest-lasting, as FUEL says). Nothing once it
    has made the thing."""
    if state.get("out", {}).get(r.name):
        return []
    out = [k for k, n in r.inputs.items() if inv.get(k, 0) + state.get("in", {}).get(k, 0) < n]
    burning = state.get("fuel") or state.get("burn", 0) > 0 or any(inv.get(f) for f in FUEL)
    return out + ([] if burning else [BURNS[0]])


def step(r, inv: dict, state: dict, at) -> tuple:
    """At the worker: what it made taken out; else its input stored, then what burns; else, at work, a take (it
    gives the thing once made: the take is the wait, the game's state says when)."""
    x, y = at
    k, n = next(iter(r.inputs.items()))
    if state.get("out", {}).get(r.name):
        return "take", {"x": x, "y": y}
    if state.get("in", {}).get(k, 0) < n:
        return "store", {"x": x, "y": y, "item": k, "n": inv.get(k, 0)}
    if not state.get("fuel") and state.get("burn", 0) <= 0:
        f = next(f for f in BURNS if inv.get(f))
        works = state["in"][k] // n
        return "store", {"x": x, "y": y, "item": f, "n": min(inv[f], math.ceil(works / FUEL[f]))}
    return "take", {"x": x, "y": y}


def heard(social, obs):
    """Keep what the game says of a worker near it (its "works" events: stored, taken, made)."""
    me = obs.get("self") or {}
    for ev in obs.get("events") or []:
        if ev.get("type") == "works" and "dx" in ev and "x" in me:
            social.__dict__.setdefault("works", {})[(me["x"] + ev["dx"], me["y"] + ev["dy"])] = ev.get("works") or {}
