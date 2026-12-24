"""What is made over time (nexel-worlds#547, #178): a furnace smelts ore, a campfire cooks, and the ingot or the dish
is taken out a few seconds later. Ingots, cooked meat and bread are no recipes: ore or food and something to burn are
`store`d in the worker, what it made `take`n. Read from the game's own table (works.py: WORKS, what a work takes and
gives and where; FUEL, what burns and for how many works; WORKERS, the blocks that work).

MAKES is the game's recipes and its works in one table, a work as a recipe whose station is its worker: the recipe
tree (what a thing takes, down to the land) reads both the same way. The worker's state is what the game said of it
last (its "works" events: what is in, the fuel, what came out), kept by rl/social.py."""

from nexel_worlds.recipes import Recipe
from nexel_worlds.sim.constants import TICK_HZ
from nexel_worlds.tiles import BLOCKS, RECIPES, REACH
from nexel_worlds.works import FUEL, WORKERS, WORKS  # noqa: F401 (FUEL: what burns, for its readers)
from . import chars

WORKED = {w.out: Recipe(w.out, {k: w.n}, {w.out: w.gives}, round(w.s * TICK_HZ), kind)
          for kind, table in WORKS.items() for k, w in table.items() if w.out not in RECIPES}
MAKES = {**RECIPES, **WORKED}
WORKER_CH = {kind: frozenset(chars.ch(b.name) for b in BLOCKS if WORKERS.get(b.name) == kind) for kind in WORKS}


def how(r) -> str:
    """How a thing is made, in words: "2 iron_ingot, 1 wood at a workbench", "1 iron_ore in a furnace, over time,
    with coal or wood burning (the first of them the pack holds)"."""
    from .facts import counted
    if r.name in WORKED:
        return f"{counted(r.inputs)} in a {r.station}, over time, with {' or '.join(FUEL)} burning (the first of them the pack holds)"
    return counted(r.inputs) + (f" at a {r.station}" if r.station else "")


def near(obs, kind, skip=()) -> tuple | None:
    """The nearest worker of `kind` within reach, as the game's x, y, none of `skip` (given up: site.give_up); None."""
    grid, me = obs.get("grid") or [], obs["self"]
    vr, r = len(grid) // 2, REACH["use"]
    at = [(abs(dx) + abs(dy), dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
          if 0 <= vr + dy < len(grid) and 0 <= vr + dx < len(grid[vr + dy]) and grid[vr + dy][vr + dx] in WORKER_CH.get(kind, ())
          and (me["x"] + dx, me["y"] + dy) not in skip]
    return (me["x"] + min(at)[1], me["y"] + min(at)[2]) if at else None


def held(social, at) -> dict | None:
    """What the worker at `at` holds, as the game last said: {"in", "fuel", "out", "burn", ...}; None: never said
    (looked at first: the take's list); {}: none in reach, or no memory to keep it in."""
    if at is None or social is None:
        return {}
    return (getattr(social, "works", None) or {}).get(at)


def fuel(inv: dict):
    """What it burns from the pack: the first the game lists (works.py FUEL) that the pack holds; None."""
    return next((f for f in FUEL if inv.get(f)), None)


def fuelled(r, inv: dict, state: dict | None) -> bool:
    """Can the work go on: something burns or waits in the worker, the pack holds something to burn, or it is made."""
    state = state or {}
    return bool(state.get("out", {}).get(r.name) or state.get("fuel") or state.get("burn", 0) > 0 or fuel(inv))


def lacks(r, inv: dict, state: dict) -> list:
    """What a work still lacks from the pack: its input, less what the worker holds already; nothing once made."""
    state = state or {}
    if state.get("out", {}).get(r.name):
        return []
    return [k for k, n in r.inputs.items() if inv.get(k, 0) + state.get("in", {}).get(k, 0) < n]


def free(r, state: dict | None) -> bool:
    """Does the worker take this work: its in place empty or holding the same input, its out place empty or holding
    the same thing (the game's: one kind a place)."""
    state = state or {}
    return set(state.get("in", {})) <= set(r.inputs) and set(state.get("out", {})) <= {r.name}


def step(r, inv: dict, state: dict | None, at, mine: bool, tick=None):
    """At the worker: looked into when never heard of; what it made taken out; another input or another thing made in it taken out first (its own
    worker only: `mine`; else None); its input stored, what one work takes; one piece to burn when nothing burns;
    else, at work: None while the game's state says the work goes (`left` seconds when told, at `tick`), a wait the
    body chooses, woken by the game's works event once it is made (#194: an empty take each decision, ~30 an
    ingot); a take once it is due and nothing came (the event unheard, out of hearing)."""
    x, y = at
    if state is None:
        return "take", {"x": x, "y": y, "list": True}       # (what it holds, never heard: looked at first)
    k, n = next(iter(r.inputs.items()))
    out, inside = state.get("out", {}), state.get("in", {})
    if out and (r.name in out or mine):
        return "take", {"x": x, "y": y}
    if other := next((i for i in inside if i != k), None):
        return ("take", {"x": x, "y": y, "item": other, "n": inside[other]}) if mine else None
    if out:
        return None
    if inside.get(k, 0) < n:
        return "store", {"x": x, "y": y, "item": k, "n": n - inside.get(k, 0)}
    if not state.get("fuel") and state.get("burn", 0) <= 0:
        return "store", {"x": x, "y": y, "item": fuel(inv), "n": 1}
    if tick is not None and state.get("left") and tick < state.get("told", tick) + state["left"] * TICK_HZ:
        return None
    return "take", {"x": x, "y": y}


def heard(social, obs):
    """Keep what the game says of a worker near it (its "works" events: stored, taken, made), and the workers it set
    down itself (its "tile" events: its own, emptied of another's things at need)."""
    me = obs.get("self") or {}
    for ev in obs.get("events") or []:
        if "dx" not in ev or "x" not in me:
            continue
        at = (me["x"] + ev["dx"], me["y"] + ev["dy"])
        if ev.get("type") == "works":
            social.__dict__.setdefault("works", {})[at] = {**(ev.get("works") or {}), "told": obs.get("tick")}
        elif ev.get("type") == "tile" and ev.get("by") == me.get("name") and ev.get("cause") == "place" and ev.get("block") in WORKERS:
            social.__dict__.setdefault("workers", set()).add(at)


def told(social, args: dict, works, tick=None):
    """Keep the worker's state a store or a take answered with (heard or not), and the tick it was told at."""
    if works is not None and "x" in args:
        social.__dict__.setdefault("works", {})[(args["x"], args["y"])] = {**works, "told": tick}


def mine(social, at) -> bool:
    """Is the worker at `at` its own: one it set down."""
    return at in (getattr(social, "workers", None) or ())


def fact(r, inv: dict, obs, social=None) -> str:
    """What stands between the pack and a work, in words ("" when nothing does): no worker in reach, nothing to
    burn, the worker in reach holding another thing."""
    from .facts import counted
    at = near(obs, r.station)
    state = held(social, at) or {}
    out = "" if at is not None else f"; no {r.station} in reach"
    out += "" if fuelled(r, inv, state) else f"; nothing to burn: {' or '.join(FUEL)}"
    if not free(r, state):
        out += f"; the {r.station} in reach holds {counted({**state.get('in', {}), **state.get('out', {})})}: take it out first"
    return out
