"""Where a build goes (rl/build.py): the nearest spot in view where all it stands on is open, flat land, away from
water (it runs onto flat land: nexel_worlds/flow.py); kept flat, a pit dug in it since found to be filled."""

import math

from .chars import VIEW_R
from nexel_worlds.sim.storeys import STOREY
from .chars import WATER, YOU
from nexel_worlds.tiles import GROUNDS
from nexel_worlds.tiles import REACH as TILE_REACH
from . import chars

REACH = TILE_REACH["use"]          # (a piece is laid from where it stands: the hut's corners are this far from its middle)
WET = 8                     # tiles from water a build is not sited
LIQUID_CH = {chars.ch(g.name) for g in GROUNDS if g.liquid}                                       # (no home on water, nor its path)


def _at(obs, key, X, Y):
    me, rows = obs["self"], obs.get(key)
    gx, gy = X - me["x"] + VIEW_R, Y - me["y"] + VIEW_R
    if not rows or not (0 <= gy < len(rows) and 0 <= gx < len(rows[gy])):
        return None
    return rows[gy][gx]


def flat(obs, X, Y, plan=None, base=None) -> bool:
    """The hut whose inside's top-left is (X, Y) stands on one level, clear of a hill's rim: no lower tile beside it,
    diagonals too (the game builds nothing there: world.rim). A pit dug in it since makes it no site."""
    plan = plan or _hut()
    if not obs.get("heights"):
        return True                                          # (no relief in view at all)
    lv = next((h for sx, sy in footprint_first(plan) if (h := _land(obs, X, Y, plan, sx, sy, base))
               is not None), None)                 # (its ground out of view: read on what of it is in view - the T on
    if lv is None:                                 # seed 203 gave up four sites gathering beside them; none in view:
        return True                                # unknown, not uneven)
    for dx, dy in plan.clear | plan.rim:                     # (its own tiles and those round them: a compound's
        h = _land(obs, X, Y, plan, dx, dy, base)             # ground between its parts is the land's own)
        if h is None or (dx, dy) in plan.dug_tiles:          # (its own trench and room dug: no pit to fill)
            continue                                         # (out of view: unknown, not lower - r59 left home after
        if h < lv or ((dx, dy) in plan.clear and h != lv):   # home each time it walked 9 tiles off)
            return False
        if h - lv > _over(plan).get((dx, dy), 99) - STOREY:  # (a block over the land leaves a storey to stand under
            return False                                     # it, the game's rule: a hill under the eaves, unroofed)
    return True


def _over(plan) -> dict:
    """{(dx, dy): the lowest layer of a block over that tile} beyond the plan's own ground: its roof's overhang."""
    if getattr(plan, "_over", None) is None:
        plan._over = {}
        for x, y, z, _ in plan.cells:
            if z > 0 and (x, y) not in plan.clear:
                plan._over[(x, y)] = min(z, plan._over.get((x, y), z))
    return plan._over


def level_at(obs, X, Y) -> int:
    """The land's level at a tile, from the observation's heights (none sent: all the low ground, 0)."""
    from .actions import LEVEL
    return LEVEL.get(_at(obs, "heights", X, Y), 0) if obs.get("heights") else 0


def stand_rise(obs, hx, hy, plan, land, base=None):
    """{a plan stand -> how far its tile's real ground is over the home's land}: the plan counts a stand on the land at
    the home's level, but the game counts from where the body stands - on the slope by the home, 5 layers under the
    cell, a dig was refused out_of_range 60 times (#297). The tile's level as the heights show it, the plan's own laid
    land left out (_land); a stand not on the land (a dug way, a floor) is at its own height."""
    return lambda s: 0 if s[2] or (h := _land(obs, hx, hy, plan, s[0], s[1], base)) is None else h - land


def cell_inside(obs, hx, hy, plan, land, base=None):
    """{a plan cell -> is it inside the land}: under its tile's current top, as the heights show it (the game's: a z that
    is not one of the tile's surfaces, sim/underground.py dig_land) - dug from beside it, not from above."""
    return lambda c: (h := _land(obs, hx, hy, plan, c[0], c[1], base)) is not None and land + c[2] < h


def _built_over(plan) -> dict:
    """{(dx, dy): the lowest layer of the plan's own land laid over that tile (stone, earth: what the heights show)}."""
    from .structure import LAND_IN_CELL
    if getattr(plan, "_built_over", None) is None:
        plan._built_over = {}
        for x, y, z, p in plan.cells:
            if z > 0 and p in LAND_IN_CELL:
                plan._built_over[(x, y)] = min(z, plan._built_over.get((x, y), z))
    return plan._built_over


def _land(obs, X, Y, plan, dx, dy, base=None):
    """The land's level at the plan's tile (dx, dy) as the view's heights show it, or None: out of view, or read on
    the build itself - a stone or earth roof is land laid up there, and the heights show its top (live trial 10: from
    the far end of a stone-roofed house the land under the roof read 7 high, the site 'dug into', 45 minutes of walks
    to fill a pit that was the roof). Only its own: at the home's kept level `base` plus the plan's height there or
    over, the plan's own land laid; with no level kept, nothing is dropped (#213)."""
    from .actions import LEVEL
    h = LEVEL.get(_at(obs, "heights", X + dx, Y + dy))
    over = _built_over(plan).get((dx, dy))
    if h is None or over is None or base is None:
        return h
    return None if h >= base + over else h          # (its own laid land - a roof, a dirt wall up to it: not its land)


def inside_walls(plan) -> list:
    """The plan's ground tiles inside the box of its walls (all of them for a plan with none): the home's own."""
    tiles = list(dict.fromkeys((*plan.ground, *sorted(plan.clear))))
    walls = [(x, y) for x, y, z, p in plan.cells if p == "wall"]
    if not walls:
        return tiles
    x0, x1, y0, y1 = min(x for x, _ in walls), max(x for x, _ in walls), min(y for _, y in walls), max(y for _, y in walls)
    return [t for t in tiles if x0 <= t[0] <= x1 and y0 <= t[1] <= y1]


def footprint_first(plan) -> list:
    """The plan's ground tiles, those inside its walls first and its path's after: a level is read off the home, never
    off its path's far end (#213: a path running up a slope read 9 for a home on 5 to 8)."""
    inside = inside_walls(plan)
    return inside + [t for t in dict.fromkeys((*plan.ground, *sorted(plan.clear))) if t not in inside]


def _pit(obs, X, Y, plan=None, base=None, skip=lambda t: False):
    """A tile in reach of a stand that is lower than the spot, on or beside it: ((x, y), the stand), or None. Not one
    with something over it (the view's roofs: a cave under the land, or a roof - the game puts earth on open ground
    only, storeys.raise_land: 1884 decisions of `place dirt` refused bad_target over a cave, #326), nor one `skip`
    says the game refused enough."""
    plan = plan or _hut()
    sx, sy = plan.ground[0]
    lv = _land(obs, X, Y, plan, sx, sy, base)
    for dx, dy in sorted(plan.clear | plan.rim, key=lambda q: (q[0], q[1])):
        h = _land(obs, X, Y, plan, dx, dy, base)
        if (dx, dy) in plan.dug_tiles or _at(obs, "roofs", X + dx, Y + dy) == "1" or skip((X + dx, Y + dy)):
            continue
        s = next((s for s in plan.ground if max(abs(s[0] - dx), abs(s[1] - dy)) <= REACH), None)
        if h is not None and lv is not None and h < lv and s is not None:
            return (X + dx, Y + dy), s
    return None


def climb_out(obs, social, tx, ty, dirs, tool_for, ground_ch):
    """Every walk toward (tx, ty) found no way (a hollow deeper than a climb: the game drops any height, climbs one
    layer - seed 704, a round home, fell 3 into one walking home): a tile on toward it, the side the nearest its way
    first - stepped onto if a climb, else dug down a layer (as a player cuts steps out of a pit), or None."""
    from .actions import LEVEL
    me = obs["self"]
    here = LEVEL.get(_at(obs, "heights", me["x"], me["y"]))
    if here is None:
        return None
    for d, (i, j) in sorted(dirs.items(), key=lambda kv: -(kv[1][0] * tx + kv[1][1] * ty)):
        X, Y = me["x"] + i, me["y"] + j
        h = LEVEL.get(_at(obs, "heights", X, Y))
        if h is None or i * tx + j * ty <= 0 or _at(obs, "grid", X, Y) not in ground_ch:
            continue                                         # (on toward it, bare ground)
        if here <= h <= here + 1:
            no_way(social).clear()                           # (a step up: the ways found shut from below, tried again)
            return "move_to", {"x": X, "y": Y}
        if h > here + 1:
            return "dig", {"dir": d, "z": h, "x": X, "y": Y, **({"with": w} if (w := tool_for(obs, d)) else {})}
    return None


def _bump(obs, X, Y, plan, ground_ch, laid=frozenset(), base=None):
    """A tile of the site higher than its land, with a lower one of it beside to dig it down from: ((x, y, its
    level), (x, y) the tile beside, the way from there to it), or None (the inverse of _pit). Not one whose top is a
    block it laid (`laid`: social.up_laid - its walls are blocks, #141, and read as a bump were dug back out)."""
    lv = next((h for p in footprint_first(plan) if (h := _land(obs, X, Y, plan, *p, base)) is not None), None)
    if lv is None:
        return None
    ways = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
    for dx, dy in sorted(plan.clear):
        h = _land(obs, X, Y, plan, dx, dy, base)
        if h is None or h <= lv or (dx, dy) in plan.dug_tiles or (dx, dy) in getattr(plan, "steps", ()) \
                or _at(obs, "grid", X + dx, Y + dy) not in ground_ch or (X + dx, Y + dy, h, "block") in laid:
            continue                                         # (bare land: not a flight of its stairs, nothing on it)
        for d, (i, j) in ways.items():                       # (from a tile at the land's level, open, in view)
            sx, sy = X + dx - i, Y + dy - j
            if _land(obs, X, Y, plan, dx - i, dy - j, base) == lv and _at(obs, "grid", sx, sy) in ground_ch | {YOU}:
                return (X + dx, Y + dy, h), (sx, sy), d
    return None


def site(obs, ground_ch, plan=None, clearable=frozenset(), every=False) -> tuple | None:
    """The plan's origin (the hut's inside top-left) at the nearest spot in view where it stands on flat, open ground.
    A build wider than the view (an annex beside a house: 20 tiles, the view 19) is judged on what of it is in view,
    its first floor tile in it: the rest is seen walking there, and mended or the spot given up (rl/build.py) - it
    stood on 5 of 10 fresh seeds only where the hut's spot, chosen first, happened to hold it."""
    plan = plan or _hut()
    me = obs["self"]
    best, found = None, []
    x0, y0, x1, y1 = plan.box()
    sx, sy = plan.ground[0]
    wide = x1 - x0 > 2 * VIEW_R - 3 or y1 - y0 > 2 * VIEW_R - 3
    wet = _near_water(obs)
    for oy in range(-VIEW_R + 1 - sy, VIEW_R - sy) if wide else range(-VIEW_R + 1 - y0, VIEW_R - 1 - y1):
        for ox in range(-VIEW_R + 1 - sx, VIEW_R - sx) if wide else range(-VIEW_R + 1 - x0, VIEW_R - 1 - x1):
            X, Y = me["x"] + ox, me["y"] + oy
            chs = [_at(obs, "grid", X + dx, Y + dy) for dx, dy in plan.clear]
            if all(ch in (ground_ch - LIQUID_CH) | {YOU} | clearable or wide and ch is None for ch in chs) \
                    and not any((X + dx, Y + dy) in wet for dx, dy in plan.clear) and flat(obs, X, Y, plan):
                d = math.hypot(ox + sx, oy + sy) + 2 * sum(ch in clearable for ch in chs) + sum(ch is None for ch in chs)
                found.append((d, (X, Y), sum(ch in clearable for ch in chs)))   # (every: all, the nearest first)
                if best is None or d < best[0]:
                    best = (d, (X, Y))
    return sorted(found) if every else best and best[1]


def _near_water(obs) -> set:
    """The tiles water in view may run onto: a river's, a lake's, running water's, and WET tiles round each (the game's
    water runs 7 tiles over flat land from its source: nexel_worlds/flow.py) - a build there floods (#69)."""
    me, rows = obs["self"], obs.get("grid") or []
    water = [(me["x"] + gx - VIEW_R, me["y"] + gy - VIEW_R) for gy, r in enumerate(rows) for gx, ch in enumerate(r)
             if ch in LIQUID_CH or ch == WATER]
    return {(x + i, y + j) for x, y in water for i in range(-WET, WET + 1) for j in range(-WET, WET + 1)}


def _hut():
    from .build import HUT
    return HUT


TRIES = 4                     # (a dig refused this often from one stand: tried from another side - seed 21's mushroom,
                              # "behind the land", dug at 199 times from the same tile; a dig still under way is no try:
                              # a rock takes 54 ticks, the T's on seed 7 was given up and walked from forever)


def tried(social, X, Y, here, count=True, at=None) -> bool:
    """Has clearing (X, Y) from `here` been tried TRIES times (counting this try, unless count is False)? A try is
    counted once at the game's tick `at`: the home's step is asked for more than once a decision (the mask, the act,
    the step after a way found shut), and a stump dug once from a doorway was given up as dug at four times."""
    t = social.__dict__.setdefault("clear_tries", {})
    last = social.__dict__.setdefault("clear_at", {})
    if t.get((X, Y, here), 0) >= TRIES:
        return True
    if count and (at is None or last.get((X, Y, here)) != at):
        t[(X, Y, here)] = t.get((X, Y, here), 0) + 1
        last[(X, Y, here)] = at
    return False


def _reach(social):
    """What the game refused as out of reach (social.refused's "reach" entries): {(x, y): entry}."""
    return {k[:2]: e for k, e in (getattr(social, "refused", None) or {}).items() if k[2] == "reach"}


def let_go(social, me: dict) -> set:
    """Tiles a dig, a take or a store from where it stands was refused TRIES times as out of reach (a tree or a furnace
    'behind the land', from a cave under it): looked past from here, and from another stand asked again."""
    here = (me["x"], me["y"])
    return {at for at, e in _reach(social).items() if e["stands"].get(here, 0) >= TRIES}


def reach_new_pick(social, at, pick) -> None:
    """A tool better than the one a refusal at `at` was asked with: asked again from every stand (a dig up refused for
    lack of one, need_tool)."""
    e = _reach(social).get(at)
    if e and e.get("with") != pick:
        e["stands"], e["with"] = {}, pick
        e.pop("gave_up", None)


def give_up(social, at, why) -> None:
    """The target `at` given up: every stand it could be asked from was refused, or the walk to each found no way; `why`
    is told to the planner (reach_told) until it is asked again (social.reach_again, a better pick)."""
    e = _reach(social).get(at)
    if e is not None:
        e["gave_up"] = why


def given_up(social) -> set:
    """The targets given up (give_up), as (x, y): looked past from anywhere until asked again."""
    return {at for at, e in _reach(social).items() if e.get("gave_up")}


def refused_stands(social, at) -> set:
    """The stands (x, y) the target `at` was refused TRIES times from: none is walked to for it again."""
    return {st for st, n in (_reach(social).get(at) or {"stands": {}})["stands"].items() if n >= TRIES}


def _after(social, at, e) -> str:
    """What the body does about a target refused as out of reach: a worker given up (give_up), and what it still holds;
    else looked past from the stands refused and asked again from another (let_go)."""
    if e.get("gave_up"):
        st = (getattr(social, "works", None) or {}).get(at) or {}
        inside = {k: n for part in ("in", "out") for k, n in (st.get(part) or {}).items() if n}
        return (f", your body gave it up: {e['gave_up']}" + (" (it still holds " + ", ".join(f"{n} {k}" for k, n in inside.items()) + ")"
                if inside else "") + "; it is asked again when you try again")
    return ", your body looks past it from those stands and asks again from another stand"     # (as let_go does)


def reach_told(obs, social) -> str | None:
    """What the game refused as out of reach from its stands, for the planner, latest first: the body asks again from
    another stand, or it gave it up and why (give_up: every stand in reach refused, or no way to the ones left)."""
    from .facts import compass
    me = obs["self"]
    es = sorted(((at, e) for at, e in _reach(social).items() if any(n >= TRIES for n in e["stands"].values())), key=lambda ae: -ae[1]["at"])
    side, up = [x for x in es if x[1]["item"] != "dig up"][:3], [x for x in es if x[1]["item"] == "dig up"][:1]
    lines = ["The game refused these as out of reach: " + "; ".join(
        f"{e['item']} {compass(at[0] - me['x'], at[1] - me['y'])}: \"{e['why']}\" ({e['n']} times, from {len(refused_stands(social, at))} stands)"
        + _after(social, at, e) for at, e in side) + "."] if side else []
    lines += [f"The game refused your dig up where you stand: \"{e['why']}\" ({e['n']} times); it is asked again with a better "
              f"pickaxe or when you try again." for at, e in up]
    return " ".join(lines) or None


def no_way(social) -> set:
    """Tiles a walk of the builder's found no way to (a workbench walled in): crafting looks past them."""
    return social.__dict__.setdefault("no_way", set()) if social is not None else set()


def fresh(social, laid: set):
    """Ways found shut are tried again once the build has grown (`laid`: its cells laid, (x, y, z)): a stand up a
    storey has no way to it until its flight is laid - the tower on seed 304, its last roof cell's stand shut for good,
    one cell left. A refused cell is tried again only when a piece was laid under or beside it: what the game asks of a
    block (something solid under or beside it), not any piece anywhere - live, every piece laid reset them all and the
    same pieces were refused 84 times (#212)."""
    old = social.__dict__.get("laid_at")
    if old != laid:
        social.laid_at = set(laid)
        no_way(social).clear()
        social.__dict__.get("clear_tries", {}).clear()
        from .social import try_again
        try_again(social, near=laid - (old or set()) if old is not None else None)


def walked_nowhere(social, to: dict, me: dict) -> bool:
    """A walk ordered TRIES times from the same tile: the way is shut (the T on seed 7: a walk to a workbench with no
    path, ordered 199 times); kept in no_way."""
    if tried(social, to["x"], to["y"], (me["x"], me["y"])):
        no_way(social).add((to["x"], to["y"]))
        return True
    return False


def noted(social, out):
    """`out` (way_out's step), kept in mind: shut in, then out of it - the walks found shut from inside are tried again
    (social.freed: the gather looks again at once - a pocket of old walls dug through, then no way to any wood)."""
    if social is not None and out is not None:
        social.shut = True
    elif social is not None and social.__dict__.pop("shut", False):
        no_way(social).clear()
        social.freed = True
    return out


def way_out(obs, ground_ch, keep, dirs, tool_for, clearable=frozenset(), passable=frozenset(), social=None):
    """Walled in - its own wall, a rock, a bush round the open ground it stands on, the pocket closed inside its view
    (the T on seed 7: every walk "no path", 199 times; live trial 12: a hut's stone walls begun before the design came
    and the garden's fence laid across their open side, 50 minutes of walks to stands outside) - a dig through what
    is not the home's, the nearest way out, walked to inside the pocket; None when the ground it stands on goes on
    out of view. A door or a gate is a way through (`passable`), and so is a tile someone stands on."""
    from .social import BODY_CH, refused
    me, grid = obs["self"], obs.get("grid") or []
    if not grid:
        return None
    here, open_ = (me["x"], me["y"]), ground_ch | LIQUID_CH | set(passable) | BODY_CH   # (water is swum: no wall;
    #   someone standing there stands on ground - Mira in the one gap left read as a wall, the bench it had just put
    #   down dug back up to get out, put down again, 130 times on one tile, #365)
    lv = (lambda p: level_at(obs, *p)) if obs.get("heights") else (lambda p: 0)   # noqa: E731  (blocks put two high
    pocket, todo = {here}, [here]                            # over the ground are a wall too: walls are blocks, #141)
    while todo:
        x, y = todo.pop()
        for dx, dy in dirs.values():
            q = (x + dx, y + dy)
            ch = _at(obs, "grid", *q)
            if ch is None:
                return None                                  # (the ground goes on out of view: no pocket)
            if q not in pocket and ch in open_ and lv(q) <= lv((x, y)) + 1:
                pocket.add(q)
                todo.append(q)
    rim = sorted(((p, q) for p in pocket for q in ((p[0] + dx, p[1] + dy) for dx, dy in dirs.values())
                  if q not in pocket and (q not in keep or _at(obs, "grid", *q) in clearable)   # (a tree on its own
                  and not (social is not None and refused(social, *q, lv(q), 1, stand=p, items=("dig",)))),   # (nor what the game refused to dig: water's bottom, #263; out of range, of its stand, #299)
                 key=lambda pq: (abs(pq[0][0] - here[0]) + abs(pq[0][1] - here[1]), pq))   # ground: cleared anyway -
    if not rim:                                              # the round home on seed 203: its walls, two trees round it)
        return None
    (sx, sy), (qx, qy) = rim[0]
    if (sx, sy) != here:
        return "move_to", {"x": sx, "y": sy}
    d = next(k for k, v in dirs.items() if v == (qx - sx, qy - sy))
    top = {"z": lv((qx, qy))}                                # (a wall of blocks: its top one first; the height always, so the
    #   game's refusal of the cell is kept by it, #263)
    return "dig", {"dir": d, **top, **({"with": w} if (w := tool_for(obs, d)) else {})}


SEARCH = tuple((dx * k, dy * k) for k in (1, 2)                # (a view's walk each way in turn, then two views)
               for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)))


def _look_further(obs, social, plan):
    """No spot in view for a drawn build: a view's walk from where it began looking, a way at a time, a look again
    there, as a player goes looking for flat land; the next way once there with none, or stuck (the sea in the way).
    The hut, the body's own, is sited in view or not at all, as it was trained."""
    if plan is _hut():
        return None
    me, t = obs["self"], obs.get("tick")
    pos = (me["x"], me["y"])
    s = getattr(social, "search", None)
    if s is None:
        s = social.search = {"from": pos, "i": 0, "seen": None, "stuck": 0}
    while s["i"] < len(SEARCH):
        dx, dy = SEARCH[s["i"]]
        tx, ty = s["from"][0] + dx * (VIEW_R - 1), s["from"][1] + dy * (VIEW_R - 1)
        if s["seen"] is not None and s["seen"][1] != t:      # (ticks went by: moved, or not)
            s["stuck"] = s["stuck"] + 1 if s["seen"][0] == pos else 0
        if s["seen"] is None or s["seen"][1] != t:
            s["seen"] = (pos, t)
        if max(abs(tx - pos[0]), abs(ty - pos[1])) <= 2 or s["stuck"] >= 3:
            s["i"], s["stuck"], s["seen"] = s["i"] + 1, 0, None
            continue
        return "move_to", {"x": tx, "y": ty}
    if max(abs(pos[0] - s["from"][0]), abs(pos[1] - s["from"][1])) > VIEW_R:   # (none round there: it goes on looking
        social.search = None                                 # from where it got to - seed 702, a two-storey house)
        return _look_further(obs, social, plan)
    return None
