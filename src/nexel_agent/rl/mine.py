"""Mining (#131): ore out of the land's stone, as a player gets it. Ore lies in the stone at its own heights (the game's
ores.py: coal from +2 down) and shows only where it meets the air (the observation's "ores": 4 tiles round, 3 layers
under, 4 over); a cell inside the land is dug from beside it, from one's feet to one's head (h to h + 2). So, with a
pickaxe of the ore's tier: a stairway down, away from the home, to under the ore's top - the cells ahead, head to feet,
dug, a step down - then a tunnel on at that height (head and body cells ahead dug, a step), which lays bare some six
cells of stone a step, till the ore shows; the ore beside it in reach is dug, the ore seen further is tunnelled to.
The way back up is the walk home's (rl/site.py climb_out cuts and jumps the steps).

What it knows of the cells it dug is the game's answer (social.up_laid "dug", rl/social.py); a cell that will not dig
(air already, a cave) is tried MINE_TRIES times, once a tick, then taken as open. Nothing is kept by a mere look ahead
(the mask asks for the step as the act does)."""

from nexel_worlds.ores import ORE_OF, TOOLS
from nexel_worlds.tiles import BLOCKS

SOLID_CH = {b.char for b in BLOCKS if b.solid and b.name != "none"}   # (a tree, a rock on the tile's top: the game
#   stops a body under it too, at any depth - nexel-worlds#450: the tunnel and the way up turn from it)

RUN, DEEPER = 16, 3           # a tunnel this long with none of the ore seen goes this many layers lower
BACK = {"N": "S", "E": "W", "S": "N", "W": "E"}
CLOCKWISE = {"N": "E", "E": "S", "S": "W", "W": "N"}
SIDES = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
MINE_TRIES = 6                # (a tree and its stump on the tile over it are dug first: nexel-worlds#450)
UNDER = 4                     # the tunnel runs this many layers under the ore's top, or under where it began digging
                              # if that is lower: in the stone, past the earth over it (the game's "stone": earth 2)


def pick_for(inv: dict, item: str) -> str | None:
    """The best pickaxe in the pack that keeps `item` (the ore's tier or better), or None."""
    tier = ORE_OF[item].tier
    picks = [k for k, n in inv.items() if n and TOOLS.get(k, ("", -1))[0] == "pickaxe" and TOOLS[k][1] >= tier]
    return max(picks, key=lambda k: TOOLS[k][1], default=None)


def _clear(obs, me, dirs, d) -> str:
    """`d`, or the first way clockwise from it whose next tile has nothing solid on its top (the game's grid)."""
    from .site import _at
    for _ in range(4):
        if _at(obs, "grid", me["x"] + dirs[d][0], me["y"] + dirs[d][1]) not in SOLID_CH:
            return d
        d = CLOCKWISE[d]
    return d


def _known_open(obs, social, X, Y, z) -> bool:
    """Is the cell air by what it knows, not by tries: dug by it, or over the land's top out of a cave."""
    from .site import level_at
    return (X, Y, z, "dug") in social.up_laid or bool(not obs["self"].get("in_cave") and obs.get("heights") and z > level_at(obs, X, Y))


def _open(obs, social, X, Y, z, tick) -> bool:
    """Is the cell (X, Y, z) air: over the land's top there (the view's heights, out of a cave: in one they read the
    cave's floor, seed 306), dug by it (the game said so), or tried MINE_TRIES times without digging?"""
    if _known_open(obs, social, X, Y, z):
        return True
    tries, last = social.__dict__.setdefault("mine_tries", {}), social.__dict__.setdefault("mine_at", {})
    k = (X, Y, z)
    if tries.get(k, 0) >= MINE_TRIES:
        return True
    if last.get(k) != tick:
        tries[k], last[k] = tries.get(k, 0) + 1, tick
    return False


def _way(social, me, dirs, home):
    """The way it digs: the one it has, else straight away from its home (or east)."""
    d = social.__dict__.get("mine_dir")
    if d in dirs:
        return d
    if home:
        ax, ay = me["x"] - home[0], me["y"] - home[1]
        want = (1 if ax >= 0 else -1, 0) if abs(ax) >= abs(ay) else (0, 1 if ay >= 0 else -1)
        d = next((k for k, v in dirs.items() if v == want), None)
    social.mine_dir = d or next(k for k, v in dirs.items() if v == (1, 0))
    return social.mine_dir


def mine(obs, item, social, dirs, pick_step=None):
    """The next tool call to get the ore `item` out of the stone, or None (no pickaxe and none to make: `pick_step`)."""
    me, tick = obs["self"], obs.get("tick", 0)
    pick = pick_for(me.get("inventory", {}), item)
    if pick is None:                                    # (how to make one: asked only now - its walk has its ways)
        return pick_step() if callable(pick_step) else pick_step
    h = me.get("z", 0)
    o = next((o for o in obs.get("ores") or [] if o.get("ore") == item and o["z"] <= h + 2), None)   # (the nearest seen,
    #   the game's order, not over its head's height: no climb lands under it - seed 209 stepped to and fro under one)
    if o is not None:
        dx, dy, z = o["dx"], o["dy"], o["z"]
        d = next((k for k, v in dirs.items() if v == (dx, dy)), None)
        if d is not None and h <= z <= h + 2:          # (beside it, from its feet to its head: dug)
            return "dig", {"dir": d, "z": z, "x": me["x"] + dx, "y": me["y"] + dy, "with": pick}
        if (dx, dy) == (0, 0) and z <= h:              # (under its feet: dug down onto it, and it)
            return "dig_down", {"with": pick}
        if (dx, dy) != (0, 0):                         # (further: the tunnel turns toward it, down if it lies lower)
            want = (1 if dx > 0 else -1, 0) if abs(dx) >= abs(dy) else (0, 1 if dy > 0 else -1)
            social.mine_dir = next(k for k, v in dirs.items() if v == want)
    d = social.mine_dir = _clear(obs, me, dirs, _way(social, me, dirs, getattr(social, "home", None)))
    fx, fy = social.__dict__.setdefault("mine_from", (me["x"], me["y"]))
    X, Y = me["x"] + dirs[d][0], me["y"] + dirs[d][1]
    if abs(X - fx) + abs(Y - fy) > WALK - 4:            # (no further than a walk back from where it began - a tunnel
        d = social.mine_dir = BACK[d]                   # 130 tiles long had no walk out, seed 306: it turns back, lower)
        social.mine_turns = social.__dict__.get("mine_turns", 0) + 1
        X, Y = me["x"] + dirs[d][0], me["y"] + dirs[d][1]
    top = social.__dict__.setdefault("mine_top", h)    # (where it began digging: kept till it lets the mine go)
    deeper = DEEPER * (social.__dict__.get("mine_turns", 0) * (WALK // RUN) + (abs(me["x"] - fx) + abs(me["y"] - fy)) // RUN)   # (none found this far on: lower - seed 600's
    down = h > (o["z"] if o is not None else max(min(ORE_OF[item].top, top) - UNDER - deeper, ORE_OF[item].bottom))   # coal lay at -9 to -13)
    for z in (h + 2, h + 1, h) if down else (h + 2, h + 1):
        if not _open(obs, social, X, Y, z, tick):
            return "dig", {"dir": d, "z": z, "x": X, "y": Y, "with": pick}
    return "step", {"dir": d}



WALK = 60                     # the game's move_to finds a way up to 64 tiles


def out(obs, social, dirs=None):
    """The way up out of its own mine (anything but mining, down there: the walk home, a gather of wood): the game's
    walk to where it began digging, up its own stairway; that walk found shut (its tunnel cut by its own stairs further
    down, seed 7), steps cut up through the stone beside it - the cell over its head dug (the game's: its height + 2),
    the one ahead at that height, a jump onto the step. None when it is not down a mine of its own; under the sky
    again, the mine is let go."""
    st = social.__dict__ if social is not None else {}
    if st.get("mine_from") is None:
        return None
    me, (fx, fy), tick = obs["self"], st["mine_from"], obs.get("tick", 0)
    h = me.get("z", 0)
    if not me.get("in_cave") and h >= st.get("mine_top", 0):     # (out, as high as it began: the mask asks too, each tick)
        for k in ("mine_from", "mine_top", "mine_dir", "mine_turns", "mine_up"):
            st.pop(k, None)
        return None
    from .site import no_way
    if abs(me["x"] - fx) + abs(me["y"] - fy) <= WALK and (fx, fy) not in no_way(social):
        return "move_to", {"x": fx, "y": fy}
    dirs = dirs or SIDES
    d = st["mine_up"] = _clear(obs, me, dirs, st.get("mine_up") or CLOCKWISE.get(st.get("mine_dir"), "N"))
    X, Y = me["x"] + dirs[d][0], me["y"] + dirs[d][1]
    pick = pick_for(me.get("inventory", {}), "coal")
    w = {"with": pick} if pick else {}
    if not _open(obs, social, me["x"], me["y"], h + 2, tick):
        return "dig", {"dir": "up", **w}
    if not _open(obs, social, X, Y, h + 2, tick):
        return "dig", {"dir": d, "z": h + 2, "x": X, "y": Y, **w}
    return ("step" if _known_open(obs, social, X, Y, h + 1) else "jump"), {"dir": d}   # (a step only where it is
    #   known open: the tries are a dig's, and none is dug there - seed 306 stepped into the stone 300 times)
