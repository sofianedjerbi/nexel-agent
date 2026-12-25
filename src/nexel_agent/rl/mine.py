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
from nexel_worlds.landblocks import LAND_BLOCKS
from nexel_worlds.tiles import BLOCKS
from . import chars
from .social import hopped, refused, shut

SOLID_CH = {chars.ch(b.name) for b in BLOCKS if b.solid and b.name != "none"}   # (a tree, a rock on the tile's top: the game
#   stops a body under it too, at any depth - nexel-worlds#450: the tunnel and the way up turn from it)

RUN, DEEPER = 16, 3           # a tunnel this long with none of the ore seen goes this many layers lower
DEEPEST = 16                  # and no lower than this under where it began, 8 more each round of its bounds with none
                              # found (coal round a spawn: 4 to 15 down; a mine to
                              # -49 took 560 decisions for one coal, and as long to climb out - board seed 603)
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


def _clear(obs, me, dirs, d, social=None, tunnel=False) -> str:
    """`d`, or the first way clockwise from it whose next tile has nothing solid on its top (the game's grid), into
    stone it has not dug at its head's height before any it has (between two trees over its tunnel it went back and
    forth in it, 2861 decisions - seed 7)."""
    from .site import _at, level_at
    ways = [d, CLOCKWISE[d], CLOCKWISE[CLOCKWISE[d]], CLOCKWISE[CLOCKWISE[CLOCKWISE[d]]]]
    ways = [w for w in ways if not shut(social, me["x"] + dirs[w][0], me["y"] + dirs[w][1], me.get("z"))] or ways   # (not where the game said a step is blocked: a bench it set in its tunnel)
    clear = [w for w in ways if _at(obs, "grid", me["x"] + dirs[w][0], me["y"] + dirs[w][1]) not in SOLID_CH
             or tunnel and me.get("in_cave") and level_at(obs, me["x"] + dirs[w][0], me["y"] + dirs[w][1]) > me.get("z", 0)   # (a tree on the land, over
             or tunnel and social is not None and (me["x"] + dirs[w][0], me["y"] + dirs[w][1], me.get("z", 0) + 1, "dug") in social.up_laid]
    #   its feet, under land - the rock is what stands at its level -, or over a tunnel it dug: no stop to the tunnel under it - nine layers down it turned at every tree
    #   above and walked its 7 tiles to and fro, 3900 decisions, seed 2008)
    if d in clear:
        return d                                        # (its way, as it goes or toward an ore it sees)
    dug = social.up_laid if social is not None else set()
    fresh = [w for w in clear if (me["x"] + dirs[w][0], me["y"] + dirs[w][1], me.get("z", 0) + 1, "dug") not in dug]
    back = getattr(social, "came_from", None)                       # (the tile it came from: the way back is the last it takes, a
    ahead = [w for w in fresh or clear if (me["x"] + dirs[w][0], me["y"] + dirs[w][1]) != back]   # tunnel shut ahead was walked to and fro)
    return (ahead or fresh or clear or [d])[0]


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
    """The way it digs: the one it has, else straight away from its home, so as not to dig under it (or east)."""
    d = social.__dict__.get("mine_dir")
    if d in dirs:
        return d
    if home:
        ax, ay = me["x"] - home[0], me["y"] - home[1]
        want = (1 if ax >= 0 else -1, 0) if abs(ax) >= abs(ay) else (0, 1 if ay >= 0 else -1)
        d = next((k for k, v in dirs.items() if v == want), None)
    social.mine_dir = d or next(k for k, v in dirs.items() if v == (1, 0))
    return social.mine_dir


LAND_CH = {"dirt": "d", "stone_block": "s"}        # (the view's `land`: the letters landblocks.py mat sends)
assert set(LAND_CH) == set(LAND_BLOCKS), "a block the land is made of, with no letter here: " + str(LAND_BLOCKS)


def land_rows(view, xs, ys) -> list[str]:
    """The view's `land`: what a dig of each tile's top cell gives, by the game's world.py made_of from what it sends -
    "d" earth, "s" stone (a block put there: `mats`, as landblocks.py mat writes it; else earth over the stone line,
    else stone); "-" none to dig: a ground that is not the land's own (tiles.LAND: grass, earth, ash - not a path, a
    floor, water, tilled soil), a block or a floor on it, an ore (mine() digs those)."""
    from nexel_worlds.cells import col_top
    from nexel_worlds.tiles import LAND
    g, rows = view.region, []
    for y in ys:
        row = ""
        for x in xs:
            k, i, j = view._i(x, y)
            top = col_top(view.land_col(x, y))
            if view.name(x, y) not in LAND or k in view.water or view.floors.get(k):
                row += "-"
            elif mat := (g.get("mats") or {}).get(str(k)):
                row += mat
            elif top > ord(g["stones"][j][i]) - g["sea"]:
                row += "d"
            else:
                row += "-" if str(top) in ((g.get("ores") or {}).get(str(k)) or {}) else "s"
        rows.append(row)
    return rows


def dig_land(obs, item, dirs, blocked=(), keep=()):
    """The next tool call to get `item` out of the land itself (landblocks.py LAND_BLOCKS: earth, stone), or None: the
    top cell of a tile beside that the view says gives it (`land`), dug, from its feet to its head; else a walk onto
    the nearest such tile, to dig beside it. Never the cell under its own feet: no hole it stands in (#398: no skill
    dug the land, a dirt goal could not be done)."""
    from .actions import LEVEL
    rows, me, c = obs.get("land"), obs["self"], LAND_CH.get(item)
    if not rows or c is None:
        return None
    r, hs, h = len(rows) // 2, obs.get("heights"), me.get("z", 0)
    top = lambda dx, dy: LEVEL.get(hs[r + dy][r + dx], 0) if hs else 0          # noqa: E731
    gives = lambda dx, dy: rows[r + dy][r + dx] == c and (me["x"] + dx, me["y"] + dy) not in {*blocked, *keep}   # noqa: E731
    for d, (dx, dy) in dirs.items():
        if gives(dx, dy) and h <= top(dx, dy) <= h + 2:
            return "dig", {"dir": d, "z": top(dx, dy), "x": me["x"] + dx, "y": me["y"] + dy}
    near = min(((abs(dx) + abs(dy), dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if (dx, dy) != (0, 0) and gives(dx, dy)), default=None)
    return None if near is None else ("move_to", {"x": me["x"] + near[1], "y": me["y"] + near[2]})


def mine(obs, item, social, dirs, pick_step=None, keep=(), blocked=()):
    """The next tool call to get the ore `item` out of the stone, or None (no pickaxe and none to make: `pick_step`).
    `keep`: the home's tiles (rl/build.py own), never dug: the mine begins off them (#296), on a tile it has a way to
    (not one of `blocked`: no_way)."""
    me, tick = obs["self"], obs.get("tick", 0)
    pick = pick_for(me.get("inventory", {}), item)
    if pick is None:                                    # (how to make one: asked only now - its walk has its ways)
        return pick_step() if callable(pick_step) else pick_step
    h = me.get("z", 0)
    o = next((o for o in obs.get("ores") or [] if o.get("ore") == item and o["z"] <= h + 2
              and (me["x"] + o["dx"], me["y"] + o["dy"]) not in keep and not refused(social, me["x"] + o["dx"], me["y"] + o["dy"], o["z"], 1, items=("dig",))), None)   # (the nearest seen,
    #   the game's order, not over its head's height: no climb lands under it - seed 209 stepped to and fro under one)
    if o is not None:
        dx, dy, z = o["dx"], o["dy"], o["z"]
        d = next((k for k, v in dirs.items() if v == (dx, dy)), None)
        if d is not None and h <= z <= h + 2:          # (beside it, from its feet to its head: dug)
            return "dig", {"dir": d, "z": z, "x": me["x"] + dx, "y": me["y"] + dy, "with": pick}
        if (dx, dy) == (0, 0) and z <= h:              # (under its feet: dug down onto it, and it)
            return "dig_down", {"with": pick}
        if (dx, dy) != (0, 0):                         # (further: the tunnel turns toward it, down if it lies lower,
            sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)          # along its other side when that way is shut:
            wants = [w for w in ([(sx, 0), (0, sy)] if abs(dx) >= abs(dy) else [(0, sy), (sx, 0)]) if w != (0, 0)]
            ks = [next(k for k, v in dirs.items() if v == w) for w in wants]   # a rock over the tile east, the ore
            social.mine_dir = next((k for k in ks if _clear(obs, me, dirs, k, social, True) == k), ks[0])   # north-east: to and fro)
    d = social.mine_dir = _clear(obs, me, dirs, _way(social, me, dirs, getattr(social, "home", None)), social, True)
    if keep and social.__dict__.get("mine_from") is None and (
            (me["x"], me["y"]) in keep or (me["x"] + dirs[d][0], me["y"] + dirs[d][1]) in keep):
        for w in (d, CLOCKWISE[d], CLOCKWISE[CLOCKWISE[CLOCKWISE[d]]], CLOCKWISE[CLOCKWISE[d]]):   # (begun by its home: off
            T = next(((me["x"] + k * dirs[w][0], me["y"] + k * dirs[w][1]) for k in range(1, WALK)  # the home's tiles first,
                      if (me["x"] + k * dirs[w][0], me["y"] + k * dirs[w][1]) not in keep           # its way first, the next
                      and (me["x"] + (k + 1) * dirs[w][0], me["y"] + (k + 1) * dirs[w][1]) not in keep
                      and (me["x"] + k * dirs[w][0], me["y"] + k * dirs[w][1]) not in blocked), None)   # if no
            if T is not None:                               # way there: begun on them, its first digs were the site's, the
                social.mine_dir = w                         # home was sited anew, the tunnel ran under the new one, #296)
                return "move_to", {"x": T[0], "y": T[1]}
        if (me["x"], me["y"]) in keep:                  # (on them, no way off them within a walk: no mine here, as an
            return None                                 # ore with no way to it - the project tries the next, #309; off
        #                                                 them, it begins where it stands, turned from them below)
    fx, fy = social.__dict__.setdefault("mine_from", (me["x"], me["y"]))
    X, Y = me["x"] + dirs[d][0], me["y"] + dirs[d][1]
    if abs(X - fx) + abs(Y - fy) > WALK - 4:            # (no further than a walk back from where it began - a tunnel
        d = social.mine_dir = CLOCKWISE[d]              # 130 tiles long had no walk out, seed 306: it turns, lower,
        #                                                 along its bounds into stone not laid bare: back, it ran its own tunnel)
        social.mine_turns = social.__dict__.get("mine_turns", 0) + 1
        X, Y = me["x"] + dirs[d][0], me["y"] + dirs[d][1]
    if (X, Y) in keep:                                  # (its way into the home's tiles, at any height: another, one it
        if not (off := [w for w in (CLOCKWISE[d], CLOCKWISE[CLOCKWISE[CLOCKWISE[d]]], CLOCKWISE[CLOCKWISE[d]])   # can go
                        if (me["x"] + dirs[w][0], me["y"] + dirs[w][1]) not in keep               # first - _clear's, #309;
                        and abs(me["x"] + dirs[w][0] - fx) + abs(me["y"] + dirs[w][1] - fy) <= WALK - 4]):   # no further
            return None                                 # than a walk back, as the turn above, #318; none: no mine here, #309)
        d = social.mine_dir = next((w for w in off if _clear(obs, me, dirs, w, social, True) == w), off[0])
        X, Y = me["x"] + dirs[d][0], me["y"] + dirs[d][1]
    top = social.__dict__.setdefault("mine_top", h)    # (where it began digging: kept till it lets the mine go)
    deeper = DEEPER * (social.__dict__.get("mine_turns", 0) * (WALK // RUN) + (abs(me["x"] - fx) + abs(me["y"] - fy)) // RUN)   # (none found this far on: lower - seed 600's
    down = h > (o["z"] if o is not None else max(min(ORE_OF[item].top, top) - UNDER - deeper, top - DEEPEST - 8 * (social.__dict__.get("mine_turns", 0) // 4),   # coal lay
                                                  ORE_OF[item].bottom))   # at -9 to -13; no deeper than DEEPEST under where it began)
    for z in (h + 2, h + 1, h) if down else (h + 2, h + 1):
        if not _open(obs, social, X, Y, z, tick) and not refused(social, X, Y, z, 1, items=("dig",)):   # (nor what the game refused: a lake's
            return "dig", {"dir": d, "z": z, "x": X, "y": Y, "with": pick}              # bottom, 'as deep as it goes', #263)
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
        if not (obs["self"].get("in_cave") and st.get("sky_at") and obs["self"].get("z", 0) < st["sky_at"][2]):
            return None                                                           # (under a roof on the level is no descent)
        st["mine_from"], st["mine_top"], st["mine_sky"] = st["sky_at"][:2], st["sky_at"][2], True   # (down a cave of no mine of its own - a fall, a lake's
        #   bottom, a hole: the last spot it stood under the sky is the way out, seed 2013 sank to -16 with none)
    me, (fx, fy), tick = obs["self"], st["mine_from"], obs.get("tick", 0)
    h = me.get("z", 0)
    if not me.get("in_cave") and (h >= st.get("mine_top", 0) or me.get("swimming") or st.get("mine_sky")):   # (out, as high as it began: the mask asks too,
        #   each tick; or swimming: up out of its mine into a lake, no stairway to climb - it jumped at the water 2500 times, seed 2003)
        for k in ("mine_from", "mine_top", "mine_dir", "mine_turns", "mine_up", "mine_sky"):
            st.pop(k, None)
        return None
    from .site import no_way
    if not me.get("in_cave") and all(hopped(social, me["x"] + dx, me["y"] + dy, h) for dx, dy in (dirs or SIDES).values()):   # (the game refused every way
        for k in ("mine_from", "mine_top", "mine_dir", "mine_turns", "mine_up", "mine_sky"):                    # up from here - a hop on the
            st.pop(k, None)                                                                          # level, seed 2019, 2500: it is let go)
        return None
    if abs(me["x"] - fx) + abs(me["y"] - fy) <= WALK and (fx, fy) not in no_way(social):
        return "move_to", {"x": fx, "y": fy}
    dirs = dirs or SIDES
    d = _clear(obs, me, dirs, st.get("mine_up") or CLOCKWISE.get(st.get("mine_dir"), "N"), social)
    rise = lambda w: not _known_open(obs, social, me["x"] + dirs[w][0], me["y"] + dirs[w][1], h + 1)   # noqa: E731
    if not rise(d):                   # (a step cut where the stone is: along its own tunnel it only walked to and fro
        d = next((w for w in (d, CLOCKWISE[d], CLOCKWISE[CLOCKWISE[d]], CLOCKWISE[CLOCKWISE[CLOCKWISE[d]]])  # under
                  if _clear(obs, me, dirs, w, social) == w and rise(w)), d)       # the trees over it, 27 down - copper)
    d = next((w for w in (d, CLOCKWISE[d], CLOCKWISE[CLOCKWISE[d]], CLOCKWISE[CLOCKWISE[CLOCKWISE[d]]])    # (not a way a jump only
              if _clear(obs, me, dirs, w, social) == w and not hopped(social, me["x"] + dirs[w][0], me["y"] + dirs[w][1], h)), d)           # hopped on: no step there, 2019)
    from .build import own                     # (nor up through the home's tiles: its tunnel runs beside them, #309)
    keep = own(social)
    if (me["x"] + dirs[d][0], me["y"] + dirs[d][1]) in keep:
        off = [w for w in (CLOCKWISE[d], CLOCKWISE[CLOCKWISE[CLOCKWISE[d]]], CLOCKWISE[CLOCKWISE[d]])
               if (me["x"] + dirs[w][0], me["y"] + dirs[w][1]) not in keep]
        if not off:                            # (every way one of them: shut in under its home, none dug - the
            return None                        # planner's other ways out keep the home's pieces, #318)
        d = next((w for w in off if _clear(obs, me, dirs, w, social) == w
                  and not hopped(social, me["x"] + dirs[w][0], me["y"] + dirs[w][1], h)), off[0])
    st["mine_up"] = d
    X, Y = me["x"] + dirs[d][0], me["y"] + dirs[d][1]
    pick = pick_for(me.get("inventory", {}), "coal")
    w = {"with": pick} if pick else {}
    if (me["x"], me["y"]) in keep:             # (on one of them, after a fall: no dig up through it - first off it,
        for z in (h + 1, h):                   # on the level, onto the tile its way goes to, #318)
            if not _open(obs, social, X, Y, z, tick):
                return None if refused(social, X, Y, z, 1, items=("dig",)) else ("dig", {"dir": d, "z": z, "x": X, "y": Y, **w})
        return "step", {"dir": d}
    if me.get("over_head") or not _open(obs, social, me["x"], me["y"], h + 2, tick):   # (the game says a block is over
        from .site import let_go, reach_new_pick                                       # its head: no room to jump - seed 2007: 1300
        reach_new_pick(social, (me["x"], me["y"]), pick)                               # jumps refused. Its dig up refused TRIES
        return None if (me["x"], me["y"]) in let_go(social, me) else ("dig", {"dir": "up", **w})   # times from here: none, no jump
    if not _open(obs, social, X, Y, h + 2, tick):
        return "dig", {"dir": d, "z": h + 2, "x": X, "y": Y, **w}
    return ("step" if _known_open(obs, social, X, Y, h + 1) or hopped(social, X, Y, h) else "jump"), {"dir": d}   # (a step only where it is
    #   known open: the tries are a dig's, and none is dug there - seed 306 stepped into the stone 300 times)



def told(obs, social, item=None, kind="gather") -> str | None:
    """The mine's facts for the planner, while it digs one or when its goal takes an ore: its height, how far under
    where it began, and the heights the goal's ores lie at (the game's ores.py, in the game's own names). Where to
    dig is its call: its own gather of an ore digs where it stands; the ore a thing made takes is mined by its home
    (pursue.craft), unless it is already down a mine or gathers the ore first; while it builds, the ores the pieces
    left take, mined by its home (the build verb's crafts). The search below is technique."""
    from collections import Counter
    from .project import bill
    me, top = obs["self"], getattr(social, "mine_top", None)
    ores = [k for k in bill(Counter({item: 1}), {}) if k in ORE_OF] if item else []
    building = kind in ("build", "home") and getattr(social, "home", None) is not None
    if building:                                             # (what the pieces left take: the build's own crafts, #246)
        from .build import laid_by, plan_of
        from .project import lacking
        plan = plan_of(social)
        ores = [k for k in lacking(plan, laid_by(obs, social, plan), me.get("inventory") or {}) if k in ORE_OF]
    digging = getattr(social, "mine_from", None) is not None
    if not digging and not ores:
        return None
    z = me.get("z", 0)
    where = (f"You are down a cave, at height {z}, {top - z} under where you last stood under the sky"
             if getattr(social, "mine_sky", False) and top is not None else
             f"You are digging a mine, at height {z}" + (f", {top - z} under where you began" if top is not None else "")) \
        if digging else f"You stand at height {z}"
    lies = "; ".join(f"{k} lies from height {ORE_OF[k].top} down to {ORE_OF[k].bottom}" for k in ores)
    if digging or getattr(social, "home", None) is None:
        how = "an ore is dug where you stand"
    elif building:
        how = "the ore your build takes is mined by your home"                                     # (build.py by_home)
    elif kind == "craft":
        how = "the ore a thing made takes is mined by your home; to mine it elsewhere, gather the ore there first"   # (once down a mine: where it stands)
    else:
        how = "an ore is dug where you stand: to mine by your home, go home first"
    return where + (f"; {lies}; {how}." if ores else ".")
