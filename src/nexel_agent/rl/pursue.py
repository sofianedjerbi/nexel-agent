"""The `pursue` verb (#22): the goal's next step, as one game tool call - the "how" of the planner's goal. Live, it is
carried out whenever it has a step, unless the body is under attack or takes one of its own acts (a meal, sleep, a blow
back: rl/live.py, project.OWN). Read from the game's own
tables: what a recipe takes and where it is made (tiles.RECIPES), what a block drops (tiles.BLOCKS), the server's
own path finding (move_to).

- gather X: a pile with X on the ground (walk there, pick it up), else the nearest block in view that drops X, or that
  picked leaves one that does (tiles.PICKED) (walk beside it, dig it with the right tool from the pack);
- craft X: what X still lacks, one step down, the first it can get at now (gathered where something in view gives
  it - stone from a rock, though stone is made too -, else crafted); its
  station within reach (walk to one in view; carried, put down; else make one); then the craft (smelted or cooked,
  rl/works.py: stored with something to burn in its furnace or campfire, taken out once made);
- ask, give, stay (a person): walk toward them, where they are or were last seen; in reach, the ask or the give.

None: no step to take now (an item no recipe makes and nothing in view drops, a person never seen, near enough to
stay). Only numpy-free Python: it runs in the game's Python."""

import math

from .chars import VIEW_R
from .chars import WATER
from nexel_worlds.ores import ORE_OF, TIERS
from nexel_worlds.tiles import BLOCKS, PICKED

from . import works
from .works import MAKES, WORKED
from . import chars

ASK_R = 4                 # an ask is said this near the person (as a player walks up to someone to ask)
DEPTH = 4                 # a recipe chain this deep at most (pickaxe: workbench: wood)
DROPS = {}                # item: the chars of the blocks that drop it, or that picked leave one that does (a berry
_BY_NAME = {b.name: b for b in BLOCKS}        # bush picked is a bare bush, dug for fibre: the most fibre away from swamps)
for _b in BLOCKS:
    for _it in {**_b.drops, **(_BY_NAME[PICKED[_b.name][0]].drops if _b.name in PICKED else {})}:
        DROPS.setdefault(_it, set()).add(chars.ch(_b.name))
SOURCE_CH = frozenset().union(*DROPS.values())     # (every char that gives something: what saw() keeps)
STATION_CH = {b.name: chars.ch(b.name) for b in BLOCKS}
NEEDS = {chars.ch(b.name): b.needs_tool for b in BLOCKS if b.needs_tool}     # (ore: no stone from it by hand)


LOOK = ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))   # (the ways a shut walk turns to: toward)
LOOK_R = 200                      # (a search from a home stays this near it: rl/build.py gives a home up past FAR)


NEAR_HOME = 12                # a mine for its build is begun this near its home (the build's ore carried back; the
#                               planner's own gather mines where it stands - where to dig is its call, #150)

def saw(social, obs):
    """Where it saw what gives something (a tree, a rock, a bush: DROPS), each tile in view as it shows now, gone
    when seen gone: a player remembers the bushes by its home. (#121, seed 703: fiber sought from 45 tiles north of
    its home, where the stone was, walked 200 tiles out; berry bushes stood 4 tiles from its home all along.)"""
    grid, me = obs.get("grid"), obs.get("self") or {}
    if not grid or "x" not in me:
        return
    known = social.__dict__.setdefault("sources", {})
    for y, row in enumerate(grid):
        for x, ch in enumerate(row):
            if ch in SOURCE_CH:
                known[(me["x"] + x - VIEW_R, me["y"] + y - VIEW_R)] = ch
            elif ch not in chars.DRAWN_OVER:     # (someone on it: the tile unseen, kept as it was)
                known.pop((me["x"] + x - VIEW_R, me["y"] + y - VIEW_R), None)


def _rim(hs, dx, dy) -> bool:
    """Is the tile (dx, dy) from the centre on a hill's rim - a lower tile beside it, diagonals too? The game keeps
    nothing there ("cliff_edge": the cross on seed 109 put its bench down there 199 times)."""
    from .actions import LEVEL
    lv = LEVEL.get(hs[VIEW_R + dy][VIEW_R + dx])
    return lv is not None and any(LEVEL.get(hs[VIEW_R + dy + j][VIEW_R + dx + i], lv) < lv
                                  for i in (-1, 0, 1) for j in (-1, 0, 1) if 0 <= VIEW_R + dy + j < len(hs)
                                  and 0 <= VIEW_R + dx + i < len(hs[0]))


def _cells(obs, chars, blocked=()):
    """(dx, dy) of the tiles in view showing one of `chars`, nearest first, less those a walk found no way to."""
    grid, me = obs.get("grid") or [], obs["self"]
    out = [(x - VIEW_R, y - VIEW_R) for y, row in enumerate(grid) for x, ch in enumerate(row) if ch in chars
           and (me["x"] + x - VIEW_R, me["y"] + y - VIEW_R) not in blocked]
    return sorted(out, key=lambda d: math.hypot(*d))


def _walk(obs, dx, dy, ground_ch=None, land=False):
    """move_to the thing: the server's path finding goes beside what nobody can stand on (sim/movement.py). With
    land, a walk over the land toward a tile (not to a thing) ends on the furthest open ground on its line - the
    house on seed 209: every way to its home ended in a river, no path, 2281 times), through water when swimming,
    never down more than a step (seeds 306, 307: down cliffs into a pit, no way back up, 1352 walks home)."""
    grid = obs.get("grid") or []
    if land and ground_ch and grid and (dx, dy) != (0, 0):
        from .actions import LEVEL
        hs, way = obs.get("heights"), ground_ch if obs["self"].get("swimming") else ground_ch - {WATER}
        low = lambda i, j: hs and LEVEL.get(hs[VIEW_R + j][VIEW_R + i], 0) < LEVEL.get(hs[VIEW_R][VIEW_R], 0) - 1  # noqa: E731
        on = lambda i, j: (0 <= VIEW_R + j < len(grid) and 0 <= VIEW_R + i < len(grid[0]) and grid[VIEW_R + j][VIEW_R + i] in way  # noqa: E731
                           and not low(i, j))     # (nor down a drop it cannot climb back: seeds 306, 307 - a pit)
        dx, dy = next(((round(dx * k / 8), round(dy * k / 8)) for k in range(8, 0, -1)
                       if on(round(dx * k / 8), round(dy * k / 8))), (dx, dy))
    return "move_to", {"x": obs["self"]["x"] + dx, "y": obs["self"]["y"] + dy}


def toward(obs, dx, dy, ground_ch, blocked=()):
    """A land walk a view toward (dx, dy) (rl/pursue.py _walk); that way shut, the open way nearest it (seed 307: the
    way home shut from a pit, 839 walks); None when every way is shut."""
    me, d = obs["self"], math.hypot(dx, dy) or 1
    for wx, wy in sorted((*(((dx / d, dy / d),) if dx or dy else ()), *LOOK), key=lambda w: -(w[0] * dx + w[1] * dy) / math.hypot(*w)):
        step = _walk(obs, round(wx / math.hypot(wx, wy) * (VIEW_R - 1)), round(wy / math.hypot(wx, wy) * (VIEW_R - 1)), ground_ch, land=True)
        if (step[1]["x"], step[1]["y"]) not in blocked and (step[1]["x"], step[1]["y"]) != (me["x"], me["y"]):
            return step
    return None


def looked(obs, way, social):
    """The look action (rl/actions.py): a view's walk `way`, kept as the way its searches look from now on - the body's
    choice from what it sees, as a player picks a way to go looking (#362)."""
    if social is not None:               # (for what its search asked a way for: another search keeps its own)
        headings(social)[social.__dict__.get("seek") or social.__dict__.get("project_seek")] = way
    return _walk(obs, way[0] * (VIEW_R - 1), way[1] * (VIEW_R - 1))


def headings(social) -> dict:
    """The ways chosen to look, item: (dx, dy), one per item searched: an axe's stone and the stone block its stone is
    made of kept apart (#362: one way kept for both, each search found the other's and asked again, every decision)."""
    if "headings" not in social.__dict__:
        social.headings = {}
    return social.headings


def asks_way(social) -> bool:
    """Is a search, the goal's or the build's (Project.gather), asking the body which way to look - none chosen yet,
    or the one chosen shut? The look actions are its answers (rl/project.py played)."""
    return social is not None and bool(social.__dict__.get("seek") or social.__dict__.get("project_seek"))


def gather(obs, item, ground_ch, tool_for, dirs, blocked=(), keep=(), look=False, social=None, by_home=False):
    """The next step to get `item`: a pile picked up, else a block that gives it dug (none of `keep`: the home's)."""
    me = obs["self"]
    pile = next(((dx, dy) for dx, dy, items in _piles(obs) if items.get(item) and (me["x"] + dx, me["y"] + dy) not in blocked), None)
    if pile is not None:
        return ("pick_up", {}) if pile == (0, 0) else ("move_to", {"x": obs["self"]["x"] + pile[0], "y": obs["self"]["y"] + pile[1]})
    inv = me.get("inventory", {})
    cell = next(iter(_cells(obs, {c for c in DROPS.get(item, ()) if c not in NEEDS or inv.get(NEEDS[c])}, set(blocked) | set(keep))), None)
    from .mine import LAND_CH, dig_land, mine, out, pick_for
    if cell is None and item in LAND_CH and (step := dig_land(obs, item, dirs, blocked, keep)) is not None:
        return step                      # (earth, stone: the land itself dug - #398)
    if item not in ORE_OF and DROPS.get(item) and (up := out(obs, social)) is not None:
        return up                        # (down its own mine, and after something else the land gives: up first; not
        #   for what none drops - the ingot asked of a gather before it is made: out, back down, 1600 times, copper)
    if cell is None and item in ORE_OF and social is not None:      # (ore: out of the stone - rl/mine.py, #131)
        tier = ORE_OF[item].tier
        pick = lambda: craft(obs, f"{TIERS[tier]}_pickaxe" if tier != 1 else "pickaxe", ground_ch, tool_for, dirs,  # noqa: E731
                             blocked=blocked, keep=keep, look=look, social=social, by_home=by_home)
        if pick_for(inv, item) is None:
            return pick()                # (the pickaxe first, where its stone is: walked home for the mine before it,
            #   then off for stone, then home again - copper, seed 1000, 1600 decisions)
        home = getattr(social, "home", None)
        if by_home and home and social.__dict__.get("mine_from") is None and abs(home[0] - me["x"]) + abs(home[1] - me["y"]) > NEAR_HOME:
            return toward(obs, home[0] - me["x"], home[1] - me["y"], ground_ch, blocked)   # (a mine by its home, not
            #   where a wood search ended: 130 tiles off, it mined there and could not find its way back - seed 21)
        return mine(obs, item, social, dirs, pick, keep, blocked)
    if cell is None:                     # (none in view: for a project, a view's walk to look further, the way
        if not look or not DROPS.get(item):          # the body chose; else finding one is the policy's, as it learned)
            return None
        ax, ay = (sum(x for x, _ in keep) / len(keep), sum(y for _, y in keep) / len(keep)) if keep else (None, None)
        seen = [(math.hypot(X - me["x"], Y - me["y"]), X, Y) for (X, Y), c in (getattr(social, "sources", None) or {}).items()
                if c in DROPS[item] and (c not in NEEDS or inv.get(NEEDS[c])) and (X, Y) not in {*blocked, *keep}
                and (ax is None or math.hypot(X - ax, Y - ay) <= LOOK_R)]      # (a home's search stays by it: LOOK_R)
        for d, X, Y in sorted(seen):     # (one it saw out of view: back to the nearest, as it remembers it - saw())
            go = toward(obs, X - me["x"], Y - me["y"], ground_ch, blocked)
            if go is not None and math.hypot(X - go[1]["x"], Y - go[1]["y"]) < d:
                return go
            social.sources.pop((X, Y), None)     # (no way nearer from here - a lake or a cliff between: forgotten, left
            #                                      for the search, learned again when seen; kept, the search walked off
            #                                      and the next look walked back to the shore, for ever)
        way = headings(social).get(item) if social is not None else None   # (the way the body chose: its
        go = _walk(obs, way[0] * (VIEW_R - 1), way[1] * (VIEW_R - 1)) if way else None   # look, from what it
        shut = go is not None and go[1] in ({"x": x, "y": y} for x, y in {*blocked, (me["x"], me["y"])})   # sees - #362;
        if shut or go is None:           # never the world's tick: qa2's home hung on the tick its run began at. That
            go = None                    # way shut, or none chosen yet: the body is asked for one, its own pick standing
            if social is not None:
                headings(social).pop(item, None)
                social.seek = item
        if keep:                         # (a home: no further than LOOK_R from it - seed 102: 230 tiles off for stone,
            far = math.hypot(ax - me["x"], ay - me["y"])                 # the home given up; its way shut, back
            #                                                              toward it - the house
            if far > LOOK_R or (shut and far > VIEW_R):                  # on seed 209: 165 tiles off, all shut)
                return toward(obs, ax - me["x"], ay - me["y"], ground_ch, blocked)
        return go
    if social is not None:
        headings(social).pop(item, None)     # (found in view: its next search's way is the body's to choose again)
    d = next((k for k, v in dirs.items() if v == cell), None)
    if d is None:
        return _walk(obs, *cell, ground_ch)
    return "dig", {"dir": d, **({"with": w} if (w := tool_for(obs, d)) else {})}


def _piles(obs):
    return [(p["dx"], p["dy"], dict(p["items"])) for p in obs.get("items") or [] if p.get("items")]


def _step_off(obs, ground_ch, blocked, skip, key=None):
    """A cell of the view (dx, dy) to walk to, not the one it stands on and none `skip` says no to (given its map x, y):
    the nearest by `key`, else the first."""
    me = obs["self"]
    cells = [(dx, dy) for dx, dy in _cells(obs, ground_ch - {WATER}, blocked) if (dx, dy) != (0, 0) and not skip(me["x"] + dx, me["y"] + dy)]
    return min(cells, key=key, default=None) if key else next(iter(cells), None)


def craft(obs, item, ground_ch, tool_for, dirs, depth=0, blocked=(), keep=(), look=False, social=None, by_home=False):
    r = MAKES.get(item)
    if r is None or depth > DEPTH:
        return None
    inv = obs["self"].get("inventory", {})
    worked = item in WORKED                  # (smelted or cooked over time: its worker in reach, what it holds - works.py)
    from .site import give_up, given_up, let_go, no_way, refused_stands
    gone = given_up(social) if worked and social is not None else set()   # (workers given up: looked past, #255)
    blocked = set(blocked) | gone if gone else blocked
    at, me = works.near(obs, r.station, gone) if worked else None, obs["self"]
    while at is not None and social is not None and at in let_go(social, me):           # (the game said it is out of reach from here
        shut = refused_stands(social, at)                                              # - a furnace behind the land: from another
        reach = lambda x, y, at=at, shut=shut: (x, y) in shut or max(abs(x - at[0]), abs(y - at[1])) > works.REACH["use"]   # noqa: E731
        far = lambda x, y, reach=reach: reach(x, y) or (x, y) in keep    # (nor one of the home's tiles, as the station path, #301)  # noqa: E731
        near_at = lambda c, at=at: abs(me["x"] + c[0] - at[0]) + abs(me["y"] + c[1] - at[1])                              # noqa: E731
        off = _step_off(obs, ground_ch, blocked, far, key=near_at)     # stand in the worker's reach (works.near's square), never one refused TRIES times
        if off:
            return _walk(obs, *off, ground_ch)
        give_up(social, at, "the walk to every other stand in its reach found no way"     # (none left: given up, and why,
                if _step_off(obs, ground_ch, set(blocked) - no_way(social), far)              # told - reach_told; then
                else "the stands left in its reach are ones you set aside" if _step_off(obs, ground_ch, (), far)
                else "the stands left in its reach are its home's own tiles" if keep and _step_off(obs, ground_ch, (), reach)
                else "no stand left in its reach that the game did not refuse")
        gone, blocked = gone | {at}, set(blocked) | {at}                # another worker in view, or one made and put down)
        at = works.near(obs, r.station, gone)
    state = works.held(social, at)
    lacks = works.lacks(r, inv, state) if worked else [k for k, n in r.inputs.items() if inv.get(k, 0) < n]
    from .mine import out
    up, later = out(obs, social) if social is not None else None, None    # (down its mine: what it can do there first -
    for lack in lacks:                                                    # the ingot smelted -, the climb out for wood after)        # (what it can get at now - the stone in view while no tree is -: made from the pack,
        made = craft(obs, lack, ground_ch, tool_for, dirs, depth + 1, blocked, keep, look, social, by_home)   # else dug or picked
        if made == ("craft", {"recipe": lack}) and not set(MAKES[lack].inputs) & {item, *r.inputs}:   # up where
            return made           # something here gives it, else made; the stone of its mine's blocks, not a climb out
            #                       for a rock - copper; never back from what it is made for: stone, stone_block, stone)
        step = gather(obs, lack, ground_ch, tool_for, dirs, blocked, keep, look, social, by_home) or made   # (an
        #   input of a thing made: its ore mined by its home, as told (mine.told) - mined where its search ended, the
        #   iron sword took 1240 decisions, not 695, #172; its own gather of an ore digs where it stands)
        if step is not None and up is not None and step == up:
            later = later or step
        elif step is not None:
            return step
    if lacks:
        return later
    if worked and not works.fuelled(r, inv, state):
        return None                          # (the ore got, nothing to burn: the planner is told so - facts.needs; what to
        #                                       burn is its call. Checked before the ore, it stopped the mining too, #194)
    if r.station and (at is None if worked else r.station not in (obs["self"].get("stations") or ())):  # (the game
        at = next(iter(_cells(obs, works.WORKER_CH[r.station] if worked else {STATION_CH[r.station]}, blocked)), None)  # says
        #                                                                                which stations are in reach)
        if at is None:
            if inv.get(r.station):
                me = obs["self"]                     # (not on the home's own tiles: a bench put on a wall's tile
                hs = obs.get("heights")              # (and on its own level: a bench put on a slope is refused,
                from .social import refused
                free = [k for k, (dx, dy) in dirs.items() if obs["grid"][VIEW_R + dy][VIEW_R + dx] in ground_ch - {WATER}]
                level = lambda dx, dy: not hs or hs[VIEW_R + dy][VIEW_R + dx] == hs[VIEW_R][VIEW_R] and not _rim(hs, dx, dy)  # noqa: E731
                d = next((k for k in free if (me["x"] + dirs[k][0], me["y"] + dirs[k][1]) not in keep   # 580 times over,
                          and not refused(social, me["x"] + dirs[k][0], me["y"] + dirs[k][1], None, 0, items=(r.station,))   # (nor where the game refused: abyss, 2247 times)
                          and level(*dirs[k])), None) if len(free) > 1 else None       # scenario craft axe; never on its
                if d is None and up is not None and free and all(refused(social, me["x"] + dirs[k][0], me["y"] + dirs[k][1], None, 0, items=(r.station,)) for k in free):
                    return up                        # (the game refused it every side, down its own mine: the way up first, the
                    #                                  bench on the land; seed 2004)
                if d is None and (keep or free):     # last way out - house, seed 107: put down, dug back up, 611 times)
                    #                                  (every tile round it the home's or a slope: a step off the
                    off = _step_off(obs, ground_ch, blocked, lambda x, y: (x, y) in keep)    # site first - the round
                    if off:                                                                 # home, 80 walls left)
                        return _walk(obs, *off, ground_ch)
                    from .build import CLEARABLE                                            # (shut in, every way
                    d = next((k for k, (dx, dy) in dirs.items() if obs["grid"][VIEW_R + dy][VIEW_R + dx] in CLEARABLE  # off
                              or (me["x"] + dx, me["y"] + dy) not in keep and obs["grid"][VIEW_R + dy][VIEW_R + dx]
                              not in ground_ch | {WATER}), None)    # shut: a tree, even under its own eaves, or what is
                    #                                                 not its own, dug through
                    return ("dig", {"dir": d, **({"with": w} if (w := tool_for(obs, d)) else {})}) if d else None
                    #  (the T on seed 504: in a notch of its walls by two trees under its roof's overhang)
                return ("place", {"dir": d, "item": r.station}) if d else None
            return craft(obs, r.station, ground_ch, tool_for, dirs, depth + 1, blocked, keep, look, social, by_home)
        return _walk(obs, *at, ground_ch)                   # (in view, not in reach: walk to it)
    return works.step(r, inv, state, at, works.mine(social, at)) if worked else ("craft", {"recipe": item})


def with_person(obs, goal, social, p, wanted, handed, ground_ch):
    if p is None:
        return None
    d = math.hypot(p["dx"], p["dy"])
    if goal.kind == "ask" and p.get("seen") and d <= ASK_R:
        it = wanted(obs, goal)
        return ("say", {"text": f"could you spare some {it}?", "ask": it}) if it and (social is None or social.can_talk(obs["tick"])) else None
    from .actions import to_person, within                # (the one reach reading, height counted: #205)
    if goal.kind == "give" and p.get("seen") and within(obs, p, "give"):      # (height counted, as the game: #205)
        it = handed(obs, goal, social, goal.person)
        return ("give", {"target": p["id"], "item": it, "n": 1}) if it and p.get("id") is not None else None
    if goal.kind == "stay" and d <= 2 and within(obs, p, "use"):
        return None                                       # (beside them already: staying is the policy's)
    if p.get("seen") and p.get("dz") and not within(obs, p, "use"):
        return ("move_to", to_person(obs, p))             # (a level apart: to where they stand, their height too)
    return _walk(obs, round(p["dx"]), round(p["dy"]), ground_ch) if d > 1.5 else None


def next_step(obs, goal, social, *, person, wanted, handed, tool_for, ground_ch, dirs):
    """The goal's next tool call (tool, args), or None. The helpers are rl/actions.py's own (one reading of a goal)."""
    if goal is None or goal.kind == "free":
        return None
    from .build import own
    from .site import let_go, no_way
    blocked = set(goal.blocked) | no_way(social) | let_go(social, obs["self"])
    if goal.kind == "gather" and goal.item:
        return gather(obs, goal.item, ground_ch, tool_for, dirs, blocked, own(social), getattr(goal, "look", False), social, getattr(goal, "by_home", False))
    if goal.kind == "craft" and goal.item:
        return craft(obs, goal.item, ground_ch, tool_for, dirs, blocked=blocked, keep=own(social), look=getattr(goal, "look", False), social=social, by_home=getattr(goal, "by_home", False))
    if goal.kind in ("ask", "give", "stay"):
        return with_person(obs, goal, social, person(obs, goal), wanted, handed, ground_ch)
    return None
