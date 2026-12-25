"""A build is a project the body works at to its end (#87). The model plans, code executes it (Voyager, Mindcraft,
CraftUtopia: the model names what, skills run to the end): each decision, what the pack allows is laid (the build
verb, rl/build.py), else the raw material the unlaid pieces lack most is gathered (the gather verb, rl/pursue.py),
read from the game's own recipes down to what the land gives. Live trials 4 to 6 built nothing drawn: the builder
stopped when the pack was short, and gathering the hundreds of pieces a house takes was left to the mind's goals,
set every 20 s, with the learned body (paid for crafting every thing once) acting between them."""

from collections import Counter

import numpy as np
from nexel_worlds.ores import ORE_OF

from nexel_worlds.tiles import BED_BLOCKS, BLOCKS, PLACEABLE, TORCHES

from .actions import ACTIONS
from .goals import Goal
from .walls import WALL_OF
from .works import MAKES
from .mine import LAND_CH
from .pursue import DROPS
from . import chars

BUILD = next(k for k, a in enumerate(ACTIONS) if a[0] == "build")
UNASKED = ("craft", "place", "dig", "dig_at", "dig_down", "water", "ring")
CALM = np.array([a[0] not in UNASKED for a in ACTIONS])   # (a guard on the pack and the land, not a layer: unless struck,
                                                          # the body crafts, places and digs only for the planner's
                                                          # goal - trial 7: 22 workbenches placed while the build
                                                          # waited; trial 5: its site dug)


def shut_in(obs, social):
    """The way out of a pocket of open ground it is shut in (rl/site.py way_out), the home's own pieces kept; None
    when the ground goes on (live trial 12: walks to trees outside a pen of its own fence and an old hut's walls)."""
    from .actions import GROUND_CH, ITEMS, STEP, WATER, tool_for
    from .build import CLEARABLE, DOOR_CH, own
    from .site import noted, way_out
    keep = own(social) if getattr(social, "home", None) else set()
    return noted(social, way_out(obs, GROUND_CH - {WATER, ITEMS}, keep, STEP, tool_for, CLEARABLE, DOOR_CH, social))


def shut_ways(obs, social, goal=None) -> tuple:
    """The looks' four ways (N, E, S, W), 1 each where its view's walk goes nowhere for the search asking one: the
    tile it walks to one this search found no way to (site.py no_way), refused from here (let_go), the goal's blocked,
    or no walk at all; all 0 when no search asks. Facts for the body's pick, not a pick (#150, #399 C)."""
    from .actions import DIRS, STEP
    from .pursue import _walk, asks_way
    from .site import let_go, no_way
    if not asks_way(social):
        return (0.0,) * 4
    me, r = obs["self"], len(obs["grid"]) // 2 - 1
    blocked = no_way(social) | let_go(social, me) | set(getattr(goal, "blocked", None) or ()) | {(me["x"], me["y"])}
    walks = [_walk(obs, STEP[d][0] * r, STEP[d][1] * r) for d in DIRS]
    return tuple(float(w is None or (w[1]["x"], w[1]["y"]) in blocked) for w in walks)


def unless_nowhere(step, obs, social, then):
    """`step`, or `then()` when its walk (a move_to, a ring's walk to its stand) is one ordered again and again from
    this tile that goes nowhere (rl/site.py walked_nowhere: kept shut in no_way). The one guard of pursue's, a
    look's and build's walks (rl/actions.py to_command): a look's had none - #362, seed 1005002."""
    from .site import walked_nowhere
    walk = step and (step[1] if step[0] == "move_to" else step[1].get("go") if step[0] == "ring" else None)
    if walk and social is not None and walked_nowhere(social, walk, obs["self"]):
        return then()
    return step


def body_mask(mask, struck: bool):
    """The policy's own choices live: CALM, unless a being struck it just now (hp lost to hunger, fire or a fall lifts
    nothing - a starving body turned the planner's wood into campfires). None: no mask."""
    return mask if mask is None or struck else mask & CALM


def played(mask, goal, struck: bool, under: bool, drawing: bool = False):
    """What the body chooses among as it plays: body_mask, and while a gather or craft goal's skill has a step and
    nothing hits it, its own acts or that skill (live.py replaces any other choice by the skill; a drawn build on hold
    passes goal None). The sim trains on the same (SimEnv played, its goals looking further as the planner's do), so
    the policy PPO improves is the one that plays. It restates live's CALM and forced skill: no rule of its own."""
    m = body_mask(mask, struck)
    if drawing and m is not None:                            # (a drawing out: no hut of its own, architect.py drawing)
        m = m & ~BUILDS
    if m is not None and not under and m[LOOKS].any():       # (a search with no way to look: its own acts or a look -
        return m & (OWN | LOOKS)                             # the way is the body's, from what it sees, #362)
    if m is None or under or goal is None or goal.kind not in ("gather", "craft") or not m[PURSUE]:
        return m
    return m & PLAYED


BUILDS = np.array([a[0] == "build" for a in ACTIONS])
OWN_KINDS = ("eat", "sleep", "wear", "pick_up")          # the body's own acts: its choice stands over a goal's skill (a
OWN = np.array([a[0] in OWN_KINDS or a[:3:2] == ("attack", "back") for a in ACTIONS])   # meal, sleep, armour, a pile
#                                                          at its feet, a blow back; never a plain attack, a step, or a
#                                                          gift - who gets what is the planner's call)
PURSUE = next(k for k, a in enumerate(ACTIONS) if a[0] == "pursue")
LOOKS = np.array([a[0] == "look" for a in ACTIONS])     # (a view's walk a way: the search's way, rl/actions.py)
PLAYED = OWN | (np.arange(len(ACTIONS)) == PURSUE)   # (a gather or craft goal's moment: its own acts, or the skill)
NOT_MADE = ("dig", "till")                   # (the land dug, soil tilled: a tool's work, no material)
AS_ITEM = {"wall": "plank", "floor": "plank", "stone_floor": "path"}              # (a wall of the pack's choosing: wood, the cheaper, counted)
_BUILT = {chars.ch(b.name) for b in BLOCKS if b.name in {*PLACEABLE.values(), *TORCHES.values(), *BED_BLOCKS, *WALL_OF.values()}}
#   (a torch hung on a wall, a bed laid any of its four ways, a wall from an old save: not the land's - a house went
#   looking for torches, planks growing; a bed read as the land's, the build waits on one no land gives: #193)
LAND = {k for k, chars in DROPS.items() if chars - _BUILT}      # (what the land gives: a tree wood, a rock stone - not
                                                                # a wall dug back up)


def bill(demand: Counter, inv: dict) -> Counter:
    """The least raw material that makes `demand` from the pack `inv`. Demand is summed per item and expanded top
    down, an item only after every item that consumes it, so a recipe yielding several (a wood: 2 shingles) is
    crafted ceil(demand / yield) times, not once a cell; a station is made once (research notes, Theorem 1:
    exact for an acyclic recipe table with one recipe an item; expanded a cell at a time it counted 107 wood for
    107 shingles, 54 do)."""
    order, seen = [], set()

    def visit(k):                                     # (post-order: what an item is made of comes before it)
        if k in seen:
            return
        seen.add(k)
        r = MAKES.get(k)
        if r is not None and k not in LAND:
            for c in [*r.inputs, *([r.station] if r.station else [])]:
                visit(c)
        order.append(k)
    for k in list(demand):
        visit(k)
    need, have, out, stations = Counter(demand), Counter(inv), Counter(), set()
    for k in reversed(order):                         # (consumers first: an item's whole demand is known)
        n = need[k] - have[k]
        r = MAKES.get(k)
        if n <= 0:
            continue
        if k in LAND or r is None:
            out[k] += n
            continue
        times = -(-n // r.output.get(k, 1))
        for c, m in r.inputs.items():
            need[c] += m * times
        if r.station and r.station not in stations:
            stations.add(r.station)
            need[r.station] += 1
    return out


def lacking(plan, is_laid, inv: dict) -> Counter:
    """The raw material the plan's pieces not laid yet still take, beyond what the pack holds."""
    flights, demand = getattr(plan, "flights", {}), Counter()
    for cell in plan.cells:                  # (a flight of stairs is one piece of a stairs item a step)
        if cell[3] not in NOT_MADE and not is_laid(cell):
            demand[AS_ITEM.get(cell[3], cell[3])] += flights.get(cell[:2], 1) if cell[3] == "stairs" else 1
    return bill(demand, inv)


SEEK = ("seek", None)                        # (Project.act: its search waits on the body's look - rl/building.py drive)


class Project:
    """The build under way: (action, goal) each decision while the plan stands unfinished, else None. Everything
    the unlaid pieces take is gathered first, in trips (the builder fetching a craft's worth at a time walked from
    the trees home and back for 1500 steps, the site out of view from one, the trees from the other), then laid."""

    BATCH = 24                               # (gathered in one go before going back to lay: a trip, not a walk a piece)

    def __init__(self):
        self.item, self.until, self.stuck = None, 0, None    # (the material gathered, how many to hold; what it lacks out of reach)

    def act(self, obs: dict, social, build_ok: bool):
        from .build import laid_by, plan_of
        self.stuck = None                       # (what it lacks out of reach: this decision's, never an old one)
        social.project_seek = None              # (what its search asks the body a way for: this decision's, rl/pursue.py)
        inv = obs["self"].get("inventory", {})
        if self.item and inv.get(self.item, 0) < self.until and (step := self.gather(obs, social, build_ok)) is not None:
            return step                         # (on its trip; that item out of reach now: what it lacks, chosen again)
        self.item = None
        plan = plan_of(social)
        need = lacking(plan, laid_by(obs, social, plan), inv) if getattr(social, "home", None) else Counter()
        need = Counter({k: n for k, n in need.items() if DROPS.get(k) or k in ORE_OF or k in LAND_CH})    # (ore: mined; earth, stone blocks: dug from the land,
        if need and getattr(social, "stored", False) and build_ok:
            return BUILD, None                  # (what it stored in its chest: taken back by the build verb first)
        if not need or social.home is None:     # not gathered yet - #89; all in the pack: the builder lays it, as
            return (BUILD, None) if build_ok else None              # built() proves; no spot yet: it chooses one)
        for item in sorted(need, key=lambda k: (need[k], k), reverse=True):   # (the most lacked first; out of its reach,
            #   the next. Among equal lacks, as before #156: the name last - stone before fiber; the other way, lit house
            #   from nothing fell from 18 to 11 of 20, its cause not yet known: #182)
            self.item, self.until = item, inv.get(item, 0) + min(need[item], self.BATCH)
            if (step := self.gather(obs, social, build_ok)) is not None:
                self.stuck = None
                return step
        self.stuck = dict(need)                 # (none of what it lacks within its reach: told to the planner, Building.drive)
        return None

    def gather(self, obs, social, build_ok=False):
        """The gather verb after the item, or None when it has no way to it here (Project.act tries the next one);
        shut in a pocket, the build verb, which digs its way out first (rl/site.py way_out - live trial 12)."""
        from .actions import pursued
        g = Goal("gather", self.item, None, obs.get("tick", 0), obs["self"].get("inventory", {}).get(self.item, 0))
        g.look, g.by_home = True, True        # (none in view: it walks further; ore for the build: mined by its home)
        social.seek = None
        if pursued(obs, g, social) is None:
            if build_ok and shut_in(obs, social):
                self.item = None
                return BUILD, None
            if social.seek is not None:         # (no way chosen to look for it: the body's look is asked, Building.drive)
                social.project_seek = social.seek
                return SEEK
            if not social.__dict__.pop("freed", False) or pursued(obs, g, social) is None:   # (just out of a pocket: its
                self.item = None                                                            # walks shut in it, again)
                return None
        return PURSUE, g
