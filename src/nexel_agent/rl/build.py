"""The `build` verb (#28): a blueprint's next step, as one game tool call - the "how" of a home, never the "when" (the
policy chooses build or anything else, and when to come back to it). A hut: a 3 x 3 inside, walled all round, a door
south, a fire and a bed in two corners, a roof over it, laid from where every piece is in reach (tiles.REACH "use").

Read from the game: what closes a room, what each piece is made of (tiles.RECIPES, through pursue: a piece the pack
lacks is made, or what it takes is gathered), what is laid already (the observation's grid, and its roofs). Its one memory is where the home is: social.home, chosen once,
on flat open ground near where it stands. None: no step to take now (nowhere flat in view, nothing it can lay or make).

The hut is the default plan; a home the architect drew (rl/blueprint.py, #66) is another, kept in social.plan."""


from .chars import ITEMS, WATER, YOU
from nexel_worlds.sim.storeys import EARTH, STOREY
from nexel_worlds.tiles import BLOCKS, GROUNDS, TILL_TOOL

from .bed import BED_CH, to_bed
from .chest import from_chest, to_chest
from .mine import out as mine_out
from .pile import to_pile
from .floor import FLOORS
from .hearth import TORCH_CH, placed
from .walls import WALL_BLOCKS
from .judge import ENCLOSE
from .social import laid_as, refused
from .siting import choose, left
from .site import REACH, _at, _bump, _land, _look_further, _pit, climb_out, flat, fresh, level_at, no_way, stand_rise, cell_inside, site, tried, way_out
from .plan import BLOCKS as CELL_BLOCKS, Plan, drawn, of_pieces  # noqa: F401  (drawn: the grid's plan, for its callers)
from .pursue import craft, toward
from . import chars

W, H, DOOR = 3, 3, (1, 3)                                   # the inside; the door in the south wall's middle
FURNITURE = ((0, 0, "campfire"), (W - 1, 0, "bed"))         # a corner each
FAR = 240                   # a home further off is given up (fallen, back at spawn); a trip for wood or stone goes 100+
_SOLID, CH = {b.name: b.solid for b in BLOCKS}, {b.name: chars.ch(b.name) for b in BLOCKS}
WALLS, DOORS = tuple(k for k in ENCLOSE if _SOLID[k]), tuple(k for k in ENCLOSE if not _SOLID[k])
WALL_CH, DOOR_CH = {CH[k] for k in WALLS if k in CH}, {CH[k] for k in DOORS if k in CH}   # (the game's old walls: gone, #457)
DIRS4 = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
TIER = {"wood_pickaxe": 1, "pickaxe": 2, "iron_pickaxe": 3, "titanium_pickaxe": 4}      # (the best digs fastest)
TILLED_CH = {chars.ch(g.name) for g in GROUNDS if g.name in ("tilled", "wet_tilled")}
SOWN_CH = {CH[k] for k in ("sprout", "crop", "ripe_crop")}
PATH_CH = next(chars.ch(g.name) for g in GROUNDS if g.name == "cobble")                           # (what the path item lays)
NATURAL = ("tree", "fruit_tree", "bare_fruit_tree", "stump", "bush", "berry_bush", "bare_bush", "thicket", "rock",
           "mushroom", "flower")                     # (what grows or lies on the land: cleared off a site, as a player
CLEARABLE = frozenset(CH[k] for k in NATURAL if k in CH)    # clears it; never what someone made - a chest, a bed, crops)


def blueprint() -> list:
    """(dx, dy, piece) from the inside's top-left, in the order it is laid: walls, door, furniture, then the roof."""
    ring = [(dx, dy) for dy in range(-1, H + 1) for dx in range(-1, W + 1) if dx in (-1, W) or dy in (-1, H)]
    return ([(dx, dy, "wall") for dx, dy in ring if (dx, dy) != DOOR] + [(*DOOR, "door")]
            + [(dx, dy, p) for dx, dy, p in FURNITURE]
            + [(dx, dy, "roof") for dy in range(-1, H + 1) for dx in range(-1, W + 1)])


PLAN = blueprint()


HUT = of_pieces(PLAN, ((W // 2, H // 2),))


def plan_of(social) -> Plan:
    return getattr(social, "plan", None) or HUT


GROUND_OF = {g.name: chars.ch(g.name) for g in GROUNDS}


def _ch(obs, X, Y):
    """The tile's char as the grid draws it; under its own feet (the grid shows "@"), what it stands on, as the game
    says it ("grass+door": live trial 13, a door laid and stood on read as not laid, a step off asked 1907 times)."""
    me = obs["self"]
    if (me["x"], me["y"]) != (X, Y) or not me.get("standing_on"):
        return _at(obs, "grid", X, Y)
    ground, _, block = me["standing_on"].partition("+")
    return CH.get(block) if block else GROUND_OF.get(ground)


def laid(obs, X, Y, piece) -> bool:
    if piece == "roof":
        return _at(obs, "roofs", X, Y) == "1"
    ch = _ch(obs, X, Y)
    if piece in ("path", "stone_floor"):
        return ch == PATH_CH
    if piece == "floor":
        return ch == GROUND_OF["floor"]
    if piece in ("till", "seed"):                           # (sown; tilled, or sown already)
        return ch in SOWN_CH or piece == "till" and ch in TILLED_CH
    if piece == "bed":                                      # (whichever way its head points: tiles.BEDS)
        return ch in BED_CH
    return ch in WALL_CH if piece == "wall" else ch in DOOR_CH if piece == "door" else ch in TORCH_CH if piece == "torch" else ch == CH.get(piece)


def next_step(obs, social, *, ground_ch, tool_for, dirs):
    """The home's next tool call (tool, args), or None."""
    if social is None:
        return None
    if getattr(social, "fetch", False):                      # (the planner's fetch: back for its things, nothing else)
        return to_pile(obs, social, toward, ground_ch, no_way(social)) or mine_out(obs, social)
    if (step := mine_out(obs, social)) is not None:
        return step                                          # (down its mine: up first)
    plan = plan_of(social)
    social.site_wait = None if getattr(social, "site_wait", None) in ("far", "dug") else getattr(social, "site_wait", None)
    if getattr(social, "home", None) is None:
        social.home = choose(obs, social, ground_ch, plan, frozenset() if plan is HUT else CLEARABLE)   # (siting.py)
        if social.home is None:                              # (the planner to choose: told; none here: further on)
            return None if getattr(social, "site_wait", None) else _look_further(obs, social, plan)
        social.search = None
    again = lambda: next_step(obs, social, ground_ch=ground_ch, tool_for=tool_for, dirs=dirs)    # noqa: E731
    hx, hy = social.home
    me, inv = obs["self"], obs["self"].get("inventory", {})
    if (out := way_out(obs, ground_ch, own(social), dirs, tool_for, CLEARABLE, DOOR_CH, social)) is not None:
        return out
    cx, cy, d = plan.away(me, hx, hy, lambda X, Y: _at(obs, "grid", X, Y))
    if d is not None:                                        # (none of it in view: walk home, a view at a time, to its
        dx, dy = cx - me["x"], cy - me["y"]                  # nearest tile - a compound is longer than a view)
        if d > FAR and not getattr(social, "rest", False):   # (far off - fallen, back at spawn: the planner's call; home walks)
            return left(social, "far", again)
        return toward(obs, dx, dy, ground_ch, no_way(social)) or climb_out(obs, social, dx, dy, dirs, tool_for, ground_ch)
    is_laid = laid_by(obs, social, plan)
    lv = home_level(obs, social, plan)
    fresh(social, {(hx + dx, hy + dy, lv + dz) for dx, dy, dz, p in plan.cells if is_laid((dx, dy, dz, p))})
    if not flat(obs, hx, hy, plan, kept_level(social, plan)):                          # (dug into since: the game refuses a wall by a pit)
        pit = _pit(obs, hx, hy, plan, kept_level(social, plan), lambda t: refused(social, t[0], t[1], None, 0))   # (earth the game refused: social.refused)
        earth = next((k for k in EARTH if inv.get(k)), None)
        if not any(is_laid(c) for c in plan.cells):          # (nothing laid on it yet: another spot - the planner's call;
            return left(social, "dug", lambda: again() if site(obs, ground_ch, plan) else _look_further(obs, social, plan))
        if pit is not None and earth and (hx + pit[1][0], hy + pit[1][1]) not in no_way(social):   # (a stand with no way
            #   to it looked past, as every walk of the build: 599 walks to the hut's stand from a ledge, live - #327)
            #                                                  (a home begun is kept and mended: the pit filled, as a
            (px, py), (sx, sy) = pit                         # player fills one, from where it stands, with earth from
            if (me["x"], me["y"]) != (hx + sx, hy + sy):     # the pack; without earth it goes on with what still goes
                return "move_to", {"x": hx + sx, "y": hy + sy}       # down - r63 left a closed room for a pit 4 tiles off)
            return "place", {"item": earth, "x": px, "y": py}
        if (bump := _bump(obs, hx, hy, plan, ground_ch, getattr(social, "up_laid", ()), kept_level(social, plan))) is not None and not tried(
                social, *bump[0][:2], bump[1], count=(me["x"], me["y"]) == bump[1] and not me.get("action"), at=obs.get("tick")):
            (bx, by, h), (sx, sy), d = bump                  # (a bump on it, met once begun - seed 708, a hill under
            pick = max((k for k in inv if "pickaxe" in k and inv[k]), key=lambda k: TIER.get(k, 0), default=None)
            go = {} if (me["x"], me["y"]) == (sx, sy) else {"go": {"x": sx, "y": sy}}   # its annex: dug down from the
            return "ring", {"pieces": [(bx, by, "dig", h, d, pick)], **go}            # tile beside, as a player levels it)
    on_land = {(x, y): p for x, y, z, p in plan.cells if z <= 0 and p not in (*CELL_BLOCKS, "dig")}   # (a dug floor's too)
    near_me = lambda q: (abs(hx + q[0] - me["x"]) + abs(hy + q[1] - me["y"]), q[1], q[0])    # noqa: E731
    for dx, dy in sorted(plan.clear, key=near_me):          # (the ground cleared first, the nearest first, as a player clears
        X, Y = hx + dx, hy + dy                                           # it: a tree, a stump, a flower grown since)
        ch, piece = _at(obs, "grid", X, Y), on_land.get((dx, dy))
        if ch == ITEMS:    # (a pile on it, dropped: taken up)
            return "move_to", {"x": X, "y": Y}
        if ch == YOU and any(i.get("dx") == 0 and i.get("dy") == 0 for i in obs.get("items") or []):
            return "pick_up", {}
        wet = ch == WATER and (earth := next((k for k in EARTH if inv.get(k)), None))   # (water in it, met once the site
        if wet and max(abs(X - me["x"]), abs(Y - me["y"])) <= REACH and not tried(social, X, Y, (me["x"], me["y"])):
            return "place", {"item": earth, "x": X, "y": Y}  # was chosen out of view: filled with earth, as a pit - 21)
        if wet or ch in CLEARABLE and not (piece and laid(obs, X, Y, piece)) or ch in WALL_CH and piece != "wall":   # (a wall
            #  where its door or its floor goes - an old hut's, in the way since: dug, as a player knocks it out)
            d = None if wet else next((k for k, v in dirs.items() if v == (X - me["x"], Y - me["y"])), None)
            if d is not None and not tried(social, X, Y, (me["x"], me["y"]), count=not me.get("action"), at=obs.get("tick")):   # (a dig under way: no try)
                return "dig", {"dir": d, **({"with": w} if (w := tool_for(obs, d)) else {})}
            by = next(((X + i, Y + j) for i, j in dirs.values() if _at(obs, "grid", X + i, Y + j) in ground_ch | DOOR_CH
                       and (X + i, Y + j) not in no_way(social)      # (to a tile beside it, its doorway too - a tree
                       and not tried(social, X, Y, (X + i, Y + j), count=False)),   # grown back in a room by its door,
                      None if d or wet or (X, Y) in no_way(social) else (X, Y))   # trial 11; a way found shut: another;
            if by is None:                                   # a flower is walked onto; refused from every side: left)
                continue
            return "move_to", {"x": by[0], "y": by[1]}
    land = home_level(obs, social, plan)
    open_ = lambda s: _at(obs, "grid", hx + s[0], hy + s[1]) in ground_ch | {YOU}       # noqa: E731
    rise = stand_rise(obs, hx, hy, plan, land, kept_level(social, plan))          # (a stand on the slope: its own height)
    inside = cell_inside(obs, hx, hy, plan, land, kept_level(social, plan))
    if getattr(social, "store", None):                       # (the planner's store: that, and nothing else - rl/chest.py)
        return to_chest(obs, hx, hy, land, plan, is_laid, open_, social.store, rise)
    underfoot = None
    for cell in plan.cells:
        dx, dy, dz, piece = cell
        X, Y = hx + dx, hy + dy
        if is_laid(cell) or not plan.held(cell, is_laid) or refused(social, X, Y, land + dz, dz, items=laid_with(piece)):
            continue                                         # (refused there REFUSED times: the planner is told why)
        if dz <= 0 and (me["x"], me["y"]) == (X, Y) and piece not in CELL_BLOCKS:
            underfoot = underfoot or cell                    # (under its feet: the tile shows it, not what is laid)
            continue
        if dz <= 0 and piece not in (*CELL_BLOCKS, "dig") and _at(obs, "grid", X, Y) not in ground_ch:
            continue                                         # (someone or something on it: the next piece)
        if piece != "dig" and (_item(piece, inv) is None or inv.get(piece, 0) < getattr(plan, "flights", {}).get((dx, dy), 0)):
            if (step := from_chest(obs, social, hx, hy, land, plan, is_laid, open_, rise)) is not None:
                return step                                  # (what it stored at home: taken back first)
            if piece == "till" and (step := craft(obs, TILL_TOOL, ground_ch, tool_for, dirs, blocked=no_way(social), keep=own(social), social=social, by_home=True)):
                return step                                  # (no hoe: one made)
            step = next((s for w in laid_with(piece) if (s := craft(obs, w, ground_ch, tool_for, dirs, blocked=no_way(social), keep=own(social), social=social, by_home=True))), None)
            if step is not None:
                return step
            continue
        stand = plan.stand_for(cell, open_, is_laid, shut=lambda s: (hx + s[0], hy + s[1]) in no_way(social), rise=rise, inside=inside)
        if stand is None:
            continue
        at = (hx + stand[0], hy + stand[1])
        run = _run(obs, hx, hy, ground_ch, inv, plan, stand, is_laid, land, lambda c, at=at: refused(social, hx + c[0], hy + c[1], land + c[2], c[2], at, laid_with(c[3])), rise, inside)
        if not run:
            continue                                         # (a roof waiting on its ring: the next piece)
        sx, sy, sz = hx + stand[0], hy + stand[1], land + stand[2] + rise(stand)        # (walk to where it is laid from first: one
        here = (me["x"], me["y"]) == (sx, sy) and me.get("z", sz) == sz      # pick walks there and lays
        go = {} if here else {"go": {"x": sx, "y": sy, "z": sz}}   # all in reach; at its own height: the stand may be on a slope under the home's land, #297)
        return "ring", {"pieces": run, **go}
    if underfoot is not None and (st := plan.stand_for(underfoot, open_, is_laid, rise=rise, inside=inside)) is not None:
        return "move_to", {"x": hx + st[0], "y": hy + st[1], "z": land + st[2] + rise(st)}     # (all else done: a step off to see, and lay it)
    far = [(hx + c[0], hy + c[1]) for c in plan.cells if _at(obs, "grid", hx + c[0], hy + c[1]) is None and not is_laid(c)]
    if far:                                                  # (what is left is out of view - the other end of a
        fx, fy = min(far, key=lambda p: abs(p[0] - me["x"]) + abs(p[1] - me["y"]))     # compound: a view nearer it,
        return toward(obs, fx - me["x"], fy - me["y"], ground_ch, no_way(social)) or climb_out(   # on open ground, a way
            obs, social, fx - me["x"], fy - me["y"], dirs, tool_for, ground_ch)   # shut skipped - live trial 14: a walk
    return to_bed(obs, hx, hy, land, plan, is_laid, open_, rise) if getattr(social, "rest", False) else None   # onto a tree, "no
    #  path", 30 minutes; rl/pursue.py. All laid: its bed lain in when the planner sent it home - social.rest)


def kept_level(social, plan):
    """The home's land level last read off its own footprint, or None."""
    hx, hy = social.home
    kept = getattr(social, "home_at", None)
    return kept[1] if kept and kept[0] == (hx + plan.ground[0][0], hy + plan.ground[0][1]) else None


def home_level(obs, social, plan) -> int:
    """The land's level at the home: read off its own footprint where it is in view, and kept (out of view it is not
    0; what is laid up there is known by its height). Its path's tiles only when nothing else is read, never kept: a
    path up a slope is not the home's level (#213)."""
    hx, hy = social.home
    X, Y, base = hx + plan.ground[0][0], hy + plan.ground[0][1], kept_level(social, plan)
    if not obs.get("heights"):
        return 0
    from .site import footprint_first, inside_walls
    tiles, inside = footprint_first(plan), inside_walls(plan)
    from .site import _built_over
    over = _built_over(plan)
    if base is not None:
        return base                  # (kept: the level the site was flat at, read once as it was chosen; a pit dug on the
        #                              first stand since is not the home's land, #215)

    def covered(p):                                                                   # (no level kept: its own roof may be
        return p in over and _at(obs, "roofs", hx + p[0], hy + p[1]) == "1"
    lv = next((h for p in inside if not covered(p) and (h := _land(obs, hx, hy, plan, *p, base)) is not None), None)
    if lv is not None:                                                             # laid - a memory from before #213)
        social.home_at = ((X, Y), lv)
        return lv
    return next((h for p in sorted(tiles, key=covered) if (h := _land(obs, hx, hy, plan, *p, base)) is not None), 0)
    #   (not kept: what is uncovered first, its path; its own roof's top last)


def own(social) -> set:
    """The home's tiles in the world: dug by the builder only (live trial 5: 463 digs on the site between builds)."""
    if getattr(social, "home", None) is None:
        return set()
    return {(social.home[0] + x, social.home[1] + y) for x, y in plan_of(social).clear | {c[:2] for c in plan_of(social).cells}}


HIDDEN = {None, *chars.DRAWN_OVER}                           # (a tile drawn as who stands on it, or none)


def laid_by(obs, social, plan):
    """Is the cell laid: on the land as seen; a block a storey up as its roofs show; else as the game said (up_laid)."""
    hx, hy = social.home
    land = home_level(obs, social, plan)
    up = getattr(social, "up_laid", set())
    if getattr(social, "seen_laid", None) is None:
        social.seen_laid = set()                             # (laid on the land, as last seen)
    seen = social.seen_laid

    def is_laid(cell):
        dx, dy, dz, p = cell
        X, Y = hx + dx, hy + dy
        if p == "stairs":
            return (X, Y, "stairs") in up
        if p == "dig":                                       # (dug: as the game said, or the floor seen lower)
            return (X, Y, land + dz, "dug") in up or (obs.get("heights") is not None and level_at(obs, X, Y) < land + dz)
        if dz <= 0:                                          # (out of view now: as it was when last seen)
            if _ch(obs, X, Y) in HIDDEN:                     # (out of view, or someone on it - itself, a person, a
                #                                              creature: as last seen; a chicken on its floor read the
                #                                              floor unlaid, the build ended a cell short - #254)
                return (X, Y, dz, p) in seen
            if laid(obs, X, Y, p):
                seen.add((X, Y, dz, p))
                return True
            seen.discard((X, Y, dz, p))
            return False
        if p in CELL_BLOCKS and dz == STOREY and _at(obs, "roofs", X, Y) == "1":
            return True
        return (X, Y, land + dz, laid_as(p)) in up
    return is_laid


def laid_with(piece) -> tuple:
    """What the pack may lay the piece with (_item's choices): what a refusal of it was of. (A bench refused by a direction
    is kept as the floor's, height-less: no refusal of the home's floor on that tile, #268.)"""
    if piece == "till":
        return (TILL_TOOL,)
    return WALL_BLOCKS if piece == "wall" else (FLOORS.get(piece, piece),)


def _item(piece, inv):
    """What the pack lays the piece with: a wall its most plentiful wall, soil tilled with a hoe, else the piece itself;
    None when it lacks it."""
    if piece == "till":
        return TILL_TOOL if inv.get(TILL_TOOL) else None
    if piece == "wall":                                      # (planks first, then stone: rl/walls.py - the most of the
        return next((w for w in WALL_BLOCKS if inv.get(w)), None)   # pack's took the stone its roof's eaves were bought with)
    piece = FLOORS.get(piece, piece)                         # (a floor: planks or a path laid on the ground, rl/floor.py)
    return piece if inv.get(piece) else None


def _run(obs, hx, hy, ground_ch, inv, plan, stand, is_laid, land=0, skip=lambda c: False, rise=lambda s: 0, inside=lambda c: False) -> list:
    """The pieces it can lay now from `stand`, in the plan's order, as far as the pack goes: [(x, y, item[, z])]. One
    pick of build lays them all (rl/verbs.py split), so a pick pays for what it builds. A roof a storey over the land
    goes at its cell, its height named (hearth.placed); any other block, and a thing
    up a storey, at its height."""
    left, out, going = dict(inv), [], set()
    now = lambda c: is_laid(c) or c in going                                  # noqa: E731
    for cell in plan.cells:
        dx, dy, dz, piece = cell
        X, Y = hx + dx, hy + dy
        if now(cell) or skip(cell) or not plan.reaches(stand, cell, rise(stand), inside(cell)) or not plan.held(cell, now):   # (skip: refused)
            continue
        if piece == "dig":                                   # (a cell of the land, from the tile beside it)
            sx, sy = hx + stand[0], hy + stand[1]
            d = next((k for k, v in DIRS4.items() if v == (X - sx, Y - sy)), None)
            pick = max((k for k in left if "pickaxe" in k and left[k]), key=lambda k: TIER.get(k, 0), default=None)
            going.add(cell)
            out.append((X, Y, "dig", land + dz, d, pick))
            continue
        if dz <= 0 and piece not in CELL_BLOCKS and _at(obs, "grid", X, Y) not in ground_ch:
            continue
        if piece == "till":                                  # (the hoe stays in the pack: soil after soil)
            if left.get(TILL_TOOL):
                going.add(cell)
                out.append((X, Y, "till", TILL_TOOL))
            continue
        item = _item(piece, left)
        if item is None or left.get(item, 0) < getattr(plan, "flights", {}).get((dx, dy), 0):   # (a flight: a step each)
            continue
        left[item] -= 1
        on = [] if plan.held(cell, is_laid) else [       # (held only by pieces of this pick: named, so a piece whose
            (hx + c[0], hy + c[1], land + c[2] if c[2] > 0 else None)   # support the game refused is not sent - #197)
            for c in going if not plan.held(cell, lambda d, c=c: now(d) and d != c)]
        going.add(cell)
        p = placed(plan, cell, X, Y, item, land)          # (a torch hung on the wall beside it: rl/hearth.py)
        out.append((*p[:3], p[3] if len(p) > 3 else None, {**(p[4] if len(p) > 4 else {}), "_on": on}) if on else p)
    return out
