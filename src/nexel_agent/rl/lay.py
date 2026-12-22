"""What one pick of the build verb lays from where it stands (rl/build.py's next piece): the pieces in reach, in
the plan's order, as far as the pack goes, and what the pack lays each with."""

from nexel_worlds.tiles import TILL_TOOL

from .floor import FLOORS
from .hearth import placed
from .plan import BLOCKS as CELL_BLOCKS
from .site import _at
from .walls import WALL_BLOCKS

DIRS4 = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
TIER = {"wood_pickaxe": 1, "pickaxe": 2, "iron_pickaxe": 3, "titanium_pickaxe": 4}      # (the best digs fastest)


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
