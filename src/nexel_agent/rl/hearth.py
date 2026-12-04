"""Light and fire in a home (#135, nexel-worlds#431): a roofed home is lit by torches inside, hung on its walls, and
its campfire - a station to cook and smelt at, smoke and sparks - stands outside, by the door (the owner: "campfire
INSIDE the house? wtf"). Torches are furniture as the architect draws them (rl/blueprint.py "i"); the builder hangs
each on the wall beside its tile, the game's place with the side of that wall, or sets it on the floor with no wall
there. A home with no roof (a base, a yard) keeps its campfire in it."""

from nexel_worlds.tiles import BLOCKS, TORCHES
from . import chars

TORCH_CH = {chars.ch(b.name) for b in BLOCKS if b.name in TORCHES.values()}     # (on the floor, or on a wall of each side)
SIDES = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}


def yard(s, out) -> dict:
    """{(x, y): "campfire"} outside a roofed home: its campfire taken out of the room, set beside the path by the door,
    two steps out (`out`: the way out of it, a step), past the roof's eaves. {} with no roof or no campfire."""
    if not s.roofed or "campfire" not in s.storeys[0].values():
        return {}
    for p in [p for p, t in s.storeys[0].items() if t == "campfire"]:
        del s.storeys[0][p]
    (dx, dy), (x, y) = out, s.doors[0]
    x, y = x + 2 * dx, y + 2 * dy                    # (two steps out: past the roof's eaves, one tile past the walls)
    foot = s.inside | s.ring | set(s.path)
    spot = next(((x + i, y + j) for i, j in ((dy, dx), (-dy, -dx)) if (x + i, y + j) not in foot), None)
    return {spot: "campfire"} if spot else {}


def placed(plan, cell, X, Y, item, land) -> tuple:
    """A piece as the ring tool lays it (rl/verbs.py split): (X, Y, item) on the ground; (X, Y, item, z) a block or a
    thing over it; a torch with the side of the wall
    beside it, (X, Y, "torch", z or None, {"wall": side})."""
    dx, dy, dz, piece = cell
    if piece == "torch":
        walls = {(c[0], c[1]) for c in plan.cells if c[3] == "wall" and c[2] == dz + 1}   # (its lower block: rl/walls.py)
        side = next((k for k, (i, j) in SIDES.items() if (dx + i, dy + j) in walls), None)
        return (X, Y, item, land + dz if dz > 0 else None, {"wall": side} if side else {})
    return (X, Y, item) if dz <= 0 else (X, Y, item, land + dz)    # (a roof too, at its cell: on the wall's top block,
    #   its height named: the game once put an unnamed roof a storey up - over a wall it found none, 11180 tries)
