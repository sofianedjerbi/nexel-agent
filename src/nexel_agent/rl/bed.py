"""Its bed, slept in (#135, wave 1): a player's home is where it wakes after dying. Once all of its home is laid, the
build verb's last step walks to the bed and lies in it (the game's sleep sets where you wake, and heals a little), till
the game says it wakes there. (The showcase: Rook built a house with a bed and never lay in it; killed by a mossback,
it woke at the world's spawn, far from home, its pack lost.)"""

from nexel_worlds.sim.observe import ITEMS
from nexel_worlds.tiles import BED_BLOCKS, BEDS, BLOCKS

BED_CH = frozenset(b.char for b in BLOCKS if b.name in BED_BLOCKS)     # (a bed stands one of four ways, a block each:
BED = BEDS["N"]                                                        # tiles.BEDS; "bed" is also the item laid)


def thing(block):
    """The block as the thing it is: a bed whichever way its head points, else the block itself."""
    return BED if block in BED_BLOCKS else block


def is_bed(obs, dx, dy, ch) -> bool:
    """Does the grid's `ch`, dx, dy from it, show a bed? ("$" is both bed_w's char and the grid's items lying on bare
    ground: a bed where no pile is listed there.)"""
    return ch in BED_CH and not (ch == ITEMS and any((p["dx"], p["dy"]) == (dx, dy) for p in obs.get("items") or ()))


def slept(obs, X: int, Y: int) -> bool:
    """Does it wake at the bed on (X, Y)? (The game's spawn: [x, y], or [x, y, z] for a bed upstairs.)"""
    spawn = obs["self"].get("spawn") or ()
    return tuple(spawn[:2]) == (X, Y)


def to_bed(obs, hx: int, hy: int, land: int, plan, is_laid, open_):
    """The next tool call to lie in its home's bed: walk to where the bed is reached from, then sleep; None when it
    has no bed laid, or wakes there already."""
    me = obs["self"]
    for cell in plan.cells:
        dx, dy, dz, piece = cell
        if piece != "bed" or not is_laid(cell) or slept(obs, hx + dx, hy + dy):
            continue
        stand = plan.stand_for(cell, open_, is_laid)
        if stand is None:
            return None
        sx, sy, sz = hx + stand[0], hy + stand[1], land + stand[2]
        if (me["x"], me["y"], me.get("z", 0)) != (sx, sy, sz):   # (at its height too: on the floor over the bed's
            return "move_to", {"x": sx, "y": sy, "z": sz}       # stand the game read that floor, not the bed - 7000 tries)
        return "sleep", {"x": hx + dx, "y": hy + dy}
    return None


def in_reach(obs, r) -> dict | None:
    """Where the nearest bed within r of it is, as the game's x, y (its sleep takes a bed in reach that way, height
    counted; sent "the way it faces", one in reach elsewhere was "grass, not a bed": r68, 95 times)."""
    me, vr = obs["self"], len(obs["grid"]) // 2
    at = [(abs(dx) + abs(dy), dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if is_bed(obs, dx, dy, obs["grid"][vr + dy][vr + dx])]
    return {"x": me["x"] + min(at)[1], "y": me["y"] + min(at)[2]} if at else None

