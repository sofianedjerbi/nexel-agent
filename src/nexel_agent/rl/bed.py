"""Its bed, slept in (#135, wave 1): a player's home is where it wakes after dying. Once all of its home is laid, the
build verb's last step walks to the bed and lies in it (the game's sleep sets where you wake, and heals a little), till
the game says it wakes there. (The showcase: Rook built a house with a bed and never lay in it; killed by a mossback,
it woke at the world's spawn, far from home, its pack lost.)"""

from nexel_worlds.sim.bodies import reach_of
from nexel_worlds.sim.constants import DAY_TICKS, LAYER
from nexel_worlds.tiles import BED_BLOCKS, BEDS, BLOCKS
from . import chars

BED_CH = frozenset(chars.ch(b.name) for b in BLOCKS if b.name in BED_BLOCKS)     # (a bed stands one of four ways, a block each:
BED = BEDS["N"]                                                        # tiles.BEDS; "bed" is also the item laid)


NIGHT = .75                    # night: the day's last quarter (the game's is_night, sim/core.py: glooms patrol)


def night(obs) -> bool:
    """Is it night, as the game says it (its tick's "night": sim/core.py is_night), else as it counts it from the tick
    (the sim's obs: the same game, its DAY_TICKS)."""
    if obs.get("night") is not None:
        return bool(obs["night"])
    return (obs.get("tick", 0) % DAY_TICKS) / DAY_TICKS >= NIGHT


def does(obs, at) -> bool:
    """Does a sleep in the bed `at` do anything (sim/sleeping.py): at night it lies down; by day the game only sets
    where it wakes ("why": "day"), which a bed it wakes at already does not change. (Live 12-05: by day, waking at that
    bed, the body slept 1297 of 1506 decisions and the home stood unbuilt: #260.)"""
    return at is not None and (night(obs) or not slept(obs, at["x"], at["y"]))


def thing(block):
    """The block as the thing it is: a bed whichever way its head points, else the block itself."""
    return BED if block in BED_BLOCKS else block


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


def in_reach(obs) -> dict | None:
    """Where the nearest bed the game reaches is, as its x, y: within its use reach as the game counts it, the height
    between counted (actions.within; a bed on a cliff beside it, 7 layers up, was offered and refused: #244). Its sleep
    takes a bed in reach that way (sent "the way it faces", one in reach elsewhere was "grass, not a bed": r68, 95 times)."""
    from . import actions                        # (actions sends the sleep this finds: imported when asked)
    me, vr, n = obs["self"], len(obs["grid"]) // 2, int(reach_of("use") + .5)
    at = []
    for dy in range(-n, n + 1):
        for dx in range(-n, n + 1):
            e = {"dx": dx, "dy": dy}
            if obs["grid"][vr + dy][vr + dx] in BED_CH and actions.within(obs, e, "use"):
                at.append((dx * dx + dy * dy + (actions.dz_of(obs, e) * LAYER) ** 2, dx, dy))
    return {"x": me["x"] + min(at)[1], "y": me["y"] + min(at)[2]} if at else None
