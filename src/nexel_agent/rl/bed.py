"""Its bed, slept in (#135, wave 1): a player's home is where it wakes after dying. Once all of its home is laid, the
build verb's last step walks to the bed and lies in it (the game's sleep sets where you wake; it heals nothing, sim/sleeping.py), till
the game says it wakes there. (The showcase: Rook built a house with a bed and never lay in it; killed by a mossback,
it woke at the world's spawn, far from home, its pack lost.)"""

from nexel_worlds.sim.bodies import reach_of
from nexel_worlds.sim.constants import LAYER
from nexel_worlds.sim.entities import CREATURES
from nexel_worlds.sim.sleeping import PROWL_R
from nexel_worlds.sim.wild import SEES_HIGH
from nexel_worlds.tiles import BED_BLOCKS, BEDS, BLOCKS
from . import chars

BED_CH = frozenset(chars.ch(b.name) for b in BLOCKS if b.name in BED_BLOCKS)     # (a bed stands one of four ways, a block each:
BED = BEDS["N"]                                                        # tiles.BEDS; "bed" is also the item laid)


def night(obs) -> bool:
    """Is it night, as the game says it: its tick's "night" (sim/core.py is_night), which the view passes on, live and
    in the sim (rl/stream.py)."""
    return bool(obs.get("night"))


def does(obs, at) -> bool:
    """Does a sleep in the bed `at` do anything (sim/sleeping.py): at night it lies down; by day, or with a biter
    prowling near (prowled), the game only sets where it wakes ("why": "day", "prowl"), which a bed it wakes at
    already does not change. (Live 12-05: by day, waking at that bed, the body slept 1297 of 1506 decisions and the
    home stood unbuilt: #260.)"""
    return at is not None and (night(obs) and not prowled(obs) or not slept(obs, at["x"], at["y"]))


def prowled(obs) -> bool:
    """Is a biter awake near enough to keep it up (sim/sleeping.py prowls: a creature that bites, not asleep, PROWL_R
    tiles off at most, near its height - wild.py SEES_HIGH)? Then the game's sleep only sets where it wakes ("why":
    "prowl"), as by day (#264)."""
    return any("damage" in CREATURES.get(e.get("kind"), {}) and e.get("act") != "sleep"
               and max(abs(round(e["dx"])), abs(round(e["dy"]))) <= PROWL_R and abs(e.get("dz") or 0) <= SEES_HIGH
               for e in obs.get("entities") or [])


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
        if piece != "bed" or not is_laid(cell) or slept(obs, hx + dx, hy + dy) \
                or [hx + dx - me["x"], hy + dy - me["y"]] in obs.get("beds_taken", ()):   # (someone lies in it: bed_taken, #278)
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
    """Where the nearest bed its sleep lies in is, as its x, y: the view's beds, the game's own choice of each tile in
    reach (sleeping.py bed_at over the land sent: in reach as the game counts it, the height between too, #244; not
    behind the land, #250; a bed upstairs at its floor's height, which the grid, the land's, never shows, #278), and no
    one else lying in it (the view's beds_taken: the game refuses it, bed_taken, #278). Its sleep takes a bed in reach
    that way (sent "the way it faces", one in reach elsewhere was "grass, not a bed": r68, 95 times)."""
    me = obs["self"]
    at = [(dx * dx + dy * dy + (dz * LAYER) ** 2, dx, dy) for dx, dy, dz in obs.get("beds", ())
          if [dx, dy] not in obs.get("beds_taken", ())]
    return {"x": me["x"] + min(at)[1], "y": me["y"] + min(at)[2]} if at else None
