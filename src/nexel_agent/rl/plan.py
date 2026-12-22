"""What the build verb lays (rl/build.py, #66): a plan's cells (dx, dy, dz, piece) in the order laid, the tiles it is
laid from (dx, dy, dz: dz the height one stands at, over the home's land), spare ones used when they are open ground,
the tiles that must be open for it, a flight of stairs laid from beside it, and the way up to each storey (the stairs'
top tile: a stand up there is used once that flight is laid). The hut (rl/build.py PLAN), a grid the architect drew
(rl/blueprint.py) and a build of storeys (rl/structure.py) are each one."""

import math

from nexel_worlds.sim.bodies import in_reach, reach_of
from nexel_worlds.sim.storeys import STOREY

R = reach_of("use")                 # (the game's reach: its table's and a tile of lead, height counted)
BLOCKS = ("plank", "roof", "stone_block", "dirt", "wall")      # what goes in a cell (stone and earth: land in a cell, up a
#                                                       storey only); the rest stands on the land or on a block
SHELL = ("wall", "door", "fence")


class Plan:
    def __init__(self, cells, stands, spare=(), clear=None, from_=None, ways=None, part=None):
        self.cells, self.stands, self.spare = list(cells), tuple(stands), tuple(spare)
        self.from_, self.ways = dict(from_ or {}), dict(ways or {})   # (a stand: the cells that open the way to it)
        ground = [(x, y) for x, y, z, p in self.cells if z == 0 or (p == "wall" and z < STOREY)] + \
            [(x, y) for x, y, z in self.stands if z == 0]                    # (a wall's tile is the site's: its blocks over it)
        self.clear = set(clear) if clear is not None else set(ground)
        self.rim = {(x + i, y + j) for x, y in self.clear for i in (-1, 0, 1) for j in (-1, 0, 1)} - self.clear
        self.under = {(x, y, z) for x, y, z, p in self.cells if p in BLOCKS}   # (a block on one: laid after it)
        self.dug = [c for c in self.cells if c[3] == "dig"]
        self.dug_tiles = {c[:2] for c in self.dug}
        self.part = dict(part or {})                          # (a compound's: which part a cell is of)
        self.shells = {}                                      # ((part, dz): its walls and doors at that height)
        for c in self.cells:
            if c[3] in SHELL:                                 # (a wall's blocks: its storey's, at the floor they stand on)
                self.shells.setdefault((self.part.get(c, 0), c[2] - c[2] % STOREY if c[3] == "wall" else c[2]), []).append(c)

    @property
    def pieces(self) -> list:
        """(dx, dy, piece) of what is laid on the land and the roof over it (the hut's terms: rl/home.py, judge.laid)."""
        return [(x, y, p) for x, y, z, p in self.cells if z == 0 or (p == "roof" and z == STOREY) or (p == "wall" and z == 1)]   # (a wall once)

    @property
    def ground(self) -> list:
        """The stands on the land, (dx, dy): the first one is where the home is read from (rl/home.py inside)."""
        return [(x, y) for x, y, z in self.stands if z == 0]

    def wide(self) -> bool:
        """Wider than the view can show with its rim (2 * VIEW_R - 3 tiles): judged on what of it is in view (site.py)."""
        from .chars import VIEW_R
        x0, y0, x1, y1 = self.box()
        return x1 - x0 > 2 * VIEW_R - 3 or y1 - y0 > 2 * VIEW_R - 3

    def box(self):
        """(x0, y0, x1, y1) of what must be open ground for it."""
        return min(x for x, _ in self.clear), min(y for _, y in self.clear), max(x for x, _ in self.clear), \
            max(y for _, y in self.clear)

    def away(self, me: dict, hx: int, hy: int, seen) -> tuple:
        """(x, y, how far) of its nearest tile from `me`, how far None when one is in view (seen(X, Y): the grid's char
        or None) - the build verb's measure of a home far off, the store's too (rl/build.py, rl/building.py)."""
        cx, cy = min(((hx + x, hy + y) for x, y in self.clear), key=lambda p: abs(p[0] - me["x"]) + abs(p[1] - me["y"]))
        return cx, cy, None if seen(cx, cy) is not None else math.hypot(cx - me["x"], cy - me["y"])

    def reaches(self, s, cell, rise=0, inside=False) -> bool:
        """Is `cell` laid from stand `s`: in the game's reach, not a thing on the tile it stands on (a flight of
        stairs: from its foot only). `rise`: how far the stand's real ground is over the plan's (a stand on the slope
        by the home). `inside`: a cell under its tile's current top, dug from the tile beside it, from the feet to the
        head (the game's rule, sim/underground.py _lower: `h <= z <= h + 2`, copied from there)."""
        dx, dy, dz, p = cell
        if cell in self.from_:
            return s in self.from_[cell]
        if s[:2] == (dx, dy) and (p not in BLOCKS or s[2] >= dz):
            return False
        z = s[2] + rise
        if inside and not (abs(dx - s[0]) + abs(dy - s[1]) == 1 and z <= dz <= z + 2):
            return False
        return in_reach(dx - s[0], dy - s[1], dz - z, R)

    def usable(self, s, laid) -> bool:
        """Can one stand there now: the way to it laid (an upper storey's stairs, a dug tile's cells)."""
        return all(laid(c) for c in self.ways.get(s, ()))

    def stand_for(self, cell, open_=lambda s: True, laid=lambda c: True, shut=lambda s: False, rise=lambda s: 0, inside=lambda c: False):
        """The stand nearest `cell` that reaches it (the game's reach, height counted): not on a thing's own tile, a
        spare one only when `open_`, one up a storey or down a dug way only once the way is laid; a flight of stairs or
        a dig from its own stand. None. Never one `shut`: a walk found no way to it (the round home on seed 203: shut in
        by its own walls, the door's stand outside, 713 walks)."""
        dx, dy, dz, p = cell
        if cell in self.from_:
            return next((s for s in self.from_[cell] if (open_(s) or s in self.stands) and self.usable(s, laid) and not shut(s)), None)
        ok = [s for s in self.stands if self.usable(s, laid) and not shut(s)] + [s for s in self.spare if open_(s) and not shut(s)]
        ok = [s for s in ok if self.reaches(s, cell, rise(s), inside(cell))]
        return min(ok, key=lambda s: (dx - s[0]) ** 2 + (dy - s[1]) ** 2 + ((dz - s[2] - rise(s)) / 2) ** 2, default=None)

    def held(self, cell, laid) -> bool:
        """A block over a storey goes down once that storey's walls and door all stand (a roof on an open ring is a
        roof on air: r61); a thing up a storey once the floor under it is laid; anything else, at once."""
        dx, dy, dz, p = cell
        if p == "seed":                                   # (sown in the soil tilled for it)
            return laid((dx, dy, dz, "till"))
        if p == "dig":
            return True                                   # (dug from its own stand, once that is dug: stand_for)
        if p == "stairs" and not all(laid(c) for c in getattr(self, "after", {}).get(cell, ())):
            return False                                  # (a flight once its door's column stands: rl/plan.py after)
        if p not in BLOCKS:                               # (a thing up a storey stands on the floor laid under it)
            if dz < 0:                                    # (on a dug floor: once all is dug - a chair set early
                return all(laid(c) for c in self.dug)     # stands in the way of what is still to dig)
            return dz == 0 or p == "stairs" or laid((dx, dy, dz, "plank"))
        if (dx, dy, dz - 1) in self.under:                # (a roof's layer on the one under it: that one first)
            below = next(c for c in self.cells if c[:3] == (dx, dy, dz - 1))
            return laid(below)
        return all(laid(c) for c in self.shells.get((self.part.get(cell, 0), dz - STOREY), ()))


def of_pieces(pieces, stands, spare=()) -> Plan:
    """A plan on the land, from (dx, dy, piece): the hut's, a grid's. Its roof goes a storey over the land."""
    from .walls import raised
    return Plan(raised([(x, y, STOREY if p == "roof" else 0, p) for x, y, p in pieces]), [(x, y, 0) for x, y in stands],
                [(x, y, 0) for x, y in spare])


def of_structure(s) -> Plan:
    """A design drawn (rl/structure.py, rl/dug.py, rl/garden.py, rl/compound.py): each says its own cells, stands,
    open ground, the cells laid from a stand of their own, and the ways to its stands."""
    stands, spare = s.stands()
    plan = Plan(s.cells(), stands, spare, clear=s.clear(), from_=s.from_(), ways=s.ways(),
                part=s.part_of() if hasattr(s, "part_of") else None)
    plan.steps = {p for top, steps, _, _ in getattr(s, "stairs", []) for p in (top, *steps)}   # (its flights' tiles)
    plan.flights = {top: len(steps) for top, steps, _, _ in getattr(s, "stairs", [])}   # (stairs a flight takes: a step
    plan.after = {}                                                                   # each, the game runs them out)
    for top, steps, _, k in getattr(s, "stairs", []):     # (the game runs a flight up to the first open place beside its
        door = (2 * top[0] - steps[1][0], 2 * top[1] - steps[1][1])    # top: its door's column laid first, else a storey
        plan.after[(*top, 0, "stairs")] = [c for c in plan.cells        # under it is open and the flight stops there;
                                           if c[:2] == door and c[2] <= STOREY * k    # its own door need not stand, only
                                           and c[3] not in ("stairs", "door")]        # its floor and the walls under it)
    return plan


def drawn(rows) -> Plan:
    """The plan of a grid the architect drew (rl/blueprint.py): its pieces, laid from the floor the door leads to once
    all is in (a tile the furniture closes round is never stood on: it would wall itself in) and from its path; spare,
    the ring round the walls outside."""
    from . import blueprint as bp
    at = lambda x, y: rows[y][x] if 0 <= y < len(rows) and 0 <= x < len(rows[y]) else " "      # noqa: E731
    near = lambda p: [(p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)]  # noqa: E731
    doors = [(x, y) for y, r in enumerate(rows) for x, ch in enumerate(r) if ch == "D"]
    walked, stack = [], [q for d in doors for q in near(d) if at(*q) == "."]
    while stack:
        p = stack.pop()
        if p not in walked:
            walked.append(p)
            stack += [q for q in near(p) if at(*q) == "." and q not in walked]
    path = [(x, y) for y, r in enumerate(rows) for x, ch in enumerate(r) if ch == "="]
    ps = bp.pieces(rows)
    shell = [(x, y) for x, y, p in ps if p in ("wall", "door", "fence")]
    x0, y0 = min(x for x, _ in shell) - 1, min(y for _, y in shell) - 1
    x1, y1 = max(x for x, _ in shell) + 1, max(y for _, y in shell) + 1
    spare = tuple((x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)
                  if (x in (x0, x1) or y in (y0, y1)) and (x, y) not in path)
    return of_pieces(ps, tuple(sorted(walked, key=lambda q: (q[1], q[0]))) + tuple(path), spare)
