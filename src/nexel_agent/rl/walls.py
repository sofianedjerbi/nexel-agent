"""Walls are blocks (nexel-agent#141; the game's nexel-worlds#457: "walls should be blocks"). A design still says
where its walls go; each wall is laid as its block in the two cells over its floor (the game's base + 1 and base + 2),
each on the one under it, and the roof or the next floor rests on the top one, a storey up as before. A room is
closed by blocks put two high, as the game shelters it. The names below are the one place they are spelled."""

WALL_BLOCKS = ("plank", "stone_block")       # what a wall is built of: the game's wood_wall -> plank, stone_wall -> stone_block
HIGH = (1, 2)                                # its cells: this many layers over its floor
WALL_OF = {"plank": "wood_wall", "stone_block": "stone_wall"}     # a wall of blocks, as the judge names what closes a room


def raised(cells) -> list:
    """The cells, each wall `(x, y, dz, "wall")` laid as its two blocks `(x, y, dz + 1, "wall"), (x, y, dz + 2, "wall")`,
    in the order the rest is in (the lower first: each block on the one under it)."""
    return [(x, y, dz + h, p) for x, y, dz, p in cells for h in (HIGH if p == "wall" else (0,))]


def walled(put, z):
    """Is a tile walled for a room whose floor is at z: blocks put at z + 1 and z + 2 (`put(k)`: a block somebody put
    in that cell)?"""
    return all(put(z + h) for h in HIGH)
