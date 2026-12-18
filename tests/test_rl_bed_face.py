"""A bed is laid on the one tile its plan gives it (#355): since nexel-worlds #705 a bed laid with no face is turned away
from who lays it, and east or west it lies on two tiles, its head on the plan's next cell (a wall, a chest): refused."""

from nexel_agent.rl.verbs import split
from nexel_worlds.tiles import BEDS, BED_HEAD


def test_every_bed_it_lays_says_a_face_that_keeps_it_on_one_tile():
    ring = ("ring", {"pieces": [(1, 1, "bed"), (2, 1, "plank", 1), (0, 0, "campfire")]})
    front = ("place", {"dir": "E", "item": "bed"})
    steps = split(ring) + split(front)
    beds = [a for t, a in steps if t == "place" and a["item"] == "bed"]
    assert len(beds) == 2 and all(a.get("face") in BEDS and BEDS[a["face"]] not in BED_HEAD for a in beds), steps
    assert all("face" not in a for t, a in steps if t == "place" and a["item"] != "bed"), steps
