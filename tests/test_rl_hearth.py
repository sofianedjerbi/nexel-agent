"""Light and fire in a home (#135, nexel-worlds#431): a roofed home is lit by torches hung on its walls, its campfire
outside by the door (the owner: "campfire INSIDE the house? wtf"); a base keeps its campfire in it."""

import pytest
from test_rl_project import HOUSE, run
from test_rl_structure import DESIGNS

from nexel_agent.rl import judge3d
from nexel_agent.rl.structure import Structure

LIT = {**HOUSE, "furniture": {**HOUSE["furniture"], "torch": [1, 0]}}


def test_a_roofed_homes_campfire_stands_outside_by_its_door_past_the_eaves_and_a_base_keeps_its_own():
    s = Structure(LIT)
    assert "campfire" not in s.storeys[0].values()
    (fx, fy), = s.yard
    x, y = s.doors[0]
    assert (fx, fy) not in s.inside | s.ring | set(s.path) and abs(fx - x) == 1 and fy - y == 2, (s.yard, s.doors)
    assert (fx, fy, 0, "campfire") in s.cells() and (fx, fy) in s.clear()
    base = Structure(DESIGNS["round base"])
    assert not base.yard and "campfire" in base.storeys[0].values()


def test_lit_by_a_torch_by_its_bed_it_passes_and_unlit_it_is_told():
    assert judge3d.judged(LIT)["failed"] == []
    j = judge3d.judged({**LIT, "furniture": {k: v for k, v in LIT["furniture"].items() if k != "torch"}})
    assert {"lit", "light_by_bed"} <= set(j["failed"]) and "torches hung on its walls" in judge3d.told(j), judge3d.told(j)


@pytest.mark.parametrize("seed", [7, 44])
def test_from_an_empty_pack_a_lit_house_stands_its_torch_hung_its_fire_outside_its_bed_slept_in(seed):
    """Coal mined (rl/mine.py), back up its stairway, the house laid, the torch hung on the wall beside it (the game's
    torch_n: on the north wall), the campfire outside, its bed lain in (the planner sent it home: #150)."""
    env, left, n = run(LIT, seed, 3000, rest=True)
    assert not left, (seed, n, left[:4])
    hx, hy = env.social.home
    w, s = env.sim.world, Structure(LIT)
    (tx, ty), = [p for p, t in s.storeys[0].items() if t == "torch"]
    (fx, fy), = s.yard
    assert w.block(hx + tx, hy + ty).startswith("torch_") and w.block(hx + fx, hy + fy) == "campfire"
    assert env.a.spawn
