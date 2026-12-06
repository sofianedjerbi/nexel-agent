"""Its bed, slept in (#135, wave 1): sent home by the planner, its home laid, the build verb's last step lies in the
bed, so it wakes there after dying (the showcase: a house with a bed never lain in; killed, Rook woke far from home).
Only then: when to sleep is the planner's (#150)."""

import pytest
from test_rl_project import HOUSE, run

from nexel_agent.rl.bed import slept
from nexel_agent.rl.stream import look


def test_a_home_laid_whole_ends_with_its_bed_where_it_wakes():
    env, left, n = run(HOUSE, 306, 1500, rest=True)
    assert not left, (n, left[:4])
    hx, hy = env.social.home
    bed = next((hx + dx, hy + dy) for dx, dy, _, p in env.social.plan.cells if p == "bed")
    assert env.a.spawn and tuple(env.a.spawn[:2]) == bed, (env.a.spawn, bed)
    assert slept(env.obs, *bed)



def test_a_build_laid_does_not_send_it_to_bed_unless_the_planner_sent_it_home():
    env, left, n = run(HOUSE, 306, 1500)
    assert not left, (n, left[:4])
    hx, hy = env.social.home
    bed = next((hx + dx, hy + dy) for dx, dy, _, p in env.social.plan.cells if p == "bed")
    assert not (env.a.spawn and tuple(env.a.spawn[:2]) == bed)        # (when to sleep: the planner's - #150)


def test_it_lies_in_its_bed_once_and_not_again():
    env, left, n = run(HOUSE, 306, 1500, rest=True)
    env2, _, n2 = run(HOUSE, 306, n + 50, rest=True)
    assert n2 == n                                       # (slept, the build verb has nothing left: the project ends)


def test_the_planner_sends_it_home_and_the_body_goes_by_the_build_verb():
    """A goal "home" (back home: what it lacks finished, its bed lain in - before night, or far off): the body's action
    is the build verb, as for "build", which walks it home from afar (rl/build.py) and ends lying in its bed."""
    import asyncio

    import numpy as np
    from test_rl_mind import OBS, FakeHTTP, tmp_path_factory

    from nexel_agent.rl.actions import ACTIONS
    from nexel_agent.rl.mind import GOALS_DOC, Mind
    assert "home (back to your home" in GOALS_DOC
    b = next(k for k, a in enumerate(ACTIONS) if a[0] == "build")
    m = Mind("Rook", "a quiet player", "http://x", FakeHTTP('{"goal": "home"}'), tmp_path_factory())
    m.now.see(OBS)
    m.see(OBS)
    asyncio.run(m.think(OBS))
    assert m.building and m.steer(3, np.ones(len(ACTIONS), bool), 0.0) == b



def test_under_an_upper_floor_it_sleeps_from_the_ground_storey_not_the_floor_over_it():
    """Two storeys, seed 7: stood on the upper floor over the bed's stand, the game read that floor, not the bed, and
    it tried 7000 times. Its stand is its height too: from up there it walks down to it before it sleeps."""
    from types import SimpleNamespace

    from test_rl_structure import UNLIT

    from nexel_agent.rl.bed import to_bed
    from nexel_agent.rl.dug import design_of
    from nexel_agent.rl.plan import of_structure
    plan = of_structure(design_of(UNLIT["two storeys"]))
    bed = next(c for c in plan.cells if c[3] == "bed")
    stand = plan.stand_for(bed)
    me = {"x": 10 + stand[0], "y": 10 + stand[1], "spawn": None}
    up = to_bed({"self": {**me, "z": stand[2] + 3}}, 10, 10, 0, plan, lambda c: True, lambda s: True)
    assert up == ("move_to", {"x": me["x"], "y": me["y"], "z": stand[2]}), up
    here = to_bed({"self": {**me, "z": stand[2]}}, 10, 10, 0, plan, lambda c: True, lambda s: True)
    assert here == ("sleep", {"x": 10 + bed[0], "y": 10 + bed[1]}), here


@pytest.mark.parametrize("face", ["N", "E", "S", "W"])
def test_a_bed_set_down_any_way_is_read_laid_and_slept_in(face):
    """The game sets a bed down four ways, a block and a char each (tiles.BEDS, nexel-worlds#543): any of them is its
    bed laid, the bed the body learned ("B"), and the bed it sleeps in. bed_w's "$" is the grid's items on bare ground
    too: a pile lying beside it is no bed."""
    from nexel_worlds.tiles import BEDS

    from nexel_agent.rl.build import laid
    from nexel_agent.rl.core import SimEnv
    from nexel_agent.rl.encode import CHAR_ID, SIDE, encode
    from rl_kit import idx
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    for i in range(-3, 4):
        for j in range(-3, 4):
            if i or j:
                sim.set_tile(a.x + i, a.y + j, block="none")
    a.inventory["bed"] = 1
    act = sim.submit(a, "place", {"x": a.x + 2, "y": a.y + 1, "item": "bed", "face": face})
    while act.result is None:
        sim.step()
    assert act.result.get("ok") and sim.world.block(a.x + 2, a.y + 1) == BEDS[face], (act.result, sim.world.block(a.x + 2, a.y + 1))
    sim.items[(a.x - 1, a.y)] = {"wood": 1}                       # (a pile: "$" on the grid; a bed any way is no "$", #193)
    env.obs = obs = look(sim, a)
    assert laid(obs, a.x + 2, a.y + 1, "bed") and not laid(obs, a.x - 1, a.y, "bed")
    grid, r = encode(obs)["grid"].reshape(SIDE, SIDE), SIDE // 2
    assert grid[r + 1, r + 2] == CHAR_ID["B"] and grid[r, r - 1] == CHAR_ID["$"]
    assert env.encoded()["mask"][idx("sleep")]
    env.step(idx("sleep"))
    assert "sleep_bed" in env.ledger.done and tuple(a.spawn[:2]) == (a.x + 2, a.y + 1), (face, a.spawn, env.ledger.done)
