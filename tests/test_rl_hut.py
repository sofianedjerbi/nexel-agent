"""The `build` verb (rl/build.py): picked again and again in the game's own sim, it lays a hut a player would call a
home - closed, a door, a fire, a bed, a roof - and the judge (rl/judge.py) says so."""

from nexel_agent.rl import judge
from nexel_agent.rl.build import W, H
from nexel_agent.rl.core import SimEnv
from rl_kit import idx

BUILD = idx("build")


def test_a_hut_from_the_pack_by_building_alone():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.folk = []
    env.a.inventory.clear()
    env.a.inventory.update({"stone_wall": 16, "door": 1, "bed": 1, "campfire": 1, "roof": 25})
    env.obs = env.look()
    for _ in range(400):
        o = env.encoded()
        if not o["mask"][BUILD]:
            break
        env.step(BUILD)
    if "roofs" not in env.look():
        import pytest
        pytest.skip("the game's observation shows no roofs yet (sofianedjerbi/nexel-worlds#45)")
    hx, hy = env.social.home
    v = judge.verdict(env.sim.world, hx + W // 2, hy + H // 2)
    assert v["grade"] == v["of"], judge.told(v)


def test_a_start_with_a_home_kit_holds_the_hut_pieces():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, home_pct=100)
    env.reset(7)
    inv = env.a.inventory
    assert inv.get("door", 0) + inv.get("roof", 0) + inv.get("plank", 0) + inv.get("stone_block", 0) > 10   # (walls: blocks)


def test_a_pit_dug_in_the_spot_makes_it_choose_another():
    """The body dug a pit where its hut was to stand: the game refuses walls beside lower ground, so the spot is left."""
    from nexel_agent.rl.actions import built
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.folk = []
    env.a.inventory.update({"stone_wall": 16})
    o = env.look()
    built(o, env.social)
    hx, hy = first = env.social.home
    w = env.sim.world
    env.sim.set_tile(hx + 1, hy + 1, level=w.level(hx + 1, hy + 1) - 1)     # (as a dig: told, the view asks its land again)
    built(env.look(), env.social)
    assert env.social.home != first


def test_a_home_at_the_edge_of_view_is_kept():
    """Ten tiles off, part of the ring round the spot is out of view: unknown is not lower, the home stays."""
    from nexel_agent.rl.actions import built
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.folk = []
    env.a.inventory.update({"stone_wall": 16})
    built(env.look(), env.social)
    home = env.social.home
    env.a.x, env.a.y = home[0] + 1 - 9, home[1] + 1
    built(env.look(), env.social)
    assert env.social.home == home


def test_no_roof_goes_on_an_open_ring():
    """Short of walls (spent elsewhere), it lays what walls it has and no roof: a roof on an open ring is lost."""
    from nexel_agent.rl.actions import built
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.folk = []
    env.a.inventory.clear()
    env.a.inventory.update({"stone_wall": 8, "door": 1, "roof": 25})
    cmd = built(env.look(), env.social)
    assert cmd[0] == "ring" and not any(it == "roof" for _, _, it in cmd[1]["pieces"])


def test_a_home_begun_is_one_build_from_done():
    from nexel_agent.rl import starts
    import random
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.folk = []
    env.a.inventory.clear()
    home = starts.with_a_home_begun(env.sim, env.a, random.Random(1))
    env.social.home = home
    env.social.up_laid |= starts.laid_walls(env.sim, home)       # (its walls, as the env's start keeps them: rl/core.py)
    env.obs = env.look()
    from nexel_agent.rl.judge3d import GroundView           # (its walls are blocks: read as the walls they stand for)
    w = GroundView(env.sim, env.sim.world.level(home[0] + 1, home[1] + 1))
    v = judge.verdict(w, home[0] + 1, home[1] + 1)
    assert v["checks"]["closed"] and v["checks"]["door"]
    env.step(BUILD)
    assert judge.verdict(w, home[0] + 1, home[1] + 1)["grade"] == 6


def test_a_pit_by_a_home_begun_is_not_walked_to_fill_from_a_stand_with_no_way_to_it():
    """#327 (live, 2026-12-07): its hut begun on a cave floor, a pit beside it, earth in the pack: the build walked to
    the hut's stand to fill it, 'no_path' from its ledge, 599 times from one tile. The walk ordered TRIES times from
    there is kept in no_way (rl/site.py walked_nowhere): the fill looks past a stand with no way to it, as every
    other walk of the build does."""
    from nexel_agent.rl.actions import to_command
    from nexel_agent.rl.site import TRIES, no_way
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.folk = []
    env.a.inventory.update({"stone_wall": 16, "stone_block": 4})
    o = env.look()
    to_command(BUILD, o, "N", env.social, None)
    hx, hy = env.social.home
    w = env.sim.world
    env.sim.set_tile(hx + 2, hy, block="bed")                                     # (begun: kept and mended)
    env.sim.set_tile(hx - 1, hy - 1, level=w.level(hx - 1, hy - 1) - 1)          # (a pit beside it)
    o = env.look()
    stand = (hx + 1, hy + 1)                                                      # (the hut's stand: where a fill is from)
    assert to_command(BUILD, o, "N", env.social, None) == ("move_to", {"x": stand[0], "y": stand[1]})
    steps = [to_command(BUILD, o, "N", env.social, None) for _ in range(TRIES)]   # (the game answered no_path each time)
    assert stand in no_way(env.social) and steps[-1] != ("move_to", {"x": stand[0], "y": stand[1]}), steps
