"""The home's land level (rl/build.py home_level, rl/site.py _land) on a stone-roofed plan (#213)."""

from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.stream import look

SPEC = {"shape": "rect", "width": 3, "depth": 3, "storeys": 1, "door": "south",
        "roof": {"style": "flat", "material": "stone_block", "eaves": "dirt", "ridge": "stone_block"}, "floor": "plank",
        "furniture": {"bed": [1, 1], "table": [0, 0], "torch": [1, 1], "workbench": [2, 0], "chest": [0, 2]},
        "path": 3, "underground": False, "garden": False, "parts": [], "walled": "south"}   # (live trial 2026-11-30's plan.json)


def _site(land, beyond):
    """A stone-roofed home on land at `land`, nothing laid; the land past its footprint (its path's far end) at
    `beyond`: the read of its level must be its own land's."""
    from nexel_agent.rl.architect import plan_from
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    sim, a = env.sim, env.a
    plan = plan_from({"spec": SPEC})
    hx, hy = a.x - 2, a.y - 2                       # (it stands on the plan's first ground stand, (2, 2))
    foot = {(x, y) for x, y, z, p in plan.cells if p != "path"} | {(x, y) for x, y in plan.rim}
    for dx in range(-3, 8):
        for dy in range(-3, 10):
            sim.set_tile(hx + dx, hy + dy, ground="grass", block="none", level=land if (dx, dy) in foot else beyond)
    a.z = land
    env.social.home, env.social.plan = (hx, hy), plan
    env.obs = look(sim, a)
    return env, plan


def test_a_stone_roofed_home_reads_its_own_land_not_its_paths_far_end():
    from nexel_agent.rl.build import home_level
    env, plan = _site(6, 9)                            # (trial 2026-11-30: land 5-8 at home, 9 down its path)
    lv = home_level(env.obs, env.social, plan)
    assert lv == 6, f"home_level {lv}, land under its stands {[env.sim.world.level(env.social.home[0] + x, env.social.home[1] + y) for x, y in plan.ground]}"


def test_a_sloped_site_is_not_flat_for_a_stone_roofed_plan():
    from nexel_agent.rl.site import flat
    env, plan = _site(6, 6)
    hx, hy = env.social.home
    env.sim.set_tile(hx + 1, hy + 1, ground="grass", block="none", level=7)   # (a bump inside its walls)
    env.obs = env.look()
    assert not flat(env.obs, hx, hy, plan)


def test_its_stone_roof_laid_is_not_read_as_its_land():
    """Once read off its own land, its level is kept; its stone roof laid shows as land up there, and is not read
    as its level, even with its path's far end higher (the review of #214: 9 read before)."""
    from nexel_agent.rl.build import home_level
    from nexel_agent.rl.site import flat
    for beyond in (6, 9):                               # (its path level with it, and up a slope to 9)
        env, plan = _site(6, beyond)
        sim, a = env.sim, env.a
        hx, hy = env.social.home
        assert home_level(env.obs, env.social, plan) == 6                # (read and kept before any of it is laid)
        for dx, dy, dz, p in plan.cells:                # (its stone roof, laid: land up there, the heights show its top)
            if p == "stone_block":
                sim.placed.put(hx + dx, hy + dy, 6 + dz, p)
                sim.set_cell(hx + dx, hy + dy, 6 + dz, True, by=a, cause="place")
        env.obs = look(sim, a)
        assert home_level(env.obs, env.social, plan) == 6, beyond
        assert flat(env.obs, hx, hy, plan, 6) == (beyond == 6), beyond  # (a path up a slope: not flat, roof or none)


def test_a_hollow_under_its_footprint_is_not_its_roof():
    """The game shows a tile covered over a hollow under the land too (world.roof): the land's top is still its land
    (the review of #214: the path's 5 read for a home on 2)."""
    from nexel_agent.rl.build import home_level
    env, plan = _site(2, 5)
    sim = env.sim
    hx, hy = env.social.home
    for x, y in plan.ground[:4]:                        # (its stands inside: land 0, then air, then land up to 2)
        sim.world.set(hx + x, hy + y, level=-2)
        sim.world.set_cell(hx + x, hy + y, 2, True)
    env.obs = look(sim, env.a)
    assert home_level(env.obs, env.social, plan) == 2


def test_its_level_is_kept_across_a_restart(tmp_path):
    """Kept in its memory with its home (a stone roof laid reads as land after a restart, nothing to read it off)."""
    from types import SimpleNamespace
    from nexel_agent.rl.mind import Mind
    m = Mind("Rook", "calm", "http://x", None, tmp_path / "memory.json")
    m.social = SimpleNamespace(home=(14, -72), home_at=((16, -71), 6))
    m.keep_home()
    m.apply({"goal": "free"})                                           # (each thought writes its memory)
    m2 = Mind("Rook", "calm", "http://x", None, tmp_path / "memory.json")
    m2.social = SimpleNamespace(home=None)
    m2.keep_home()
    assert m2.social.home == (14, -72) and m2.social.home_at == ((16, -71), 6)


def test_a_home_saved_with_no_level_and_its_roof_laid_reads_its_land_not_its_roof():
    """A memory from before #213 keeps no level: read off a covered tile, its stone roof's top would be kept as its
    level for good (the review of #214: 6 kept on land 2)."""
    from nexel_agent.rl.build import home_level
    env, plan = _site(2, 2)
    sim, a = env.sim, env.a
    hx, hy = env.social.home
    env.social.home_at = None                                            # (an old memory: no level kept)
    for dx, dy, dz, p in plan.cells:
        if p == "stone_block":
            sim.placed.put(hx + dx, hy + dy, 2 + dz, p)
            sim.set_cell(hx + dx, hy + dy, 2 + dz, True, by=a, cause="place")
    a.x, a.y = hx + plan.ground[-1][0], hy + plan.ground[-1][1]          # (on its path, outside)
    env.obs = look(sim, a)
    assert home_level(env.obs, env.social, plan) == 2
    assert env.social.home_at is None                                    # (read off its path: not kept)


def test_a_finished_dirt_roofed_home_seen_from_under_its_roof_is_flat():
    """Under its own dirt eave the game says it is in a cave (land over its head): its walls of dirt, read 4 over its
    land, are still its own laid land, not a site dug into (the review of #214)."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_rl_regrown import HUT11, PACK
    from test_rl_project import run, plan_of
    from nexel_agent.rl.build import kept_level
    from nexel_agent.rl.site import flat
    env, left, n = run(HUT11, 9, 3000, PACK)
    assert not left, (n, left[:4])
    hx, hy = env.social.home
    plan = plan_of(env.social)
    env.a.x, env.a.y = hx - 1, hy - 1                                    # (under its eave)
    env.obs = env.look()
    assert env.obs["self"].get("in_cave"), env.obs["self"]
    assert flat(env.obs, hx, hy, plan, kept_level(env.social, plan))


def test_a_pit_dug_on_its_first_stand_after_the_site_was_read_is_not_the_home_s_level():
    """#215: the level was read off the first inside tile again at every step, and kept again: a pit dug there became the
    home's level (and the real floor a bump to dig down). It is the level the site was flat at when it was first read,
    and stays so."""
    from nexel_agent.rl.build import home_level
    from nexel_agent.rl.site import inside_walls
    env, plan = _site(2, 2)
    sim, hx, hy = env.sim, *env.social.home
    env.social.home_at = None
    assert home_level(env.obs, env.social, plan) == 2                 # (the site, read as it was chosen: kept)
    x, y = inside_walls(plan)[0]
    sim.world.set(hx + x, hy + y, level=-1)                           # (a pit on the first inside tile)
    env.obs = look(sim, env.a)
    assert home_level(env.obs, env.social, plan) == 2
    assert env.social.home_at == ((hx + plan.ground[0][0], hy + plan.ground[0][1]), 2)


def _ring(env, z=None):
    from nexel_agent.rl.actions import GROUND_CH, STEP, tool_for
    from nexel_agent.rl.build import next_step
    for k in ("stone_block", "plank", "dirt", "wood", "stone", "wood_pickaxe"):
        env.a.inventory[k] = 30
    env.obs = look(env.sim, env.a)
    if z is not None:
        env.obs["self"]["z"] = z
    return next_step(env.obs, env.social, ground_ch=GROUND_CH, tool_for=tool_for, dirs=STEP)


def test_a_body_on_another_floor_of_the_stand_tile_walks_to_the_stand_at_its_height():
    """A hill over a cave has two floors on a tile (#297, live 12-05: digs refused out_of_range from a stand 5 layers
    under the cell): standing at the stand's x, y is not standing at the stand, and the walk names the height."""
    env, plan = _site(6, 6)
    stand = _ring(env)[1]["go"]
    env.a.x, env.a.y = stand["x"], stand["y"]                 # (at the stand's x, y, on the floor 3 layers under it)
    step = _ring(env, z=3)
    assert step[0] == "ring" and step[1].get("go") == stand, step
    assert "go" not in _ring(env, z=6)[1]


def _held(env, step, land):
    """Every piece of a ring step is in the game's reach from where its walk ends (nexel_worlds in_reach, dz in layers)."""
    from nexel_worlds.sim.bodies import in_reach
    go = step[1]["go"]
    return [p for p in step[1]["pieces"]
            if not in_reach(p[0] - go["x"], p[1] - go["y"], (p[3] if len(p) > 3 and isinstance(p[3], int) else land) - go["z"], 3)]


def test_build_lays_only_from_a_stand_the_game_says_reaches_it_on_a_slope():
    """The stand beside the home is on a slope 5 layers under its land (live 12-05, #297: body at level 6, dig z=11): the
    plan counted it at the home's level and every piece out of its reach was refused out_of_range."""
    env, plan = _site(6, 6)
    stand = _ring(env)[1]["go"]
    env.sim.set_tile(stand["x"], stand["y"], ground="grass", block="none", level=1)
    step = _ring(env)
    assert step[0] == "ring" and step[1]["go"], step
    assert (step[1]["go"]["x"], step[1]["go"]["y"]) != (stand["x"], stand["y"]) or step[1]["go"]["z"] == 1, step
    assert not _held(env, step, 6), (step[1]["go"], _held(env, step, 6))


def test_a_dig_is_from_the_tile_beside_it_from_the_feet_to_the_head_on_a_slope():
    from nexel_agent.rl.plan import Plan
    plan = Plan([(1, 0, -1, "dig")], [(0, 0, 0)], [])
    assert not plan.reaches((0, 0, 0), (1, 0, -1, "dig"), rise=-5)    # (5 layers under it: not from there)
    assert plan.reaches((0, 0, 0), (1, 0, -1, "dig"), rise=-1)        # (a layer under: its feet to its head)
