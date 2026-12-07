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
    """Standing at the stand's x, y is not standing at the stand (#297, live 12-05: digs refused out_of_range from a
    stand 5 layers under the cell, a body on a slope): the walk names the height, and the body is there only at it."""
    env, plan = _site(6, 6)
    stand = _ring(env)[1]["go"]
    env.a.x, env.a.y = stand["x"], stand["y"]                 # (at the stand's x, y, on the floor 3 layers under it)
    step = _ring(env, z=3)
    assert step[0] == "ring" and step[1].get("go") == stand, step
    assert "go" not in _ring(env, z=6)[1]


def _slope_site():
    """One piece at (1, 0); its stand on the land at (3, 2); a spare tile nearer it, (1, -2), 6 layers down a slope."""
    from nexel_agent.rl.plan import of_pieces
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    sim, a = env.sim, env.a
    plan = of_pieces([(1, 0, "plank")], stands=[(3, 2)], spare=[(1, -2)])
    hx, hy = a.x - 3, a.y - 2                                  # (the body is on the stand)
    for dx in range(-3, 8):
        for dy in range(-3, 10):
            sim.set_tile(hx + dx, hy + dy, ground="grass", block="none", level=6)
    sim.set_tile(hx + 1, hy - 2, ground="grass", block="none", level=0)
    a.z = 6
    env.social.home, env.social.plan = (hx, hy), plan
    env.obs = look(sim, a)
    return env, (hx + 1, hy - 2)


def test_build_lays_only_from_a_stand_the_game_says_reaches_it_on_a_slope():
    """The nearer stand is on a slope 6 layers under the home's land (live 12-05, #297: body at level 6 at (-124,-9), dig
    z=11): the plan counted it at the home's level and walked there; the piece was out of reach, refused out_of_range."""
    from nexel_worlds.sim.bodies import in_reach
    env, slope = _slope_site()
    step = _ring(env)
    go = step[1].get("go") or {"x": env.a.x, "y": env.a.y}
    real = env.sim.world.level(go["x"], go["y"])
    assert step[0] == "ring" and step[1]["pieces"] == [(env.social.home[0] + 1, env.social.home[1], "plank")], step
    assert go.get("z", real) == real, step
    assert in_reach(env.social.home[0] + 1 - go["x"], env.social.home[1] - go["y"], 6 - real, 3), (step, real)


def test_a_dig_is_from_the_tile_beside_it_from_the_feet_to_the_head_on_a_slope():
    from nexel_agent.rl.plan import Plan
    plan = Plan([(1, 0, -1, "dig")], [(0, 0, 0)], [])
    cell = (1, 0, 4, "dig")                                 # (a cell inside the land, 4 over the home's land)
    assert plan.reaches((0, 0, 0), cell, rise=3, inside=True)     # (stand 3 up: its feet to its head, 3..5)
    assert not plan.reaches((0, 0, 0), cell, rise=0, inside=True)  # (rise 0: in reach as the crow flies, not dug from there)
    assert plan.reaches((0, 0, 0), cell, rise=0)                  # (not inside - the land's own top: in reach)


def test_the_pieces_laid_from_one_slope_stand_are_each_in_the_games_reach():
    """The stand's rise counts for every piece of its pick, not only for the one that chose it (#297): from a stand 4
    layers down, the piece 2 tiles off is in reach, the one 3 tiles off is not (as it is at the home's level)."""
    from nexel_agent.rl.actions import GROUND_CH
    from nexel_agent.rl.build import _run
    from nexel_agent.rl.plan import of_pieces
    from nexel_agent.rl.site import cell_inside, stand_rise
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    sim, a = env.sim, env.a
    plan = of_pieces([(3, 0, "plank"), (3, -1, "plank")], stands=[(3, 2)], spare=[])
    hx, hy = a.x - 3, a.y - 2
    for dx in range(-3, 8):
        for dy in range(-3, 10):
            sim.set_tile(hx + dx, hy + dy, ground="grass", block="none", level=6)
    sim.set_tile(hx + 3, hy + 2, ground="grass", block="none", level=2)
    obs = look(sim, a)
    rise, inside = stand_rise(obs, hx, hy, plan, 6, 6), cell_inside(obs, hx, hy, plan, 6, 6)
    assert rise((3, 2, 0)) == -4
    run = _run(obs, hx, hy, GROUND_CH, {"plank": 9}, plan, (3, 2, 0), lambda c: False, 6, rise=rise, inside=inside)
    assert [p[:2] for p in run] == [(hx + 3, hy)], run
    assert len(_run(obs, hx, hy, GROUND_CH, {"plank": 9}, plan, (3, 2, 0), lambda c: False, 6)) == 2    # (counted at the home's level)


def _pit_site():
    """A plan with a stand and a ground tile of its clear or rim lowered by one layer, in the stand's reach: a pit."""
    from nexel_agent.rl.plan import of_pieces
    from nexel_agent.rl.site import _pit
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    sim, a = env.sim, env.a
    plan = of_pieces([(1, 0, "plank")], stands=[(3, 2)], spare=[])
    hx, hy = a.x - 3, a.y - 2
    for dx in range(-3, 8):
        for dy in range(-3, 10):
            sim.set_tile(hx + dx, hy + dy, ground="grass", block="none", level=6)
    t = (2, 2)
    sim.set_tile(hx + t[0], hy + t[1], ground="grass", block="none", level=5)
    return env, plan, hx, hy, (hx + t[0], hy + t[1]), _pit


def test_a_pit_over_a_cave_is_not_filled_with_earth_the_game_puts_earth_on_open_ground_only():
    """#326, live 12-07: `place dirt` at a tile over a cave, refused bad_target (raise_land: not open ground), asked 1829
    times. The view's roofs mark the tile; it is no pit to fill."""
    env, plan, hx, hy, tile, _pit = _pit_site()
    obs = look(env.sim, env.a)
    assert _pit(obs, hx, hy, plan, 6) is not None and _pit(obs, hx, hy, plan, 6)[0] == tile
    me = obs["self"]
    from nexel_agent.rl.site import VIEW_R
    gx, gy = tile[0] - me["x"] + VIEW_R, tile[1] - me["y"] + VIEW_R
    rows = [list("0" * (2 * VIEW_R + 1)) for _ in range(2 * VIEW_R + 1)]
    rows[gy][gx] = "1"
    obs = {**obs, "roofs": ["".join(r) for r in rows]}
    assert _pit(obs, hx, hy, plan, 6) is None, _pit(obs, hx, hy, plan, 6)


def test_a_pit_tile_the_game_refused_earth_on_is_filled_no_more():
    """#326: the refusal the game gave (social.refused, REFUSED tries) holds: the build goes on with what still goes."""
    from nexel_agent.rl.social import REFUSED, refused
    env, plan, hx, hy, tile, _pit = _pit_site()
    obs = look(env.sim, env.a)
    social = env.social
    skip = lambda t: refused(social, t[0], t[1], None, 0)         # noqa: E731
    assert _pit(obs, hx, hy, plan, 6, skip) is not None
    for _ in range(REFUSED):
        social.achieved("place", {"item": "dirt", "x": tile[0], "y": tile[1]}, False, 1, 99, why="earth goes on open ground", code="bad_target")
    assert refused(social, tile[0], tile[1], None, 0)
    assert _pit(obs, hx, hy, plan, 6, skip) is None
