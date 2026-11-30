"""The home's land level (rl/build.py home_level, rl/site.py _land) on a stone-roofed plan (#213)."""

from nexel_agent.rl.core import SimEnv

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
    env.obs = sim.observe(a)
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
    env.obs = env.sim.observe(env.a)
    assert not flat(env.obs, hx, hy, plan)


def test_its_stone_roof_laid_is_not_read_as_its_land():
    from nexel_agent.rl.build import home_level
    from nexel_agent.rl.site import flat
    env, plan = _site(6, 6)
    sim, a = env.sim, env.a
    hx, hy = env.social.home
    for dx, dy, dz, p in plan.cells:                    # (its stone roof, laid: land up there, the heights show its top)
        if p == "stone_block":
            sim.placed.put(hx + dx, hy + dy, 6 + dz, p)
            sim.set_cell(hx + dx, hy + dy, 6 + dz, True, by=a, cause="place")
    env.obs = sim.observe(a)
    assert home_level(env.obs, env.social, plan) == 6 and flat(env.obs, hx, hy, plan)
