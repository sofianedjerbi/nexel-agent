"""Its chest at home (#135, wave 1): its home laid and its bed lain in, what it carries past a working stack goes in
its chest (the showcase: killed, Rook lost the 383 stone blocks on its back); a build that lacks something takes it
back out before going off to gather."""

from test_rl_project import HOUSE, run

from nexel_agent.rl.chest import KEEP


def _chest(env):
    hx, hy = env.social.home
    X, Y = next((hx + dx, hy + dy) for dx, dy, _, p in env.social.plan.cells if p == "chest")
    return X, Y, env.sim.world.meta.get((X, Y), {}).get("items", {})


def test_its_home_laid_it_stores_what_it_carries_past_a_working_stack():
    env, left, n = run(HOUSE, 306, 3000, pack={"wood": 120, "stone": 60, "fiber": 30, "berries": 30})
    assert not left, (n, left[:4])
    X, Y, kept = _chest(env)
    inv = env.a.inventory
    assert kept and all(inv.get(k, 0) == KEEP for k in kept), (kept, dict(inv))
    assert inv.get("berries") == 30 and "berries" not in kept       # (food stays in the pack)
    assert env.social.stored and env.a.spawn and tuple(env.a.spawn[:2]) != (X, Y)   # (and its bed, lain in)


def test_a_build_lacking_something_takes_it_back_out_of_its_chest_first():
    env, left, n = run(HOUSE, 306, 3000, pack={"wood": 200, "stone": 60, "fiber": 30})
    X, Y, kept = _chest(env)
    assert kept.get("wood")
    from nexel_agent.rl.project import BUILD, Project
    hx, hy = env.social.home
    wx, wy = next((hx + dx, hy + dy) for dx, dy, dz, p in env.social.plan.cells if p == "wall" and dz == 1)
    from nexel_agent.rl.build import home_level, plan_of
    lv = home_level(env.obs, env.social, plan_of(env.social))           # (its land: the inside's level reads its roof)
    for z in (lv + 1, lv + 2):                                          # (a wall of its home knocked down: its two
        env.sim.set_block(wx, wy, z, None, cause="dig")                 # blocks, heard - walls are blocks, #141)
    env.a.inventory.pop("plank", None)
    env.a.inventory.pop("stone_block", None)
    env.a.inventory["wood"] = 0                                         # (and nothing left to make one of on its back)
    env.obs = env.sim.observe(env.a)
    env.social.see(env.obs)                                             # (the look, as the env takes each: it hears it)
    p, picks = Project(), []
    for _ in range(400):
        a = p.act(env.obs, env.social, bool(env.encoded()["mask"][BUILD]))
        if a is None:
            break
        picks.append(a[0])
        env.goals.goal = a[1]
        env.step(a[0])
    _, _, now = _chest(env)
    assert all(env.sim.put_at(wx, wy, z) for z in (lv + 1, lv + 2)), [env.sim.floors.get(wx, wy, z) for z in (lv + 1, lv + 2)]   # (laid again,
    assert set(picks) == {BUILD} and len(picks) < 20, picks            # from the chest: never off to gather wood)
    assert 0 < now.get("wood", 0) < kept["wood"] and env.a.inventory["wood"] == KEEP   # (and the rest put back)
