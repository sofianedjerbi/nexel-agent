"""Its chest at home (#135, wave 1): what the planner says to store goes in its chest (the showcase: killed, Rook lost
the 383 stone blocks on its back); nothing is stored unasked (#150); a build that lacks something takes it back out
before going off to gather."""

from test_rl_project import HOUSE, run

from nexel_agent.rl.actions import built
from nexel_agent.rl.project import BUILD
from nexel_agent.rl.stream import look


def _store(env, item, keep):
    """The planner's goal store: the build verb stores it, till done."""
    env.social.store = (item, keep)
    for _ in range(200):
        if built(env.obs, env.social) is None:
            break
        env.step(BUILD)


def _chest(env):
    hx, hy = env.social.home
    X, Y = next((hx + dx, hy + dy) for dx, dy, _, p in env.social.plan.cells if p == "chest")
    return X, Y, env.sim.world.meta.get((X, Y), {}).get("items", {})


def test_nothing_is_stored_unasked_and_what_the_planner_says_is():
    env, left, n = run(HOUSE, 306, 3000, pack={"wood": 120, "stone": 60, "fiber": 30, "berries": 30})
    assert not left, (n, left[:4])
    X, Y, kept = _chest(env)
    assert not kept and env.a.inventory["wood"] > 16                 # (home laid: nothing stored by itself)
    _store(env, "wood", 16)
    X, Y, kept = _chest(env)
    assert kept.get("wood") and env.a.inventory["wood"] == 16 and set(kept) == {"wood"}, (kept, dict(env.a.inventory))
    assert env.social.put == kept["wood"]                            # (what the game took, as the planner is told)
    assert env.a.inventory.get("berries") == 30 and env.social.stored


def test_a_build_lacking_something_takes_it_back_out_of_its_chest_first():
    env, left, n = run(HOUSE, 306, 3000, pack={"wood": 200, "stone": 60, "fiber": 30})
    _store(env, "wood", 16)
    env.social.store = None                                             # (stored: the planner's goal done)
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
    env.obs = env.look()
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
    assert not now and not env.social.stored and env.a.inventory["wood"] > 0   # (all taken out; not put back unasked)
