"""What its chest holds, told to the planner (#159): the game's store and take answer with the chest's contents
(nexel-worlds sim/items.py: {"chest": items}); kept, and said in its home's line of facts."""

from test_rl_project import HOUSE, run

from nexel_agent.rl import home
from nexel_agent.rl.actions import built
from nexel_agent.rl.project import BUILD


def _store(env, item, keep):
    env.social.store = (item, keep)
    for _ in range(200):
        if built(env.obs, env.social) is None:
            break
        env.step(BUILD)
    env.social.store = None


def _kept(env):
    hx, hy = env.social.home
    X, Y = next((hx + dx, hy + dy) for dx, dy, _, p in env.social.plan.cells if p == "chest")
    return dict(env.sim.world.meta.get((X, Y), {}).get("items", {}))


def _told(env):
    return home.told(env.obs, r=home.reading(env.obs, env.social.home, env.social))


def test_the_planner_is_told_what_its_chest_holds_as_the_game_answered():
    env, left, n = run(HOUSE, 306, 3000, pack={"wood": 120, "stone": 60, "fiber": 30, "berries": 30})
    assert not left, (n, left[:4])
    assert "chest" not in _told(env)                                  # (nothing stored yet: nothing known of it)
    _store(env, "wood", 16)
    _store(env, "berries", 10)
    kept = _kept(env)
    assert set(kept) == {"wood", "berries"}, kept
    assert env.social.chest == kept, (env.social.chest, kept)
    line = _told(env)
    assert f"Your chest holds {kept['berries']} berries, {kept['wood']} wood." in line \
        or f"Your chest holds {kept['wood']} wood, {kept['berries']} berries." in line, line
    env.social.achieved("take", {"x": 0, "y": 0}, True, env.sim.tick, 99, chest={})    # (all taken back out)
    assert _told(env).endswith(" Your chest is empty."), _told(env)
