"""Its things, gone back for (#135, wave 1): killed, it drops all it carried where it fell; it wakes elsewhere, the
planner is told where they lie and what, and with its goal fetch the build verb walks back and takes the pile up (the
showcase: killed by a mossback, Rook never went back for its pack). Not unasked, never forgotten for distance (#150)."""

from nexel_agent.rl.actions import ACTIONS
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.stream import look

BUILD = next(k for k, a in enumerate(ACTIONS) if a[0] == "build")


def test_killed_it_goes_back_where_it_fell_and_takes_its_things_up():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(306)
    env.folk = []
    a = env.a
    a.inventory.clear()
    a.inventory.update({"stone_block": 40, "wood": 12, "axe": 1})
    env.obs = look(env.sim, a)
    env.social.see(env.obs)
    fell = (a.x, a.y)
    env.sim.kill_agent(a, "bitten", None)
    a.x, a.y = fell[0] + 9, fell[1] + 4                  # (woken a walk away: as at a bed, or the world's spawn)
    env.obs = look(env.sim, a)
    env.social.see(env.obs)
    assert env.social.pile == fell and not a.inventory.get("stone_block")
    assert env.social.pile_items == {"stone_block": 40, "wood": 12, "axe": 1}
    import nexel_agent.rl.build as build
    from nexel_agent.rl.actions import GROUND_CH, STEP, tool_for
    asked, real = [], build.to_pile
    build.to_pile = lambda *x, **k: asked.append(1) or real(*x, **k)
    try:
        build.next_step(env.obs, env.social, ground_ch=GROUND_CH, tool_for=tool_for, dirs=STEP)
    finally:
        build.to_pile = real
    assert asked == []                                       # (not the planner's goal: its pile is not gone for)
    env.social.fetch = True                                  # (the planner's goal: back for its things)
    for _ in range(60):
        if not env.encoded()["mask"][BUILD] or env.social.pile is None:
            break
        env.step(BUILD)
    assert env.social.pile is None and a.inventory.get("stone_block") == 40 and a.inventory.get("axe") == 1, \
        (env.social.pile, (a.x, a.y), dict(a.inventory))
    assert env.social.pile_end == "you took your things back up"


def test_its_pile_is_what_the_game_says_fell_worn_armour_and_a_last_pickup_too():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(306)
    env.folk = []
    a = env.a
    a.inventory.clear()
    a.inventory.update({"wood": 12})
    a.worn = {"top": "iron_chestplate"}                      # (worn, not in the pack: it falls with the rest)
    env.obs = look(env.sim, a)
    env.social.see(env.obs)
    a.add("stone_block", 5)                                  # (taken up after the last look, before the blow)
    fell = (a.x, a.y)
    env.sim.kill_agent(a, "bitten", None)
    a.x, a.y = fell[0] + 9, fell[1] + 4
    env.obs = look(env.sim, a)
    env.social.see(env.obs)
    assert env.social.pile == fell
    assert env.social.pile_items == {"wood": 12, "iron_chestplate": 1, "stone_block": 5}, env.social.pile_items


def test_the_planner_is_told_where_its_things_lie_till_they_are_taken_up():
    from types import SimpleNamespace

    from nexel_agent.rl.pile import told
    obs = {"self": {"x": 0, "y": 0}}
    assert told(obs, SimpleNamespace(pile=None)) is None
    line = told(obs, SimpleNamespace(pile=(30, 0)))
    assert "Your things lie where you fell" in line and "30 tiles E" in line and "goal fetch" in line, line
    far = told(obs, SimpleNamespace(pile=(900, 0), pile_items={"wood": 12, "axe": 1}))
    assert "900 tiles E" in far and "12 wood" in far, far                # (far: still told, never let go for distance)


def test_taken_without_fetch_it_is_told_and_a_death_with_empty_pockets_keeps_the_real_pile():
    from types import SimpleNamespace

    from nexel_agent.rl.pile import seen
    s = SimpleNamespace(deaths=None, at=None, carried={}, pile=None)
    me = {"x": 0, "y": 0, "deaths": 0, "inventory": {"wood": 12, "axe": 1}}
    seen(s, {"self": me})
    seen(s, {"self": {**me, "x": 3, "deaths": 1, "inventory": {}}})          # (killed at (0, 0): its pile there)
    assert s.pile == (0, 0) and s.pile_items == {"wood": 12, "axe": 1}
    seen(s, {"self": {**me, "x": 9, "deaths": 2, "inventory": {}}})          # (killed again, nothing on it: kept)
    assert s.pile == (0, 0) and s.pile_items == {"wood": 12, "axe": 1}
    grid = ["." * 21] * 21                                                    # (its tile in view, nothing lying there,
    seen(s, {"self": {**me, "x": 1, "deaths": 2, "inventory": {"wood": 12, "axe": 1}}, "grid": grid, "items": []})
    assert s.pile is None and s.pile_end == "you took your things back up"   # all back in its pack: no fetch needed)


def test_past_the_piles_the_game_lists_its_own_is_not_read_as_gone():
    from nexel_agent.rl.pile import SHOWN, gone
    grid = ["." * 21] * 21
    near = [{"dx": 1, "dy": 0, "items": {"dirt": 1}}] * SHOWN                 # (as many as the game lists, all nearer)
    assert not gone({"self": {"x": 0, "y": 0}, "grid": grid, "items": near}, (5, 0))
    assert gone({"self": {"x": 0, "y": 0}, "grid": grid, "items": near[:3]}, (5, 0))
