"""What is made over time (nexel-worlds#547, #178): an ingot is no recipe; the craft skill smelts it, its ore and
something to burn stored in a furnace it makes and sets down, the ingot taken out once made (rl/works.py)."""

from types import SimpleNamespace

from nexel_worlds.works import FUEL, WORKS

from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.encode import to_command
from nexel_agent.rl.facts import needs
from nexel_agent.rl.goals import Goal, judge
from nexel_agent.rl.project import PURSUE
from nexel_agent.rl.works import MAKES, WORKED
from nexel_agent.rl.stream import look
from rl_kit import finish


def _env(pack, seed=5):
    env = SimEnv(ep_ticks=10 ** 7, roam=0, rivals=0)
    env.reset(seed)
    env.folk = []
    env.a.inventory.clear()
    env.a.inventory.update(pack)
    env.obs = env.look()
    g = Goal("craft", "iron_ingot", None, env.obs["tick"], 0)
    g.look = True
    env.goals = SimpleNamespace(goal=g, step=lambda *x: 0, draw=lambda *x, **k: None, counts={})
    return env


def _smelt(env, n=120):
    """The skill on its goal until the ingot is in the pack: the tools it sent."""
    tools = []
    for _ in range(n):
        tools.append(to_command(PURSUE, env.obs, env.facing, env.social, env.goals.goal))
        env.step(PURSUE)
        if env.a.inventory.get("iron_ingot"):
            break
    return tools


def _furnace(env, mine=True, holds=None):
    """A furnace beside it: set down by itself with the game's place (its own), or there already (another's)."""
    sim, a = env.sim, env.a
    x, y = a.x + 1, a.y
    sim.set_tile(x, y, block="none")
    if mine:
        a.inventory["furnace"] = 1
        act = sim.submit(a, "place", {"x": x, "y": y, "item": "furnace"})
        finish(sim, act)
        assert act.result.get("ok"), act.result
    else:
        sim.set_tile(x, y, block="furnace")
    if holds:
        sim.world.set_meta(x, y, {"in": dict(holds)})
    env.obs = look(sim, a)
    env.social.see(env.obs)
    return x, y


def test_a_work_is_made_as_the_game_says_from_its_own_table():
    for kind, table in WORKS.items():
        for k, w in table.items():
            if w.out in WORKED:
                assert MAKES[w.out].inputs == {k: w.n} and MAKES[w.out].station == kind, (w.out, MAKES[w.out])
    assert "iron_ingot" in WORKED and MAKES["furnace"].inputs == {"stone": 8}


def test_from_ore_coal_and_stone_an_iron_ingot_is_smelted_in_a_furnace_it_makes():
    env = _env({"iron_ore": 1, "coal": 1, "stone": 8, "wood": 4})
    tools = [t and t[0] for t in _smelt(env)]
    inv = env.a.inventory
    assert inv.get("iron_ingot") == 1, (dict(inv), tools[-12:], env.social.__dict__.get("works"))
    assert "coal" not in inv and "iron_ore" not in inv and "furnace" not in inv, dict(inv)
    assert {"store", "take"} <= set(tools) and "craft" in tools, tools


def test_one_ingot_takes_one_works_ore_and_one_piece_to_burn_the_rest_stays_in_the_pack():
    """5 ore and 2 coal for one ingot: one ore and one coal go in; nothing is left working where nobody comes back."""
    env = _env({"iron_ore": 5, "coal": 2})
    x, y = _furnace(env)
    tools = _smelt(env)
    inv, left = env.a.inventory, env.sim.world.meta.get((x, y), {})
    assert inv.get("iron_ingot") == 1 and inv.get("iron_ore") == 4 and inv.get("coal") == 1, (dict(inv), tools)
    assert not left.get("in") and not left.get("fuel"), left


def test_with_nothing_to_burn_it_takes_no_step_and_the_planner_is_told():
    """No fuel in the pack and none in the furnace: no step (not off mining coal, trees in view or not); what to
    burn is the planner's, told as a fact."""
    env = _env({"iron_ore": 1})
    _furnace(env)
    assert to_command(PURSUE, env.obs, env.facing, env.social, env.goals.goal) is None
    told = needs("iron_ingot", env.obs, social=env.social)
    assert f"nothing to burn: {' or '.join(FUEL)}" in told and "you can make it now" not in told, told
    env.a.inventory["wood"] = 1
    env.obs = env.look()
    assert needs("iron_ingot", env.obs, social=env.social).endswith("you can make it now")


def test_with_nothing_to_burn_it_still_goes_for_the_ore():
    """The fuel is the planner's call only once the ore is got: checked before it, the skill stopped the mining too
    (the copper helmet 12 -> 9 of 20, #194). No fuel, no ore: the skill gets the ore, then gives no step."""
    env = _env({"pickaxe": 1})
    _furnace(env)
    for _ in range(300):
        if to_command(PURSUE, env.obs, env.facing, env.social, env.goals.goal) is None:
            break
        env.step(PURSUE)
    else:
        raise AssertionError(f"still stepping after 300: {dict(env.a.inventory)}")
    assert env.a.inventory.get("iron_ore", 0) >= 1 and not env.a.inventory.get("iron_ingot"), dict(env.a.inventory)


def test_a_thing_made_of_a_worked_input_tells_the_planner_nothing_is_there_to_burn():
    """The helmet's ingots are smelted: with the ore and nothing to burn, the planner is told so one level up (#194)."""
    env = _env({"pickaxe": 1, "copper_ore": 3})
    _furnace(env)
    told = needs("copper_helmet", env.obs, social=env.social)
    assert f"nothing to burn: {' or '.join(FUEL)}" in told, told
    env.a.inventory["coal"] = 1
    env.obs = env.look()
    assert "nothing to burn" not in needs("copper_helmet", env.obs, social=env.social)


def test_its_own_furnace_holding_another_ore_is_emptied_first_anothers_is_left():
    env = _env({"iron_ore": 1, "coal": 1})
    _furnace(env, holds={"copper_ore": 2})
    tools = _smelt(env)
    inv = env.a.inventory
    assert inv.get("iron_ingot") == 1 and inv.get("copper_ore") == 2, (dict(inv), tools[:6])
    x, y = env.a.x + 1, env.a.y                               # (looked into first: never heard of; then emptied)
    assert tools[:2] == [("take", {"x": x, "y": y, "list": True}), ("take", {"x": x, "y": y, "item": "copper_ore", "n": 2})], tools[:3]
    other = _env({"iron_ore": 1, "coal": 1})
    _furnace(other, mine=False, holds={"copper_ore": 2})
    other.social.see(other.obs)
    other.step(PURSUE)                                        # (looked into: the game says what it holds)
    assert to_command(PURSUE, other.obs, other.facing, other.social, other.goals.goal) is None
    assert "holds 2 copper ore: take it out first" in needs("iron_ingot", other.obs, social=other.social)


def test_a_craft_goal_of_a_work_is_done_once_what_it_made_is_taken_out():
    g = Goal("craft", "iron_ingot", None, 0, 0)
    stored = [("store", {"item": "iron_ore"}, {"ok": True})]
    took = [("take", {"x": 0, "y": 0}, {"ok": True, "took": {"iron_ingot": 1}})]
    count = lambda k: 0                                        # noqa: E731
    assert not judge(g, 1, count, stored, {}, 99.0, None) and judge(g, 2, count, took, {}, 99.0, None)


def _cook(env, item, n=160):
    """The skill on a craft of `item` until it is in the pack: the tools it sent."""
    env.goals.goal = g = Goal("craft", item, None, env.obs["tick"], 0)
    g.look = True
    tools = []
    for _ in range(n):
        tools.append(to_command(PURSUE, env.obs, env.facing, env.social, env.goals.goal))
        env.step(PURSUE)
        if env.a.inventory.get(item):
            break
    return tools


def test_meat_is_cooked_in_a_campfire_it_makes_from_wood_and_stone():
    """#194: cooking goes through the smelt's code (a work whose station is a campfire, rl/works.py), with no test of
    its own. From meat, wood and stone: the campfire made and set down, the meat and a wood put in, the meat taken out
    cooked; the campfire stays where it stands (a work's station is laid, not carried)."""
    env = _env({"meat": 1, "wood": 5, "stone": 2})
    tools = [t and t[0] for t in _cook(env, "cooked_meat")]
    inv = env.a.inventory
    assert inv.get("cooked_meat") == 1, (dict(inv), tools[-12:], env.social.__dict__.get("works"))
    assert "meat" not in inv and "campfire" not in inv and "stone" not in inv and inv.get("wood") == 5 - 3 - 1, dict(inv)
    assert {"store", "take"} <= set(tools) and "craft" in tools, tools


def test_bread_is_baked_in_a_campfire_there_already_one_piece_burnt():
    """Three wheat and two wood, a campfire beside it (another's): the wheat and one wood go in, the bread comes out,
    the other wood stays in the pack."""
    env = _env({"wheat": 3, "wood": 2})
    sim, a = env.sim, env.a
    sim.set_tile(a.x + 1, a.y, block="campfire")
    env.obs = look(sim, a)
    env.social.see(env.obs)
    tools = _cook(env, "bread")
    inv = env.a.inventory
    assert inv.get("bread") == 1 and "wheat" not in inv and inv.get("wood") == 1, (dict(inv), tools[-12:])
