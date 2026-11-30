"""What is made over time (nexel-worlds#547, #178): an ingot is no recipe; the craft skill smelts it, its ore and
something to burn stored in a furnace it makes and sets down, the ingot taken out once made (rl/works.py)."""

from types import SimpleNamespace

from nexel_worlds.works import WORKS

from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.goals import Goal, judge
from nexel_agent.rl.project import PURSUE
from nexel_agent.rl.works import MAKES, WORKED


def test_a_work_is_made_as_the_game_says_from_its_own_table():
    for kind, table in WORKS.items():
        for k, w in table.items():
            if w.out in WORKED:
                assert MAKES[w.out].inputs == {k: w.n} and MAKES[w.out].station == kind, (w.out, MAKES[w.out])
    assert "iron_ingot" in WORKED and MAKES["furnace"].inputs == {"stone": 8}


def test_from_ore_coal_and_stone_an_iron_ingot_is_smelted_in_a_furnace_it_makes():
    env = SimEnv(ep_ticks=10 ** 7, roam=0, rivals=0)
    env.reset(5)
    env.folk = []
    a = env.a
    a.inventory.clear()
    a.inventory.update({"iron_ore": 1, "coal": 1, "stone": 8, "wood": 4})
    env.obs = env.sim.observe(a)
    g = Goal("craft", "iron_ingot", None, env.obs["tick"], 0)
    g.look = True
    env.goals = SimpleNamespace(goal=g, step=lambda *x: 0, draw=lambda *x, **k: None, counts={})
    tools = []
    for _ in range(120):
        env.step(PURSUE)
        tools.append(env.running[0][0] if env.running else None)
        if a.inventory.get("iron_ingot"):
            break
    assert a.inventory.get("iron_ingot") == 1, (dict(a.inventory), tools[-12:], env.social.__dict__.get("works"))
    assert "coal" not in a.inventory and "iron_ore" not in a.inventory and "furnace" not in a.inventory, dict(a.inventory)
    assert {"store", "take"} <= set(tools) and "craft" in tools, tools


def test_a_craft_goal_of_a_work_is_done_once_what_it_made_is_taken_out():
    g = Goal("craft", "iron_ingot", None, 0, 0)
    stored = [("store", {"item": "iron_ore"}, {"ok": True})]
    took = [("take", {"x": 0, "y": 0}, {"ok": True, "took": {"iron_ingot": 1}})]
    count = lambda k: 0                                        # noqa: E731
    assert not judge(g, 1, count, stored, {}, 99.0, None) and judge(g, 2, count, took, {}, 99.0, None)
