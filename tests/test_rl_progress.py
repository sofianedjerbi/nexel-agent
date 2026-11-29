"""The progress shaping (rl/progress.py): a long recipe chain pays as it goes, and over a goal its discounted sum is
nothing (Ng et al.: F = gamma x the new potential less the old, so the sum telescopes) - a goal that ends undone pays
back all it paid, what was dropped is paid back at once, and holding it half done pays nothing."""

from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.goals import Goal
from nexel_agent.rl.progress import GAMMA, UNIT, left


def goals_with(item):
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.a.inventory.clear()
    g = env.goals
    g.goal = Goal("craft", item, None, env.sim.tick, 0, until=env.sim.tick + 10 ** 6)
    g.phi = 0.0
    return env, g


def test_steps_left_read_from_the_recipes():
    assert left("axe", {}, lambda s: False) > left("axe", {"wood": 6}, lambda s: False) > left("axe", {"wood": 2, "stone": 2, "fiber": 1}, lambda s: True) == 1


def test_progress_pays_as_it_goes_and_a_loss_is_paid_back():
    env, g = goals_with("axe")
    assert g.step([], {}, None) == 0                          # (set: nothing made yet)
    env.a.inventory["wood"] = 2
    gain = g.step([], {}, None)
    assert gain > 0
    env.a.inventory["wood"] = 0
    assert abs(gain + GAMMA * g.step([], {}, None)) < 1e-9    # (dropped: paid back, a step later)


def test_a_goal_that_ends_undone_sums_to_nothing():
    env, g = goals_with("axe")
    total, t = g.step([], {}, None), 1
    for k in ("wood", "stone"):
        env.a.inventory[k] = 2
        total, t = total + GAMMA ** t * g.step([], {}, None), t + 1
    assert total >= 2 * UNIT * GAMMA ** t
    g.goal.until = env.sim.tick                               # (time is up: another goal)
    total += GAMMA ** t * g.step([], {}, None)
    assert abs(total) < 1e-9


def test_holding_a_goal_half_done_pays_nothing():
    env, g = goals_with("axe")
    total, t = g.step([], {}, None), 1
    env.a.inventory["wood"] = 2
    for _ in range(500):                                      # (half way, and it stays there)
        total, t = total + GAMMA ** t * g.step([], {}, None), t + 1
    g.goal.until = env.sim.tick
    total += GAMMA ** t * g.step([], {}, None)
    assert abs(total) < 1e-9                                  # (undiscounted F paid (1 - gamma) x phi a step for it)


def test_a_long_recipe_gets_the_time_it_takes():
    from nexel_agent.rl.goals import STEP_S, TIMEOUT
    env, g = goals_with("axe")
    g.rng.choice = lambda pool: "craft" if "craft" in pool else "axe"
    g.draw()
    assert (g.goal.kind, g.goal.item) == ("craft", "axe")
    assert g.goal.until - g.goal.set_at == TIMEOUT + STEP_S * int(left("axe", {}, lambda s: False))


def test_a_deeper_first_craft_pays_more():
    from nexel_agent.rl.achieve import DEEP
    assert DEEP["plank"] == 1.0 < DEEP["workbench"] < DEEP["axe"] <= 4.0
