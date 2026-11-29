"""Mining (#131): coal out of the land's stone, by the gather skill alone - a stairway down into the stone, a tunnel
on till coal shows in its walls, the coal beside it dug, the seen one tunnelled to (rl/mine.py)."""

from types import SimpleNamespace

import pytest

from nexel_agent.rl.actions import ACTIONS, pursued
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.goals import Goal
from nexel_agent.rl.mine import pick_for

PURSUE = next(k for k, a in enumerate(ACTIONS) if a[0] == "pursue")


def _mine(seed, n, pack):
    env = SimEnv(ep_ticks=10 ** 7, roam=0, rivals=0)
    env.reset(seed)
    env.folk = []
    env.goals = SimpleNamespace(goal=None, step=lambda *a: 0, draw=lambda *a, **k: None, counts={})
    a = env.a
    a.inventory.clear()
    a.inventory.update(pack)
    env.obs = env.sim.observe(a)
    for i in range(n):
        g = Goal("gather", "coal", None, env.obs.get("tick", 0), a.inventory.get("coal", 0))
        g.look = True
        env.goals.goal = g
        if pursued(env.obs, g, env.social) is None:
            break
        env.step(PURSUE)
        if a.inventory.get("coal", 0) >= 4:
            break
    return env, i


@pytest.mark.parametrize("seed", [306, 703, 102])
def test_with_a_pickaxe_it_digs_down_and_tunnels_till_it_has_coal(seed):
    env, n = _mine(seed, 1500, {"wood_pickaxe": 1})
    assert env.a.inventory.get("coal", 0) >= 4, (seed, n, env.sim.height(env.a), dict(env.a.inventory))
    assert env.sim.height(env.a) < 0                               # (out of the stone: under the land)


def test_without_a_pickaxe_it_makes_one_first():
    env, n = _mine(703, 1500, {"wood": 6, "fiber": 2})
    assert pick_for(env.a.inventory, "coal") and env.a.inventory.get("coal", 0) >= 4, (n, dict(env.a.inventory))


@pytest.mark.parametrize("seed", [306, 7])
def test_its_coal_got_it_climbs_back_up_its_own_stairway_to_its_home(seed):
    """Down its mine and after anything else - the walk home - it goes back up its own stairway first (the game's walk
    finds its way up the steps, 64 tiles at the most: seed 7's tunnel ran 82 tiles, walked a stretch at a time)."""
    from nexel_agent.rl.project import BUILD
    env, n = _mine(seed, 1500, {"wood_pickaxe": 1})
    a, social = env.a, env.social
    top, (fx, fy) = social.mine_top, social.mine_from
    assert env.sim.height(a) < top and a.inventory.get("coal", 0) >= 4
    social.home = (fx + 3, fy + 3)                         # (its home on the land, by where it began digging)
    for _ in range(400):                                   # (a walk, or steps cut up: 4 actions a layer)
        if env.sim.height(a) >= top or not env.encoded()["mask"][BUILD]:
            break
        env.step(BUILD)
    assert env.sim.height(a) >= top, (seed, (a.x, a.y, env.sim.height(a)), (fx, fy, top))


def test_the_planners_gather_mines_where_it_stands_the_builds_by_its_home():
    """#150 item 6: a mine was always begun near home. Where to dig is the planner's: its own gather mines where it
    stands (told how far home is); the build's own gathering (rl/project.py, look 'build') still mines by its home."""
    from nexel_agent.rl.actions import GROUND_CH, STEP, tool_for
    from nexel_agent.rl.mine import told
    from nexel_agent.rl.pursue import gather
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.a.inventory.clear()
    env.a.inventory["pickaxe"] = 1
    env.obs = env.sim.observe(env.a)
    s = env.social
    s.home = (env.a.x + 60, env.a.y)                                # (home 60 tiles east)
    for_build = gather(env.obs, "coal", GROUND_CH, tool_for, STEP, look="build", social=s)
    own = gather(env.obs, "coal", GROUND_CH, tool_for, STEP, look=True, social=s)          # (begins its mine here)
    assert own and own[0] == "dig", own                              # (its own goal: dug here)
    assert for_build and for_build[0] in ("move_to", "step") and (for_build[1].get("x", env.a.x) >= env.a.x), for_build
    line = told(env.obs, s, "coal")
    assert "60 tiles E" in line and "coal from 2 down to -80" in line, line
