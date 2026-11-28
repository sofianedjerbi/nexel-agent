"""Its things, gone back for (#135, wave 1): killed, it drops all it carried where it fell; it wakes elsewhere and the
build verb's first step walks back and takes the pile up (the showcase: killed by a mossback, Rook never went back for
its pack)."""

from nexel_agent.rl.actions import ACTIONS
from nexel_agent.rl.core import SimEnv

BUILD = next(k for k, a in enumerate(ACTIONS) if a[0] == "build")


def test_killed_it_goes_back_where_it_fell_and_takes_its_things_up():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(306)
    env.folk = []
    a = env.a
    a.inventory.clear()
    a.inventory.update({"stone_block": 40, "wood": 12, "axe": 1})
    env.obs = env.sim.observe(a)
    env.social.see(env.obs)
    fell = (a.x, a.y)
    env.sim.kill_agent(a, "bitten", None)
    a.x, a.y = fell[0] + 9, fell[1] + 4                  # (woken a walk away: as at a bed, or the world's spawn)
    env.obs = env.sim.observe(a)
    env.social.see(env.obs)
    assert env.social.pile == fell and not a.inventory.get("stone_block")
    for _ in range(60):
        if not env.encoded()["mask"][BUILD] or env.social.pile is None:
            break
        env.step(BUILD)
    assert env.social.pile is None and a.inventory.get("stone_block") == 40 and a.inventory.get("axe") == 1, \
        (env.social.pile, (a.x, a.y), dict(a.inventory))


def test_the_planner_is_told_where_its_things_lie_till_they_are_taken_up():
    from types import SimpleNamespace

    from nexel_agent.rl.pile import told
    obs = {"self": {"x": 0, "y": 0}}
    assert told(obs, SimpleNamespace(pile=None)) is None
    line = told(obs, SimpleNamespace(pile=(30, 0)))
    assert "Your things lie where you fell" in line and "30 tiles E" in line, line
