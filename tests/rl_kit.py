"""Helpers shared by the RL env tests."""

from nexel_agent.rl.encode import N_ACTIONS, action_name
from nexel_agent.rl.stream import look


def finish(sim, act, ticks=5000):
    """Step the world till the action has its result: by the world's ticks, capped, and a cap met names the action and
    where the world stands (a bare `while act.result is None` held a CI run for 66 minutes, #343)."""
    t0 = sim.tick
    while act.result is None:
        assert sim.tick - t0 < ticks, f"no result after {ticks} ticks: {act!r} {getattr(act, '__dict__', '')}"
        sim.step()
    return act.result


def idx(name):
    return next(i for i in range(N_ACTIONS) if action_name(i) == name)


def during_next_tick(env, fn):
    """Something happens in the world during the next tick (as a pick-up or a blow would)."""
    step = env.sim.step

    def once():
        env.sim.step = step
        step()
        fn()
    env.sim.step = once


def neighbour_beside(env):
    sim, a, f = env.sim, env.a, env.folk[0]
    f.next = sim.tick + 1
    env.step(0)
    f.a.x, f.a.y, f.a.z = a.x + 1, a.y, 99
    f.act = 10 ** 9
    env.obs = look(sim, a)
    return f


def to_command_for(env, name):
    from nexel_agent.rl.actions import to_command
    return to_command(idx(name), env.obs, env.facing, env.social, env.goals.goal)


def _scenarios():
    import sys
    from pathlib import Path
    tools = str(Path(__file__).resolve().parents[1] / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import scenarios
    return scenarios


def acted(p, env):
    """The project's (action, goal), its search's ask for a way answered by the stand-in body (tools/scenarios.py)."""
    return _scenarios().acted(p, env)


def body_look(env) -> int:
    """The stand-in body's look, the next way of its turn (tools/scenarios.py)."""
    return _scenarios().body_look(env)


def searched(env, i=None):
    """i (pursue by default), or the stand-in body's look when a search asks a way (tools/scenarios.py)."""
    s = _scenarios()
    return s.searched(env) if i is None else s.searched(env, i)
