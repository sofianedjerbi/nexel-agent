"""SimEnv person_goals (#362): an eval's switch, off by default. Off, the goals are drawn exactly as before it was
added; at 0, only gather and craft goals, whoever stands by."""
import hashlib

from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.goals import WITH_PERSON
from rl_kit import neighbour_beside


def _digest(seq) -> str:
    return hashlib.sha256(repr(seq).encode()).hexdigest()[:16]


def _drawn(played, **kw):
    """40 goals drawn with a neighbour beside the player."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, played=played, **kw)
    env.reset(3)
    neighbour_beside(env)
    seq = []
    for _ in range(40):
        env.goals.draw()
        g = env.goals.goal
        seq.append((g.kind, g.item, g.person))
    return seq


def _episode(**kw):
    """The goals of a short episode of noops, with the rival and the neighbours about (draws at time-outs, and a
    help set when the rival goes for a neighbour)."""
    env = SimEnv(ep_ticks=3000, played=1, mined=0, **kw)
    env.reset(1000123)
    seq, last, done = [], None, False
    while not done:
        _, _, te, tr, _ = env.step(0)
        g = env.goals.goal
        if (g.kind, g.item, g.person, g.start) != last:
            last = (g.kind, g.item, g.person, g.start)
            seq.append(last[:3])
        done = te or tr
    return seq


def test_by_default_the_goals_are_drawn_exactly_as_before():
    """The digests were taken on main 872db54, before person_goals: the same draws, item and person, in order."""
    assert _digest(_drawn(0)) == "2eca343b0a7e3d90"
    assert _digest(_drawn(1)) == "cf61167c5bf4bd06"
    ep = _episode()
    assert len(ep) == 277 and _digest(ep) == "1dc429ad3f5b03c0"
    assert {k for k, _, _ in ep} & set(WITH_PERSON)        # (the pinned draws do hold person goals)


def test_person_goals_off_draws_gather_and_craft_alone():
    for played in (0, 1):
        assert {k for k, _, p in _drawn(played, person_goals=0)} <= {"free", "gather", "craft"}
        assert all(p is None for _, _, p in _drawn(played, person_goals=0))
    assert {k for k, _, _ in _episode(person_goals=0)} <= {"free", "gather", "craft"}     # (no help set either)
