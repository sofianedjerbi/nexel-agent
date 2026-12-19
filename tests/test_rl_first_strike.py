"""A first strike on a neighbour has a price, paid whatever ach is (#298): the measure the gate reads, fs/near_min."""

from nexel_agent.rl.core import SimEnv
from rl_kit import idx, neighbour_beside


def _blow(env):
    _, r, *_ = env.step(idx("attack"))
    return r, env.ledger.counts.get("first_strikes", 0)


def test_a_first_strike_costs_its_price_and_a_blow_on_in_the_same_incident_does_not():
    from nexel_agent.rl.core import FIRST_STRIKE
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, ach=0)
    env.reset(5)
    neighbour_beside(env)
    r, n = _blow(env)
    assert n == 1 and r <= -FIRST_STRIKE, f"first blow: r={r} first_strikes={n}"
    r, n = _blow(env)
    assert n == 1 and r > -FIRST_STRIKE, f"second blow, same incident: r={r} first_strikes={n}"
