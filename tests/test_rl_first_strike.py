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


def test_who_began_is_in_the_sims_observation_as_the_live_view_has_it():
    """#298: the policy can tell a rival who struck it from a neighbour it struck - the who-began block of the vector
    (encode.py V5) is read from the game's own attack events, the same social code live runs on its stream."""
    from nexel_agent.rl.encode import BEGAN, V5
    env = SimEnv(ep_ticks=10 ** 6, roam=0, ach=0)
    env.reset(5)
    sim, a, rv = env.sim, env.a, env.rival
    f = neighbour_beside(env)
    env.step(idx("attack"))                                     # (it strikes the neighbour first)
    rv.next = sim.tick + 1
    env.step(0)
    rv.a.x, rv.a.y, rv.a.z = a.x - 2, a.y, 99
    sim.submit(rv.a, "attack", {"target": a.id})                # (the rival strikes it first)
    env.step(0)
    env.step(0)
    names = [e.get("name") for e in env.obs["entities"][:BEGAN]]
    began = list(env.encoded()["vec"][V5:V5 + BEGAN])
    seen = dict(zip(names, began))
    assert seen.get(rv.a.name) == 1.0 and seen.get(f.a.name) == 0.0, f"names={names} began={began} {env.social.began}"


def test_a_death_costs_its_price_on_top_of_the_hearts_lost():
    from nexel_agent.rl.core import DEATH, HURT
    from rl_kit import during_next_tick
    env = SimEnv(ep_ticks=10 ** 6, roam=0, ach=0)
    env.reset(5)
    hp = env.a.hp
    during_next_tick(env, lambda: env.sim.damage(env.a, 100, "admin"))
    _, r, d, _, info = env.step(0)
    assert d and info["died"] and r <= -(HURT * hp + DEATH), f"r={r} hp={hp}"
