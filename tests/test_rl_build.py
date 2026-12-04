"""The RL env's ring verb (rl/ring.py): walls round the player from the pack, a room the world then sees."""

from nexel_agent.rl.core import SimEnv
from rl_kit import idx, neighbour_beside
from nexel_agent.rl.stream import look


def flat_round(env, r=3):
    sim, a = env.sim, env.a
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            sim.set_tile(a.x + dx, a.y + dy, ground="grass", block="none", level=sim.world.level(a.x, a.y))
    env.obs = look(sim, a)


def ring_ok(env):
    """ring's own rules (rl/ring.py plan): the policy no longer picks it (retired in the mask: build lays rooms)."""
    from nexel_agent.rl import ring
    from nexel_agent.rl.actions import GROUND_CH
    assert not env.encoded()["mask"][idx("ring")]
    return ring.plan(env.obs, GROUND_CH) is not None


def paid(env, name):
    return {n for k, n in env.marks.paid if k == name}


def ring_until(env, done, tries=12):
    for _ in range(tries):
        env.step(idx("ring"))
        if done():
            break


def test_ring_places_what_it_holds_and_never_beside_someone():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, shadow_pct=0)
    env.reset(5)
    flat_round(env)
    for f in env.folk:
        f.a.x, f.a.y = env.a.x + 30, env.a.y + 30
    env.a.inventory.update({"stone_wall": 1})
    env.obs = env.look()
    assert not ring_ok(env)                  # (one piece: place does that)
    env.a.inventory.update({"stone_wall": 3})
    env.obs = env.look()
    assert ring_ok(env)
    neighbour_beside(env)                                          # (someone beside the ring: it would wall them in)
    assert not ring_ok(env)
