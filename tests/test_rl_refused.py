"""What the game refuses at once is not tried again and again (#144): a cell where a piece is refused REFUSED times is
given up; the mask lets no watering with nothing to water, and no dig at a person's tile."""

from nexel_agent.rl.actions import legal
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.social import REFUSED, SocialMemory
from nexel_worlds.sim.constants import VIEW_R
from rl_kit import idx

NO = {"ok": False, "error": "bad_target"}


def test_a_cell_refused_often_is_given_up_and_one_refusal_is_not():
    s = SocialMemory("Rook", ("plank",))
    wall, chair = {"x": 4, "y": 5, "z": 1, "item": "plank"}, {"x": 6, "y": 5, "item": "chair"}
    s.achieved("place", wall, False, 0, 99.0)
    assert (4, 5, 1) not in getattr(s, "given_up", set())
    for _ in range(REFUSED - 1):
        s.achieved("place", wall, False, 0, 99.0)
        s.achieved("place", chair, False, 0, 99.0)
    s.achieved("place", chair, False, 0, 99.0)
    assert {(4, 5, 1), (6, 5, None)} <= s.given_up


def _env_facing(ch):
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    env.obs["grid"][VIEW_R + 1] = env.obs["grid"][VIEW_R + 1][:VIEW_R] + ch + env.obs["grid"][VIEW_R + 1][VIEW_R + 1:]
    return env


def test_no_watering_with_nothing_to_water_in_front():
    env = _env_facing(".")
    env.a.inventory["watering_can"] = 1
    env.obs["self"]["inventory"] = dict(env.a.inventory)
    assert not legal(env.obs, "S")[idx("water")]


def test_no_dig_at_a_person_on_the_tile():
    env = _env_facing("P")
    m = legal(env.obs, "S")
    assert not m[idx("dig_S")]
