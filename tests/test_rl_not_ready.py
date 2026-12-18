"""A not_ready refusal (a cow milked lately) is held per target until the tick the game gives (its ready_at), and the
mask stops offering it: #298's live session milked one cow 31 times in a row at p=0.997 (argmax), each time refused
"this cow was milked recently; try again in a while", until --stop-loop ended the session."""

from nexel_agent.rl.actions import legal
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.held import ready
from nexel_agent.rl.social import SocialMemory
from nexel_worlds.sim import Creature
from nexel_worlds.sim.constants import MILK_EVERY, sec
from rl_kit import idx


def _cow_beside():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    sim, a = env.sim, env.a
    cow = Creature(sim.next_creature, "cow", a.x + 1, a.y, 30)
    sim.next_creature += 1
    sim.creatures[cow.id] = cow
    cow.cooldown = 10 ** 9                                   # (it stays beside it)
    env.obs = env.look()                                     # (in its view)
    return env, cow


def _milk_offered(env) -> bool:
    return bool(legal(env.obs, "S", env.social)[idx("milk")])


def test_a_cow_refused_not_ready_in_the_game_is_not_offered_again():
    env, cow = _cow_beside()
    env.step(idx("milk"))
    assert env.a.count("milk") == 1, "milked once"
    assert _milk_offered(env), "the cow in reach: offered (the game refuses the next one)"
    env.step(idx("milk"))                                    # (refused: milked recently)
    assert not _milk_offered(env), "a cow refused not_ready is still offered (the 31 milks)"
    at = env.social.not_ready[("milk", cow.id)]              # (the game's ready_at, nexel-worlds #709)
    assert at == cow.milked + sec(MILK_EVERY), (at, cow.milked)
    env.obs["tick"] = at
    assert _milk_offered(env), "the cow ready again at the game's tick: offered again"


def test_a_not_ready_hold_ends_at_the_tick_the_refusal_gives():
    s = SocialMemory("Rook", ())
    s.achieved("milk", {"target": 7}, False, 100, 99.0, why="this cow was milked recently", code="not_ready",
               data={"ready_at": 5000})
    assert [ready(s, "milk", 7, t) for t in (100, 4999, 5000)] == [False, False, True]
    assert ready(s, "milk", 8, 100), "another cow: not held"
    s.achieved("milk", {"target": 9}, False, 100, 99.0, why="this cow was milked recently", code="not_ready")
    assert not ready(s, "milk", 9, 10 ** 9), "a game that gives no tick: held, never a guessed time"
