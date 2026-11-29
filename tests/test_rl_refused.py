"""What the game refuses at once is not tried again and again (#144): a cell where a piece is refused REFUSED times is
left for the planner, told why (#150), never read as laid; the mask lets no watering with nothing to water, and no dig at a person's tile."""

from nexel_agent.rl.actions import legal
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.social import REFUSED, SocialMemory, building_again, refused
from nexel_worlds.sim.constants import VIEW_R
from rl_kit import idx

NO = {"ok": False, "error": "bad_target"}


def test_a_refusal_is_told_to_the_planner_with_the_games_reason_and_never_read_as_laid():
    s = SocialMemory("Rook", ("plank",))
    wall, chair = {"x": 4, "y": 5, "z": 1, "item": "plank"}, {"x": 6, "y": 5, "item": "chair"}
    for _ in range(REFUSED):
        s.achieved("place", wall, False, 0, 99.0, why="the ladder is in the way")
        s.achieved("place", chair, False, 0, 99.0, why="something is there")
    assert refused(s, 4, 5, 1, 1) and refused(s, 6, 5, 0, 0) and not refused(s, 6, 5, 3, 3)   # (a roof over the chair: no)
    assert s.refused[(4, 5, 1)] | {"at": 0} == {"item": "plank", "n": REFUSED, "tries": REFUSED,
                                                "why": "the ladder is in the way", "at": 0}
    s.achieved("place", wall, True, 0, 99.0)                       # (laid since: no longer refused)
    assert not refused(s, 4, 5, 1, 1)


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


def test_below_the_bound_a_cell_is_still_tried_and_building_again_retries_it():
    s = SocialMemory("Rook", ("plank",))
    wall = {"x": 4, "y": 5, "z": 1, "item": "plank"}
    for _ in range(REFUSED - 1):
        s.achieved("place", wall, False, 0, 99.0, why="the ladder is in the way")
    assert not refused(s, 4, 5, 1, 1)                              # (REFUSED - 1: tried again)
    s.achieved("place", wall, False, 0, 99.0, why="the ladder is in the way")
    s.achieved("place", wall, False, 0, 99.0, why=None)            # (interrupted: no refusal)
    assert refused(s, 4, 5, 1, 1) and s.refused[(4, 5, 1)]["n"] == REFUSED
    assert building_again(s, True) and not refused(s, 4, 5, 1, 1)  # (the planner chose to build again: retried)
    assert s.refused[(4, 5, 1)]["n"] == REFUSED                    # (what it was told stays)


def test_the_build_skips_a_refused_cell_never_reads_it_laid_and_tells_the_planner():
    from nexel_agent.rl.actions import built
    from nexel_agent.rl.build import HUT, home_level, laid_by
    from nexel_agent.rl.home import reading, told
    from test_rl_build import flat_round
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    flat_round(env, 6)
    a, s = env.a, env.social
    a.inventory.update({"plank": 80, "door": 1, "bed": 1, "campfire": 1, "roof": 40, "torch": 4, "chest": 1})
    s.home = (a.x + 2, a.y + 2)
    env.obs = env.sim.observe(a)
    land = home_level(env.obs, s, HUT)
    walls = [c for c in HUT.cells if c[3] == "wall"]
    c = walls[0]
    key = (s.home[0] + c[0], s.home[1] + c[1], land + c[2])
    env.sim.set_tile(key[0], key[1], block="ladder")               # (a real thing in the way: the game refuses there)
    env.obs = env.sim.observe(a)
    placed = []
    orig = env.submit
    env.submit = lambda cmd, tool, args, **k: (placed.append(args) if tool == "place" else None) or orig(cmd, tool, args, **k)
    grew = set()
    for _ in range(80):
        if built(env.obs, s) is None:
            break
        env.step(idx("build"))
        grew.add(s.__dict__.get("laid_n", "start"))
    tried = sum((p.get("x"), p.get("y"), p.get("z")) == key for p in placed)
    assert 1 <= tried <= REFUSED * len(grew), (tried, len(grew))    # (REFUSED tries each time the build grew, no more)
    assert sum(laid_by(env.obs, s, HUT)(w) for w in walls) >= 1      # (the others laid)
    assert not laid_by(env.obs, s, HUT)(c)                         # (never read as laid)
    line = told(env.obs, s.home, reading(env.obs, s.home, s))
    assert "The game refused: plank" in line and "ladder" in line and "choosing build again tries them again" in line, line
