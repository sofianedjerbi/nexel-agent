"""What the game refuses at once is not tried again and again (#144): a cell where a piece is refused REFUSED times is
left for the planner, told why (#150), never read as laid; the mask lets no watering with nothing to water, and no dig at a person's tile."""

from nexel_agent.rl.actions import legal
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.social import REFUSED, SocialMemory, building_again, refused
from nexel_worlds.sim.constants import VIEW_R
from rl_kit import idx
from nexel_agent.rl.stream import look

NO = {"ok": False, "error": "bad_target"}


def test_a_refusal_is_told_to_the_planner_with_the_games_reason_and_never_read_as_laid():
    s = SocialMemory("Rook", ("plank",))
    wall, chair = {"x": 4, "y": 5, "z": 1, "item": "plank"}, {"x": 6, "y": 5, "item": "chair"}
    for _ in range(REFUSED):
        s.achieved("place", wall, False, 0, 99.0, why="the ladder is in the way")
        s.achieved("place", chair, False, 0, 99.0, why="something is there")
    assert refused(s, 4, 5, 1, 1) and refused(s, 6, 5, 0, 0) and not refused(s, 6, 5, 3, 3)   # (a roof over the chair: no)
    assert s.refused[(4, 5, 1)] | {"at": 0} == {"item": "plank", "n": REFUSED, "tries": REFUSED, "tries_by": {"plank": REFUSED},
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
    env.obs = look(env.sim, a)
    land = home_level(env.obs, s, HUT)
    walls = [c for c in HUT.cells if c[3] == "wall"]
    c = walls[0]
    key = (s.home[0] + c[0], s.home[1] + c[1], land + c[2])
    env.sim.set_tile(key[0], key[1], block="ladder")               # (a real thing in the way: the game refuses there)
    env.obs = look(env.sim, a)
    placed = []
    orig = env.submit
    env.submit = lambda cmd, tool, args, **k: (placed.append(args) if tool == "place" else None) or orig(cmd, tool, args, **k)
    from nexel_agent.rl.social import _beside
    near, seen = 1, set()                                          # (the first look tries all: then only a piece laid
    for _ in range(80):                                            #  under or beside it tries it again - #212)
        if built(env.obs, s) is None:
            break
        env.step(idx("build"))
        now = s.__dict__.get("laid_at") or set()
        if _beside(key, now - seen):
            near += 1
        seen = set(now)
    tried = sum((p.get("x"), p.get("y"), p.get("z")) == key for p in placed)
    assert 1 <= tried <= REFUSED * near, (tried, near)             # (REFUSED tries each time a piece was laid by it)
    assert sum(laid_by(env.obs, s, HUT)(w) for w in walls) >= 1      # (the others laid)
    assert not laid_by(env.obs, s, HUT)(c)                         # (never read as laid)
    line = told(env.obs, s.home, reading(env.obs, s.home, s))
    assert "The game refused: plank" in line and "ladder" in line and "laid under or beside it" in line, line


def test_a_piece_laid_far_off_does_not_retry_a_refused_cell():
    """#212: every piece laid anywhere reset every refused count (site.fresh on the laid count): live, one piece was
    refused 84 times. A refused cell is tried again only when a piece is laid under or beside it."""
    from nexel_agent.rl.site import fresh
    s = SocialMemory("Rook", ("plank",))
    wall = {"x": 4, "y": 5, "z": 1, "item": "plank"}
    fresh(s, set())
    for _ in range(REFUSED):
        s.achieved("place", wall, False, 0, 99.0, why="a block goes against something solid")
    fresh(s, {(20, 20, 1)})                                        # (far off)
    assert refused(s, 4, 5, 1, 1)
    fresh(s, {(20, 20, 1), (4, 5, 0)})                             # (under it)
    assert not refused(s, 4, 5, 1, 1)


def test_a_build_kept_in_new_words_does_not_retry_what_the_game_refused(tmp_path):
    """#212: the planner kept build each thought, rewording it ('8 of 117 pieces', then '9/117'), and each reset the
    refused counts. Only build chosen after another goal, or a new home, retries."""
    from nexel_agent.rl.mind import Mind
    m = Mind("Rook", "calm", "http://x", None, tmp_path / "memory.json")
    m.social = SocialMemory("Rook", ("plank",))
    wall = {"x": 4, "y": 5, "z": 1, "item": "plank"}

    def refuse():
        for _ in range(REFUSED):
            m.social.achieved("place", wall, False, 0, 99.0, why="a block goes against something solid")

    m.apply({"goal": "build", "build": "a hut, 8 of 117 pieces done"})
    refuse()
    m.apply({"goal": "build", "build": "a hut, 9/117 pieces done"})   # (kept, reworded)
    assert refused(m.social, 4, 5, 1, 1)
    m.apply({"goal": "gather", "item": "wood"})
    m.apply({"goal": "build"})                                         # (chosen again after another goal)
    assert not refused(m.social, 4, 5, 1, 1)


def test_a_refusal_for_range_is_of_the_stand_it_was_laid_from():
    """#218: 'out of range' is about where the body stood, not the cell: it is skipped from that stand only, and tried
    again from another. Any other refusal is the cell's, from every stand."""
    s = SocialMemory("Rook", ("plank",))
    far, wall = {"x": 4, "y": 5, "z": 1, "item": "plank"}, {"x": 8, "y": 5, "z": 1, "item": "plank"}
    for _ in range(REFUSED):
        s.achieved("place", far, False, 0, 99.0, why="(4,5) is out of reach", code="out_of_range", stand=(1, 1))
        s.achieved("place", wall, False, 0, 99.0, why="something is there", code="blocked", stand=(1, 1))
    assert refused(s, 4, 5, 1, 1, (1, 1)) and not refused(s, 4, 5, 1, 1, (2, 1)) and not refused(s, 4, 5, 1, 1)
    assert refused(s, 8, 5, 1, 1, (1, 1)) and refused(s, 8, 5, 1, 1, (2, 1)) and refused(s, 8, 5, 1, 1)
    s.achieved("place", far, False, 0, 99.0, why="(4,5) is out of reach", code="out_of_range", stand=(2, 1))
    assert s.refused[(4, 5, 1)]["tries"] == 1 and not refused(s, 4, 5, 1, 1, (2, 1))   # (counted from the new stand)


def test_a_build_with_only_refused_pieces_left_ends_and_wakes_the_planner(tmp_path):
    """#218: every piece left refused, the build verb has no step: its mask is off and the mind stops building, the
    planner woken to choose again (it was told what the game refused: home.refusals)."""
    from nexel_agent.rl.actions import built
    from nexel_agent.rl.build import HUT
    from nexel_agent.rl.mind import Mind
    from test_rl_build import flat_round
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    flat_round(env, 6)
    a, s = env.a, env.social
    a.inventory.update({"plank": 80, "door": 1, "bed": 1, "campfire": 1, "roof": 40, "torch": 4, "chest": 1})
    s.home = (a.x + 2, a.y + 2)
    env.obs = look(env.sim, a)
    for c in HUT.cells:
        if c[3] == "wall":
            env.sim.set_tile(s.home[0] + c[0], s.home[1] + c[1], block="ladder")     # (the game refuses a wall on each)
    env.obs = look(env.sim, a)
    for _ in range(300):
        if built(env.obs, s) is None:
            break
        env.step(idx("build"))
    assert built(env.obs, s) is None
    m = Mind("Rook", "calm", "http://x", None, tmp_path / "memory.json")
    m.building = True
    mask = legal(env.obs, "S")
    assert not mask[idx("build")]
    assert m.steer(3, mask, 0.0) == 3 and not m.building and m.salient


def test_a_refusal_is_kept_by_the_stand_the_build_planned_when_the_walk_stops_short(monkeypatch):
    """#218 (review): the build looks a refusal up under the stand it plans to lay from; both the sim and the live body
    now record it under that stand (carried in the place's args), not where the body stood after a walk that fell short."""
    from nexel_agent.rl import core
    from nexel_agent.rl.verbs import split
    from test_rl_build import flat_round
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    flat_round(env, 6)
    a, sim = env.a, env.sim
    a.inventory["plank"] = 9
    stand = {"x": a.x + 6, "y": a.y}
    sim.set_tile(stand["x"], stand["y"], level=a.z + 8)                           # (a cliff: the walk stops short)
    cmd = ("ring", {"go": stand, "pieces": [(a.x + 9, a.y, "plank", a.z + 1)]})
    assert [s[1].get("_stand") for s in split(cmd) if s[0] == "place"] == [(stand["x"], stand["y"])]
    told = []
    real = env.social.achieved
    env.social.achieved = lambda *args, **kw: (told.append(args), real(*args, **kw))[1]
    monkeypatch.setattr(core, "to_command", lambda *args, **kw: cmd)
    env.obs = look(sim, a)
    for _ in range(3):
        env.step(0)
    places = [t for t in told if t[0] == "place" and not t[2]]
    assert places and all(t[-1] == (stand["x"], stand["y"]) for t in places), told


def test_a_dig_refused_out_of_range_is_kept_by_the_stand_the_build_planned_when_the_walk_stops_short(monkeypatch):
    """#311: the ring's dig calls carry the planned stand too (as the places do, #218): a refusal after a walk that fell
    short is the planned stand's, not where the body stood."""
    from nexel_agent.rl import core
    from nexel_agent.rl.verbs import split
    from test_rl_build import flat_round
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    flat_round(env, 6)
    a, sim = env.a, env.sim
    a.inventory["wood_pickaxe"] = 1
    stand = {"x": a.x + 6, "y": a.y}
    sim.set_tile(stand["x"], stand["y"], level=a.z + 8)                           # (a cliff: the walk stops short)
    cmd = ("ring", {"go": stand, "pieces": [(a.x + 9, a.y, "dig", a.z, "W", "wood_pickaxe")]})
    assert [s[1].get("_stand") for s in split(cmd) if s[0] == "dig"] == [(stand["x"], stand["y"])]
    told = []
    real = env.social.achieved
    env.social.achieved = lambda *args, **kw: (told.append(args), real(*args, **kw))[1]
    monkeypatch.setattr(core, "to_command", lambda *args, **kw: cmd)
    env.obs = look(sim, a)
    for _ in range(3):
        env.step(0)
    digs = [t for t in told if t[0] == "dig" and not t[2]]
    assert digs and all(t[-1] == (stand["x"], stand["y"]) for t in digs), told


def live_game():
    """The game a live body acts in, as far as its done() reads it: the view its page keeps (rl/stream.py)."""
    from types import SimpleNamespace
    from nexel_worlds.server import RULES_TABLE
    from nexel_agent.rl.stream import View
    return SimpleNamespace(view=View(RULES_TABLE))


def test_the_live_body_keeps_a_refusal_by_the_planned_stand_too():
    """The same in rl/live.py: a place refused after a walk that fell short is kept by the stand planned, not by
    self.me (where the body stood before the walk)."""
    from nexel_agent.rl.achieve import Ledger
    from nexel_agent.rl.live import LiveBody
    b = LiveBody.__new__(LiveBody)
    b.results, b.ledger, b.made, b.foes, b.stats, b.social_done = [], Ledger(), {}, {}, {"placed": 0, "interrupted": 0, "acts": 0, "fails": 0}, set()
    b.fails_by, b.refused, b.held, b.last_ok, b.log, b.fighting = {}, [], [], 0.0, None, False
    b.social, b.me, b.obs_entities, b.tick = SocialMemory("Rook", ("plank",)), {"x": 1, "y": 1, "hp": 20}, [], 0
    b.game = live_game()
    args = {"x": 23, "y": -4, "item": "plank", "z": 1, "_stand": (20, -4)}
    for _ in range(REFUSED):
        b.done("place", args, {"ok": False, "error": "out_of_range", "detail": "(23,-4) is out of reach"})
    assert refused(b.social, 23, -4, 1, 1, (20, -4)) and not refused(b.social, 23, -4, 1, 1, (1, 1))


def test_a_dig_the_game_says_is_out_of_reach_is_let_go_from_that_stand_and_told():
    """#210 (seed 2000): from a cave under a tree on the land, the plain dig W was refused 'behind the land' 3400 times.
    Counted as a clear is (site.TRIES) from its stand: the gather looks past that cell from there only, the planner is
    told, and the build growing resets it."""
    from nexel_agent.rl.site import TRIES, fresh, let_go, reach_told
    s = SocialMemory("Rook", ("plank",))
    me = {"x": 7, "y": 13}
    for i in range(TRIES):
        assert (6, 13) not in let_go(s, me)
        s.achieved("dig", {"dir": "W"}, False, i, 99, why="behind the land", code="out_of_range", stand=(7, 13))
    assert (6, 13) in let_go(s, me) and (6, 13) not in let_go(s, {"x": 8, "y": 13})
    told = reach_told({"self": me}, s)       # (home-independent, relative to where it stands, not a map x, y)
    assert "dig" in told and "behind the land" in told and f"{TRIES} times" in told and "(6," not in told and "another stand" in told
    s2 = SocialMemory("Rook", ("plank",))
    for i in range(TRIES * 2):
        s2.achieved("dig", {"dir": "W"}, False, i, 99, why="x", code="need_tool", stand=(7, 13))
    assert (6, 13) not in let_go(s2, me)
    fresh(s, {(1, 1, 0)})
    assert (6, 13) not in let_go(s, me)


def test_a_worker_the_game_says_is_behind_the_land_is_tended_from_another_stand():
    """#210 (seeds 2005, 2013, 2014): a furnace beside it, 'behind the land' from its stand: its take or store was asked
    3800 times. Refused TRIES times from a stand it is let go from there, and the smelt walks to another stand."""
    from nexel_agent.rl import works
    from nexel_agent.rl.actions import pursued
    from nexel_agent.rl.goals import Goal
    from nexel_agent.rl.site import TRIES, let_go, reach_told, refused_stands
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    me = obs["self"]
    me["inventory"] = {"copper_ore": 1, "coal": 3, "wood": 2}
    flat = [r[:] if isinstance(r, str) else "".join(r) for r in obs["grid"]]
    ground, furnace = flat[VIEW_R - 1][VIEW_R], next(iter(works.WORKER_CH["furnace"]))
    base = [r.replace(furnace, ground) for r in flat]
    at = (me["x"], me["y"] - 1)

    def seen_from(x, y):                                  # (the view from a stand: the seed-5 land, ground and flowers, the furnace where it is)
        g = [list(r) for r in base]
        fx, fy = VIEW_R + at[0] - x, VIEW_R + at[1] - y
        if 0 <= fy < len(g) and 0 <= fx < len(g[fy]):
            g[fy][fx] = furnace
        return {**obs, "self": {**me, "x": x, "y": y}, "grid": ["".join(r) for r in g]}

    goal = Goal("craft", "copper_ingot")
    s = env.social
    ask = lambda stand, i: s.achieved("take", {"x": at[0], "y": at[1], "list": True}, False, i, 99,   # noqa: E731
                                      why="behind the land", code="out_of_range", stand=stand)
    a = (me["x"], me["y"])
    obs = seen_from(*a)
    ask(a, 0)
    assert pursued(obs, goal, s)[0] in ("take", "store")  # (one refusal: asked again, here)
    for i in range(1, TRIES):
        ask(a, i)
    assert at in let_go(s, obs["self"])
    step = pursued(obs, goal, s)
    assert step[0] == "move_to", step                      # (away from its stand, to be asked of from another)
    assert "take" in reach_told(obs, s) and "another stand" in reach_told(obs, s)
    b = (step[1]["x"], step[1]["y"])
    assert b != a and b != at and max(abs(b[0] - at[0]), abs(b[1] - at[1])) <= works.REACH["use"], step
    ob = seen_from(*b)                                     # (at the second stand one refusal is not yet a let go: asked there)
    ask(b, 9)
    assert pursued(ob, goal, s)[0] in ("take", "store")
    # every stand in the worker's reach refused TRIES times, one by one: never back to a refused one, then none left
    r, seen = works.REACH["use"], set()
    for x in range(at[0] - r, at[0] + r + 1):
        for y in range(at[1] - r, at[1] + r + 1):
            if (x, y) == at:
                continue
            for i in range(TRIES):
                ask((x, y), 20 + i)
            seen.add((x, y))
            o = seen_from(x, y)
            step = pursued(o, goal, s)
            assert step is None or step[0] == "move_to" and (step[1]["x"], step[1]["y"]) not in seen, (x, y, step)
    assert pursued(seen_from(a[0], a[1]), goal, s) is None, "every stand in reach refused: out of reach, nothing asked again"
    from nexel_agent.rl.social import reach_again
    reach_again(s)                                         # (the next try starts anew)
    assert not let_go(s, me) and not refused_stands(s, at)


def test_a_worker_out_of_reach_from_every_stand_is_given_up_told_so_and_another_one_tended():
    """#255: every stand in a furnace's reach refused TRIES times: the planner is told the body gave it up and why (not
    that it tries another stand), and the smelt goes on to another furnace in view instead of stopping there."""
    from nexel_agent.rl import works
    from nexel_agent.rl.actions import pursued
    from nexel_agent.rl.goals import Goal
    from nexel_agent.rl.site import TRIES, let_go, reach_told
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    me = obs["self"]
    me["inventory"] = {"copper_ore": 1, "coal": 3, "wood": 2}
    flat = [r[:] if isinstance(r, str) else "".join(r) for r in obs["grid"]]
    ground, furnace = flat[VIEW_R - 1][VIEW_R], next(iter(works.WORKER_CH["furnace"]))
    base = [r.replace(furnace, ground) for r in flat]
    at, other = (me["x"], me["y"] - 1), (me["x"] + 6, me["y"])    # (the other: out of the first's reach, in view)
    r = works.REACH["use"]

    def seen_from(x, y, furnaces):                         # (the view from a stand: the seed-5 land, the furnaces put in)
        g = [list(row) for row in base]
        for fx, fy in furnaces:
            if 0 <= VIEW_R + fy - y < len(g) and 0 <= VIEW_R + fx - x < len(g[0]):
                g[VIEW_R + fy - y][VIEW_R + fx - x] = furnace
        return {**obs, "self": {**me, "x": x, "y": y}, "grid": ["".join(row) for row in g]}

    goal, s = Goal("craft", "copper_ingot"), env.social
    for x in range(at[0] - r, at[0] + r + 1):
        for y in range(at[1] - r, at[1] + r + 1):
            for i in range(TRIES * ((x, y) != at)):
                s.achieved("take", {"x": at[0], "y": at[1], "list": True}, False, i, 99,
                           why="behind the land", code="out_of_range", stand=(x, y))
    a = (me["x"], me["y"])
    assert at in let_go(s, {"x": a[0], "y": a[1]})
    step = pursued(seen_from(*a, [at, other]), goal, s)
    assert step is not None and step[0] == "move_to" and max(abs(step[1]["x"] - other[0]), abs(step[1]["y"] - other[1])) <= 1, step
    told = reach_told(seen_from(*a, [at, other]), s)
    assert "gave it up" in told and "no stand left" in told and "another stand" not in told, told
    alone = pursued(seen_from(*a, [at]), goal, s)          # (no other furnace: never asked of the given-up one again)
    assert alone is None or alone[0] not in ("take", "store") and not (alone[0] == "move_to" and max(
        abs(alone[1]["x"] - at[0]), abs(alone[1]["y"] - at[1])) <= r), alone
    s.works = {at: {"in": {"copper_ore": 2}}}                # (what it still holds is told, and how it is asked again)
    told = reach_told(seen_from(*a, [at, other]), s)
    assert "it still holds 2 copper_ore" in told and "asked again when you try again" in told, told
    from nexel_agent.rl.site import given_up, no_way
    from nexel_agent.rl.social import reach_again
    reach_again(s)                                         # (asked again: the give-up goes; then one stand left, no way to it)
    assert not given_up(s)
    left = next((x, y) for y in range(at[1] - r, at[1] + r + 1) for x in range(at[0] - r, at[0] + r + 1)
                if (x, y) not in (at, a) and base[VIEW_R + y - a[1]][VIEW_R + x - a[0]] == ".")
    for x in range(at[0] - r, at[0] + r + 1):
        for y in range(at[1] - r, at[1] + r + 1):
            for i in range(TRIES * ((x, y) not in (at, left))):
                s.achieved("take", {"x": at[0], "y": at[1], "list": True}, False, i, 99,
                           why="behind the land", code="out_of_range", stand=(x, y))
    o = seen_from(*a, [at, other])
    step = pursued(o, goal, s)                             # (a stand left: walked to, the furnace not given up)
    assert step[0] == "move_to" and (step[1]["x"], step[1]["y"]) == left and not given_up(s), step
    no_way(s).add(left)
    step = pursued(o, goal, s)
    assert step[0] == "move_to" and max(abs(step[1]["x"] - other[0]), abs(step[1]["y"] - other[1])) <= 1, step
    assert "found no way" in reach_told(o, s), reach_told(o, s)
    def only(**self_):                                     # (the given-up furnace the only one in view)
        o = seen_from(*a, [at])
        return {**o, "self": {**o["self"], **self_}}
    inv = me["inventory"]
    step = pursued(only(inventory={**inv, "furnace": 1}), goal, s)
    assert step is not None and step[0] == "place" and step[1]["item"] == "furnace", step    # (one carried: put down)
    step = pursued(only(inventory={**inv, "stone": 8}, stations=["workbench"]), goal, s)
    assert step == ("craft", {"recipe": "furnace"}), step  # (none carried, a bench in reach: made)


def _someone_on(sim, X, Y):
    from nexel_worlds.sim.entities import CREATURES, Creature
    sim.set_tile(X, Y, block="none")
    sim.creatures[10 ** 6] = Creature(10 ** 6, "chicken", X, Y, CREATURES["chicken"]["hp"])


def test_a_place_refused_for_someone_standing_there_waits_till_they_are_gone():
    """Live 12-05 (#197): a wall's plank refused "someone is standing there", sent again 9 times in 100 s, each piece
    laid beside it trying it anew. It waits while its tile shows someone on it, whatever is laid beside, and is tried
    again once the tile shows them gone."""
    from nexel_agent.rl.social import try_again
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a, s = env.sim, env.a, env.social
    X, Y, z = a.x + 2, a.y, sim.height(a) + 1
    _someone_on(sim, X, Y)
    env.obs = look(sim, a)
    s.achieved("place", {"x": X, "y": Y, "item": "plank", "z": z}, False, sim.tick, 99, None, None,
               "someone is standing there", None, "occupied", (a.x, a.y))
    s.see(env.obs)                                         # (the next look)
    state = lambda: f"refused {s.refused}, tile {env.obs['grid'][VIEW_R][VIEW_R + 2]!r}"   # noqa: E731
    assert refused(s, X, Y, z, 1), state()
    try_again(s, near={(X + 1, Y, z)})                     # (a piece laid beside it)
    s.see(env.obs)
    assert refused(s, X, Y, z, 1), state()
    del sim.creatures[10 ** 6]
    env.obs = look(sim, a)
    s.see(env.obs)
    assert not refused(s, X, Y, z, 1), state()


def test_a_piece_resting_on_one_refused_in_the_same_pick_is_not_sent(monkeypatch):
    """Live 12-05 (#197): one pick of build sent a wall's plank and the plank over it; the first refused "someone is
    standing there", the second was sent anyway and refused "too low over the floor". A piece held by one the game
    refused in the same pick (`_on`, rl/build.py _run) is not sent."""
    from nexel_agent.rl import core
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    X, Y, z = a.x + 2, a.y, sim.height(a) + 1
    _someone_on(sim, X, Y)
    a.inventory["plank"] = 2
    env.obs = look(sim, a)
    pieces = [(X, Y, "plank", z), (X, Y, "plank", z + 1, {"_on": [(X, Y, z)]})]
    monkeypatch.setattr(core, "to_command", lambda *_: ("ring", {"pieces": pieces}))
    env.step(idx("build"))
    rf = env.social.refused
    assert rf.get((X, Y, z), {}).get("code") == "occupied", rf
    assert (X, Y, z + 1) not in rf, rf
    assert a.inventory["plank"] == 2, dict(a.inventory)


def test_a_pick_names_the_pieces_of_it_a_piece_rests_on(monkeypatch):
    """#197: a wall's upper plank laid in the same pick as the one under it names it (`_on`), so the executors hold it
    back when that one is refused. The house on seed 7 still stands whole."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import test_rl_project as T
    from nexel_agent.rl import core
    named = []
    split = core.split
    monkeypatch.setattr(core, "split", lambda cmd: named.extend(p for p in cmd[1]["pieces"] if len(p) > 4 and p[4].get("_on"))
                        or split(cmd) if cmd[0] == "ring" else split(cmd))
    env, left, n = T.run(T.HOUSE, 7, 6000)
    assert not left, (n, len(left))
    assert any(p[3] is not None and (p[0], p[1], p[3] - 1) in map(tuple, p[4]["_on"]) for p in named), named[:4]


def test_a_place_refused_occupied_by_a_thing_is_counted_not_held_nor_forgotten():
    """#262's review: the game says "occupied" for a thing in the way too ("something is on that ground"); its tile
    shows no one. It is counted as any refusal and left after REFUSED tries, not forgotten at the next look (sent
    again every other pick, for ever)."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a, s = env.sim, env.a, env.social
    X, Y = a.x + 2, a.y
    sim.set_tile(X, Y, block="none")
    env.obs = look(sim, a)
    for n in range(1, REFUSED + 1):
        s.achieved("place", {"x": X, "y": Y, "item": "chest"}, False, sim.tick, 99, None, None,
                   "something is on that ground", None, "occupied", (a.x, a.y))
        s.see(env.obs)
        assert s.refused[(X, Y, None)]["n"] == n, s.refused
        assert refused(s, X, Y, 0, 0) == (n >= REFUSED), (n, s.refused)


def test_a_stack_on_a_piece_refused_in_the_same_pick_is_all_held_back(monkeypatch):
    """#262's review: a piece held back was not counted as refused, so the one resting on it was sent (a roof's
    layers, a wall three high). Bottom refused "someone is standing there": neither of the two over it is sent."""
    from nexel_agent.rl import core
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    X, Y, z = a.x + 2, a.y, sim.height(a) + 1
    _someone_on(sim, X, Y)
    a.inventory["plank"] = 3
    env.obs = look(sim, a)
    pieces = [(X, Y, "plank", z), (X, Y, "plank", z + 1, {"_on": [(X, Y, z)]}), (X, Y, "plank", z + 2, {"_on": [(X, Y, z + 1)]})]
    monkeypatch.setattr(core, "to_command", lambda *_: ("ring", {"pieces": pieces}))
    env.step(idx("build"))
    rf = env.social.refused
    assert rf.get((X, Y, z), {}).get("code") == "occupied", rf
    assert (X, Y, z + 1) not in rf and (X, Y, z + 2) not in rf, rf
    assert a.inventory["plank"] == 3, dict(a.inventory)


def test_a_refusal_held_for_someone_is_not_held_once_refused_for_another_reason():
    """#262's review: an entry held for someone standing there, refused next for another reason, kept "held" with no
    look to clear it. A refusal for another reason is counted as any."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a, s = env.sim, env.a, env.social
    X, Y, z = a.x + 2, a.y, sim.height(a) + 1
    _someone_on(sim, X, Y)
    env.obs = look(sim, a)
    s.achieved("place", {"x": X, "y": Y, "item": "plank", "z": z}, False, sim.tick, 99, None, None,
               "someone is standing there", None, "occupied", (a.x, a.y))
    s.see(env.obs)
    assert refused(s, X, Y, z, 1), s.refused
    s.achieved("place", {"x": X, "y": Y, "item": "plank", "z": z}, False, sim.tick, 99, None, None,
               "a block goes against something solid", None, "bad_target", (a.x, a.y))
    assert not refused(s, X, Y, z, 1), s.refused



def test_the_live_body_holds_back_a_stack_on_a_piece_refused_in_the_same_pick():
    """#197, #262: rl/live.py call() sends one pick's pieces one after another; a piece resting on one the game
    refused in that pick is not sent, nor what rests on it (a wall three high: the bottom refused "someone is
    standing there")."""
    import asyncio
    import io
    from nexel_agent.rl.achieve import Ledger
    from nexel_agent.rl.live import LiveBody
    b = LiveBody.__new__(LiveBody)
    b.results, b.ledger, b.made, b.foes, b.stats, b.social_done = [], Ledger(), {}, {}, {"placed": 0, "interrupted": 0, "acts": 0, "fails": 0}, set()
    b.fails_by, b.refused, b.held, b.last_ok, b.log, b.fighting = {}, [], [], 0.0, io.StringIO(), False   # (a log: what is held is listed)
    b.social, b.me, b.obs_entities, b.tick = SocialMemory("Rook", ("plank",)), {"x": 1, "y": 1, "hp": 20}, [], 0
    b.game = live_game()

    class Game:
        def __init__(self):
            self.sent = []

        async def act(self, tool, **args):
            self.sent.append((tool, args))
            if (args.get("x"), args.get("y"), args.get("z")) == (3, 1, 1):
                return {"ok": False, "error": "occupied", "detail": "someone is standing there"}
            return {"ok": True}

    pieces = [(3, 1, "plank", 1), (3, 1, "plank", 2, {"_on": [(3, 1, 1)]}), (3, 1, "plank", 3, {"_on": [(3, 1, 2)]}),
              (4, 1, "plank", 1)]
    game = Game()
    asyncio.run(b.call(game, ("ring", {"pieces": pieces})))
    assert [(a["x"], a["y"], a.get("z")) for _, a in game.sent] == [(3, 1, 1), (4, 1, 1)], game.sent
    assert all(not k.startswith("_") for _, a in game.sent for k in a), game.sent      # (ours, never the game's)
    assert [(t, a["x"], a["y"], a["z"]) for t, a, _ in b.held] == [("place", 3, 1, 2), ("place", 3, 1, 3)], b.held   # (#270: logged)


def test_a_bench_refused_by_a_direction_on_a_home_tile_does_not_skip_the_homes_piece_there():
    """#268: a bench refused by a direction is kept height-less, as the floor's key is: the build read it as a refusal of
    the home's own piece on that tile (its bed) and passed it by. The home laid but its bed (none in the pack), then a
    bench refused there and a bed in the pack: the next build lays the bed. Only a refusal of what a piece is laid with
    counts for it."""
    from nexel_agent.rl.actions import STEP, built
    from nexel_agent.rl.build import HUT, laid_by, laid_with
    from test_rl_build import flat_round
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    flat_round(env, 6)
    a, s = env.a, env.social
    a.inventory.update({"plank": 80, "door": 1, "campfire": 1, "roof": 40, "torch": 4, "chest": 1})
    s.home = (a.x + 2, a.y + 2)
    env.obs = look(env.sim, a)
    for _ in range(150):                                           # (all of it but the bed)
        if built(env.obs, s) is None:
            break
        env.step(idx("build"))
    bed = next(c for c in HUT.cells if c[3] == "bed")
    assert [c for c in HUT.cells if not laid_by(env.obs, s, HUT)(c)] == [bed], [c for c in HUT.cells if not laid_by(env.obs, s, HUT)(c)]
    X, Y = s.home[0] + bed[0], s.home[1] + bed[1]
    for t in range(REFUSED):                                       # (a bench put north from the tile south of the bed's)
        s.achieved("place", {"dir": "N", "item": "workbench"}, False, t, 99.0, code="bad_target", why="no ground", stand=(X, Y - STEP["N"][1]))
    assert refused(s, X, Y, None, 0, items=("workbench",)) and not refused(s, X, Y, None, 0, items=laid_with("bed")), s.refused
    a.inventory["bed"] = 1
    env.obs = look(env.sim, a)
    step = built(env.obs, s)
    assert step is not None and (X, Y, "bed") in step[1].get("pieces", ()), (step, s.refused)


def test_a_refusal_of_another_item_on_the_same_cell_is_counted_anew():
    """#268's review: a bench refused REFUSED - 1 times by a direction, then the home's bed refused once on that tile: the
    bed was skipped as refused REFUSED times. Each item's refusals are its own."""
    s = SocialMemory("Rook", ("plank",))
    for _ in range(REFUSED):
        s.achieved("place", {"dir": "N", "item": "workbench"}, False, 0, 99.0, code="bad_target", why="no ground", stand=(4, 6))
    s.achieved("place", {"x": 4, "y": 5, "item": "bed"}, False, 0, 99.0, code="bad_target", why="something is there", stand=(4, 6))
    assert not refused(s, 4, 5, None, 0, items=("bed",)) and s.refused[(4, 5, None)]["tries"] == 1, s.refused
    for _ in range(REFUSED - 1):
        s.achieved("place", {"x": 4, "y": 5, "item": "bed"}, False, 0, 99.0, code="bad_target", why="something is there", stand=(4, 6))
    assert refused(s, 4, 5, None, 0, items=("bed",)), s.refused


def test_two_items_refused_in_turn_at_one_cell_each_reach_refused():
    """#275: since #274 a refusal of another item at the same cell started the count anew, so a bench and a bed refused
    there in turn (goals alternating) never reached REFUSED: tried for ever. Each item keeps its own count in the
    entry; each is refused at REFUSED of its own, and not before."""
    s = SocialMemory("Rook", ("plank",))
    bench = lambda: s.achieved("place", {"x": 4, "y": 5, "item": "workbench"}, False, 0, 99.0, code="bad_target", why="no ground", stand=(4, 6))
    bed = lambda: s.achieved("place", {"x": 4, "y": 5, "item": "bed"}, False, 0, 99.0, code="bad_target", why="something is there", stand=(4, 6))
    for _ in range(REFUSED - 1):
        bench(); bed()                                    # noqa: E702
    assert not refused(s, 4, 5, None, 0, items=("bed",)) and not refused(s, 4, 5, None, 0, items=("workbench",)), s.refused
    bench()
    assert refused(s, 4, 5, None, 0, items=("workbench",)) and not refused(s, 4, 5, None, 0, items=("bed",)), s.refused
    bed()
    assert refused(s, 4, 5, None, 0, items=("bed",)) and refused(s, 4, 5, None, 0), s.refused
    building_again(s, True)                               # (the planner chose to build again: every item tried anew)
    assert not refused(s, 4, 5, None, 0) and set(s.refused[(4, 5, None)]["tries_by"].values()) == {0}, s.refused


def test_out_of_range_refusals_of_two_items_in_turn_from_one_stand_each_reach_refused():
    """#280's review: out of range is counted from the stand; a bench and a bed refused out of range in turn from one
    stand read the other item's entry as no stand, and started anew each time."""
    s = SocialMemory("Rook", ("plank",))
    far = lambda item: s.achieved("place", {"x": 9, "y": 5, "item": item}, False, 0, 99.0, code="out_of_range", why="too far", stand=(4, 5))
    for _ in range(REFUSED):
        far("workbench"); far("bed")                      # noqa: E702
    assert refused(s, 9, 5, None, 0, (4, 5), items=("workbench",)) and refused(s, 9, 5, None, 0, (4, 5), items=("bed",)), s.refused


def test_a_place_refused_on_a_cell_the_mine_could_not_dig_does_not_keep_the_dig_once_dug():
    """#280's review: a dig refused REFUSED times at a cell, then a place refused there: the dig's count was folded into
    the place's entry, so once the cell was dug (#272 drops only a dig's entry) the mine still read it refused."""
    s = SocialMemory("Rook", ("plank",))
    for _ in range(REFUSED):
        s.achieved("dig", {"x": 4, "y": 5, "z": 2}, False, 0, 99.0, code="cannot_dig", why="water over it", stand=(4, 6))
    s.achieved("place", {"x": 4, "y": 5, "z": 2, "item": "plank"}, False, 0, 99.0, code="bad_target", why="something is there", stand=(4, 6))
    s.achieved("dig", {"x": 4, "y": 5, "z": 2}, True, 0, 99.0, cell=(4, 5, 2), stand=(4, 6))
    assert not refused(s, 4, 5, 2, 1), s.refused


def test_a_dig_piece_the_game_says_is_out_of_reach_is_refused_from_that_stand_only():
    """#297 (live 12-06): the home's dig of a cell five layers over its stand was refused out_of_range, asked again and
    again for 450 actions: the climb out and the walk back to that stand, round and round. A dig piece (x, y, z) is kept
    as a place is: refused REFUSED times from one stand, it is left from there and tried from another."""
    from nexel_agent.rl.build import laid_with
    s = SocialMemory("Rook", ("plank",))
    args = {"dir": "N", "z": 11, "x": -124, "y": -10, "with": "wood_pickaxe"}
    for i in range(REFUSED):
        assert not refused(s, -124, -10, 11, 5, (-124, -9), laid_with("dig"))
        s.achieved("dig", args, False, i, 99, why="out of reach", code="out_of_range", stand=(-124, -9))
    assert refused(s, -124, -10, 11, 5, (-124, -9), laid_with("dig"))
    assert not refused(s, -124, -10, 11, 5, (-124, -8), laid_with("dig")), "another stand: asked again"


def test_a_worker_let_go_from_its_stand_is_never_tended_from_one_of_the_homes_tiles():
    """#301: refused from its stand, the smelt walks to another in the furnace's reach: the stand picked could be one
    of the home's own tiles (a wall's cell), where the station path keeps off them. Now never one of them; none left
    but those: given up, and the planner told why."""
    from nexel_agent.rl import works
    from nexel_agent.rl.actions import GROUND_CH, STEP, tool_for
    from nexel_agent.rl.pursue import craft
    from nexel_agent.rl.site import TRIES, given_up, let_go, reach_told
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    me = obs["self"]
    me["inventory"] = {"copper_ore": 1, "coal": 3, "wood": 2}
    flat = [r[:] if isinstance(r, str) else "".join(r) for r in obs["grid"]]
    ground, furnace = flat[VIEW_R - 1][VIEW_R], next(iter(works.WORKER_CH["furnace"]))
    g = [list(r.replace(furnace, ground)) for r in flat]
    at, a, r = (me["x"], me["y"] - 1), (me["x"], me["y"]), works.REACH["use"]
    g[VIEW_R - 1][VIEW_R] = furnace
    obs = {**obs, "grid": ["".join(row) for row in g]}
    s = env.social
    for i in range(TRIES):
        s.achieved("take", {"x": at[0], "y": at[1], "list": True}, False, i, 99, why="behind the land", code="out_of_range", stand=a)
    assert at in let_go(s, me)
    stands = {(x, y) for x in range(at[0] - r, at[0] + r + 1) for y in range(at[1] - r, at[1] + r + 1)} - {at, a}
    step = craft(obs, "copper_ingot", GROUND_CH, tool_for, STEP, keep=frozenset(stands), social=s)
    assert step is None or step[0] != "move_to" or (step[1]["x"], step[1]["y"]) not in stands, step
    assert at in given_up(s), (step, given_up(s))
    assert "its home's own tiles" in (reach_told(obs, s) or ""), reach_told(obs, s)


def test_a_dig_refused_for_someone_standing_there_waits_till_they_are_gone():
    """#337 (live 12-07): build's dig S at one cell was sent 311 times while a visitor stood on it, refused "someone is
    standing there" each time: a dig's refusal was kept only for a cell the game will not dig, never for a body on it. It is
    held, as a place's, while its tile shows someone on it, and tried again once the tile shows them gone."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a, s = env.sim, env.a, env.social
    X, Y, z = a.x, a.y + 1, sim.height(a) + 1
    _someone_on(sim, X, Y)
    env.obs = look(sim, a)
    s.achieved("dig", {"dir": "S", "z": z}, False, sim.tick, 99, None, None,
               "someone is standing there", None, "occupied", (a.x, a.y))
    s.see(env.obs)                                         # (the next look)
    state = lambda: f"refused {s.refused}, tile {env.obs['grid'][VIEW_R + 1][VIEW_R]!r}"   # noqa: E731
    assert refused(s, X, Y, z, 0, items=("dig",)), state()
    del sim.creatures[10 ** 6]
    env.obs = look(sim, a)
    s.see(env.obs)
    assert not refused(s, X, Y, z, 0, items=("dig",)), state()


def test_the_live_body_reports_a_refusal_asked_again_and_again_as_a_loop():
    """#339: fails_by counts the error only; the same ask refused the same way LOOP times is one loop in the stats, by what
    was asked (not by where it was sent from), with its count and first and last tick; fewer times, none."""
    from types import SimpleNamespace
    from collections import Counter
    from nexel_agent.rl.live import LiveBody
    from nexel_agent.rl.loops import LOOP, over
    body = SimpleNamespace(results=[], refused=[], log=None, foes={}, me={"hp": 20}, made={}, stats=Counter(), fails_by={},
                           crafts=set(), obs_entities=[], tick=0, social_done=set(), loops={},
                           ledger=SimpleNamespace(result=lambda *a: None), social=SimpleNamespace(achieved=lambda *a, **kw: ()), game=live_game())
    no = {"ok": False, "error": "occupied", "detail": "someone is standing there"}
    for i in range(LOOP):
        LiveBody.done(body, "dig", {"dir": "S", "z": 12, "_stand": (i, 0)}, no, 100 + i)
    for i in range(LOOP - 1):
        LiveBody.done(body, "dig", {"dir": "N", "z": 12}, no, 200 + i)
    assert over(body.loops) == [{"loop": ["dig", {"dir": "S", "z": 12}], "error": "occupied", "n": LOOP, "first": 100,
                                          "last": 100 + LOOP - 1}]


def test_a_walk_the_game_finds_no_path_for_is_held_by_where_it_goes_not_by_where_it_was_sent_from():
    """#299 (islands): a build's walk to (-6,23) was refused 'no_path' from (2,24), (2,23) ... (-2,31): the body moved a tile
    between tries, so the per-stand count never filled. Counted by its target, REFUSED times hold it as a way found shut."""
    from nexel_agent.rl.achieve import Ledger
    from nexel_agent.rl.live import LiveBody
    from nexel_agent.rl.site import no_way
    b = LiveBody.__new__(LiveBody)
    b.results, b.ledger, b.made, b.foes, b.stats, b.social_done = [], Ledger(), {}, {}, {"placed": 0, "interrupted": 0, "acts": 0, "fails": 0}, set()
    b.fails_by, b.refused, b.held, b.last_ok, b.log, b.fighting, b.loops = {}, [], [], 0.0, None, False, {}
    b.social, b.obs_entities, b.tick = SocialMemory("Rook", ("plank",)), [], 0
    b.game = live_game()
    no = {"ok": False, "error": "no_path", "detail": "no walkable path to (-6,23)"}
    for i in range(REFUSED - 1):
        b.me = {"x": 2, "y": 24 - i, "hp": 20}
        b.done("move_to", {"x": -6, "y": 23}, no)
    assert (-6, 23) not in no_way(b.social)
    b.me = {"x": -2, "y": 31, "hp": 20}
    b.done("move_to", {"x": -6, "y": 23}, no)
    assert (-6, 23) in no_way(b.social)
    b.done("move_to", {"x": 5, "y": 5}, {"ok": True, "result": {}})
    assert (5, 5) not in no_way(b.social)


def test_a_wall_dig_the_game_refused_out_of_range_from_this_stand_is_not_the_way_out_again():
    """#299 (hunt after #346, w 6/6 -> 0/6): walled in, way_out dug the rim at (-24, 93) and the game answered out_of_range
    ("height counted"), 30 times from the same tile: the rim filter asked refused() with no stand, and an out-of-range
    refusal counts only for its stand. It is asked of the stand it will be dug from."""
    from nexel_agent.rl.chars import YOU
    from nexel_agent.rl.site import way_out
    n = 2 * VIEW_R + 1
    grid = ["#" * n for _ in range(n)]
    grid[VIEW_R] = "#" * VIEW_R + YOU + "#" * VIEW_R
    obs = {"self": {"x": 10, "y": 20, "z": 10}, "grid": grid}
    dirs = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
    s = SocialMemory("Rook", ("plank",))
    ask = lambda: way_out(obs, {"."}, frozenset(), dirs, lambda *a: None, clearable=frozenset("#"), social=s)   # noqa: E731
    first = ask()
    assert first and first[0] == "dig", first
    x, y = 10 + dirs[first[1]["dir"]][0], 20 + dirs[first[1]["dir"]][1]
    for _ in range(REFUSED):
        s.achieved("dig", first[1], False, 0, 99.0, why="out of reach", code="out_of_range", stand=(10, 20))
    assert refused(s, x, y, first[1]["z"], 1, stand=(10, 20), items=("dig",))
    again = ask()
    assert not again or (again[0] == "dig" and again[1]["dir"] != first[1]["dir"]), again
