"""The architect's drawings (#66): a tile grid read, stamped and judged before a block is laid (rl/blueprint.py), and
the draw -> judge -> redraw loop on a scripted model (rl/architect.py)."""

import json

import pytest

from nexel_agent.rl import architect, blueprint, judge
from nexel_agent.rl.stream import look

GOOD = """
#####
#b.f#
#...#
#c.h#
##D##
  =
  =
"""


def test_a_good_home_drawn_passes_every_check_it_can():
    j = blueprint.judged(GOOD)
    assert j["ok"] and j["failed"] == [] and j["grade"] == j["of"], j
    assert j["of"] == len(judge.CHECKS) + len(judge.SENSE) + len(judge.LOOKS)


@pytest.mark.parametrize("change, failed", [
    ({(2, 4): "#"}, "v1.door"),                       # no door: walled in
    ({(4, 2): " "}, "v1.closed"),                     # a gap in the east wall
    ({(1, 1): "."}, "v1.bed"),                        # no bed
    ({(1, 3): "."}, "v2.chest"),                      # no chest
    ({(2, 3): "t"}, "v2.reachable"),                  # a table in front of the door: nothing reached past it
    ({(2, 5): " ", (2, 6): " "}, "v3.path"),          # no path out
])
def test_each_fault_drawn_is_named(change, failed):
    rows = [list(r) for r in GOOD.strip("\n").splitlines()]
    for (x, y), ch in change.items():
        rows[y][x] = ch
    j = blueprint.judged("\n".join("".join(r) for r in rows))
    assert failed in j["failed"], j["failed"]
    assert j["told"] != "nothing failed"


def test_what_is_no_drawing_is_told_not_judged():
    for text, why in (("", "no grid"), ("#?#", "unknown"), ("...", "no walls"), ("#" * 20, "too big")):
        j = blueprint.judged(text)
        assert not j["ok"] and why in j["error"]


def test_the_pieces_go_down_shell_first_and_the_roof_last_over_the_walls_and_past():
    ps = blueprint.pieces(blueprint.parse(GOOD))
    kinds = [p for _, _, p in ps]
    assert kinds.index("bed") > max(i for i, k in enumerate(kinds) if k in ("wall", "door"))
    assert kinds[-1] == "roof" and kinds.index("roof") > kinds.index("path")
    roof = {(x, y) for x, y, p in ps if p == "roof"}
    assert (-1, -1) in roof and (5, 5) in roof and len(roof) == 7 * 7


def test_the_architect_draws_again_with_what_failed_and_keeps_the_best():
    replies = iter(["```\n#####\n#...#\n#...#\n#####\n```", f"```{GOOD}```"])
    seen = []

    def ask(msgs):
        seen.append(msgs[-1]["content"])
        return next(replies)
    d = architect.design("a home for one", ask)
    assert d["history"][0] < d["history"][1] == d["of"] and d["failed"] == []
    assert "a home for one" in seen[0] and "no door" in seen[1]          # (the second round was told what failed)


def test_a_reply_without_a_fence_is_read_whole():
    assert architect.grid_of(GOOD) == GOOD and architect.grid_of(f"here:\n```text\n{GOOD.strip()}\n```") == GOOD.strip() + "\n"


CROWDED = "#####\n#.b.#\n#c.t#\n#f.h#\n##D##\n  =\n  =\n"    # (bench run 7: laid from its corner, it walled itself in)


@pytest.mark.parametrize("grid", ["#######\n#b.f.c#\n#.....#\n#h....#\n###D###\n   =\n   =\n", CROWDED])
def test_a_drawn_home_is_laid_by_building_alone_and_judged_as_drawn(grid):
    """The build verb lays a drawing as it lays the hut: from the pack, standing on the floor the door leads to (never
    where the furniture closes round it) or round the walls outside, the roof last."""
    from collections import Counter

    from rl_kit import idx

    from nexel_agent.rl.build import drawn
    from nexel_agent.rl.core import SimEnv
    rows = blueprint.parse(grid)
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.folk = []
    env.social.plan = drawn(rows)
    env.a.inventory.clear()
    env.a.inventory.update(Counter("stone_wall" if p == "wall" else p for _, _, p in blueprint.pieces(rows)))
    env.obs = env.look()
    for _ in range(400):
        if not env.encoded()["mask"][idx("build")]:
            break
        env.step(idx("build"))
    if "roofs" not in env.look():
        pytest.skip("the game's observation shows no roofs yet (sofianedjerbi/nexel-worlds#45)")
    hx, hy = env.social.home
    px, py = blueprint.inside_point(rows)
    w = env.sim.world
    assert judge.verdict(w, hx + px, hy + py)["failed"] == [], judge.told(judge.verdict(w, hx + px, hy + py))
    assert judge.sense(w, hx + px, hy + py)["failed"] == []
    assert judge.looks(w, hx + px, hy + py)["failed"] == []


def test_live_a_home_not_begun_waits_for_its_drawing_and_keeps_it(tmp_path):
    import time
    from types import SimpleNamespace

    from nexel_agent.rl.build import HUT
    from nexel_agent.rl.core import SimEnv
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    social, stats = SimpleNamespace(home=None, plan=None), {}
    d = architect.Drafting(lambda msgs: f"```{GOOD}```", tmp_path / "plan.json")
    assert not d.holds(social, False, obs)                                # (not building: no drawing)
    while d.holds(social, True, obs, stats):
        time.sleep(0.01)
    assert social.plan.pieces == blueprint.pieces(blueprint.parse(GOOD)) and stats["draft"]["grade"] == stats["draft"]["of"]
    social2 = SimpleNamespace(home=(3, 4), plan=None)                    # (the next session: the drawing handed back)
    assert not architect.Drafting(None, tmp_path / "plan.json", "").holds(social2, True, obs)
    assert social2.plan.pieces == social.plan.pieces and social2.plan is not HUT


def test_live_a_drawing_short_of_full_marks_leaves_the_hut(tmp_path):
    import time
    from types import SimpleNamespace

    from nexel_agent.rl.core import SimEnv
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    social = SimpleNamespace(home=None, plan=None)
    d = architect.Drafting(lambda msgs: "```\n#####\n#...#\n#####\n```", tmp_path / "plan.json", "")
    while d.holds(social, True, env.look()):
        time.sleep(0.01)
    assert social.plan is None and not (tmp_path / "plan.json").exists() and d.last["grade"] < d.last["of"]


DESIGN = {"width": 3, "depth": 3, "door": "south", "path": 2,
          "furniture": {"bed": [0, 0], "torch": [1, 0], "campfire": [2, 0], "chest": [0, 2], "chair": [2, 2]}}


@pytest.mark.parametrize("door", blueprint.SIDES)
def test_a_design_chosen_is_drawn_whole_whatever_its_doors_side(door):
    j = blueprint.judged(blueprint.render({**DESIGN, "door": door}))
    assert j["failed"] == [], (door, j["told"])


def test_a_design_that_cannot_be_drawn_is_told_why_and_two_of_a_piece_go_down():
    for bad, why in (({"width": 30}, "width and depth"), ({"door": "up"}, "door is one of"),
                     ({"furniture": {"bed": [5, 0], "torch": [6, 0]}}, "outside"), ({"furniture": {"sofa": [0, 0]}}, "no such furniture"),
                     ({"furniture": {"bed": [0, 0], "torch": [1, 0], "chest": [0, 0]}}, "another piece")):
        reply = json.dumps({**DESIGN, **bad})
        j = blueprint.judged(architect.grid_of(reply))
        assert not j["ok"] and why in j["error"], (bad, j)
    two = blueprint.render({**DESIGN, "width": 5, "furniture": {**DESIGN["furniture"], "bed": [[0, 0], [4, 0]]}})
    assert two.count("b") == 2


def test_what_is_out_of_reach_is_named():
    j = blueprint.judged(blueprint.render({**DESIGN, "furniture": {**DESIGN["furniture"], "table": [1, 2]}}))
    assert "v2.reachable" in j["failed"] and "not reached on foot from the door" in j["told"]


def test_words_drawn_over_a_hut_begun_leave_it_standing_and_the_drawing_ready_for_a_new_home(tmp_path):
    """#273 (live 12-05, #270): the drawing of the planner's words came back at full marks over a hut the body had laid
    (57 pieces) and sited the home anew: the hut and its wood were given up, the planner told it had no home. Now the
    hut stands and goes on (no hold, no mask), the drawing is kept ready and the planner told; it takes it with a new
    home (goal build, new_home: the home given up), and the drawing is the plan then."""
    import time

    from nexel_agent.rl.actions import built
    from nexel_agent.rl.build import HUT, laid_by, plan_of
    from nexel_agent.rl.core import SimEnv
    from nexel_agent.rl.mind import Mind
    from rl_kit import idx
    from test_rl_build import flat_round
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    flat_round(env, 6)
    a, s = env.a, env.social
    a.inventory.update({"plank": 80, "door": 1, "campfire": 1, "roof": 40, "torch": 4, "chest": 1})
    s.home = (a.x + 2, a.y + 2)
    env.obs = look(env.sim, a)
    for _ in range(10):                                                # (a few of its pieces laid)
        if built(env.obs, s) is None:
            break
        env.step(idx("build"))
    assert plan_of(s) is HUT and any(laid_by(env.obs, s, HUT)(c) for c in HUT.cells)
    home, stats, words = s.home, {}, "a round house of stone"
    d = architect.Drafting(lambda msgs: f"```{GOOD}```", tmp_path / "plan.json")
    assert not d.holds(s, True, env.obs, stats, words) and not d.drawing()   # (drawn: the hut goes on meanwhile)
    while d.task is not None and not d.task.done():
        time.sleep(0.01)
    d.holds(s, True, env.obs, stats, words)
    assert stats["draft"]["grade"] == stats["draft"]["of"]
    assert s.home == home and plan_of(s) is HUT and s.ready == words and not (tmp_path / "plan.json").exists()
    m = Mind("Rook", "", "http://x", None, tmp_path / "memory.json")
    m.social = s
    facts = m.facts(env.obs)
    assert f'The build you described ("{words}") is drawn and ready' in facts and '"new_home": true' in facts, facts
    s.home = None                                                       # (its call: goal build, new_home - building.py)
    d.holds(s, True, env.obs, stats, words)
    assert s.plan.pieces == blueprint.pieces(blueprint.parse(GOOD)) and not s.ready and d.ready is None
    assert json.loads((tmp_path / "plan.json").read_text())["grade"] == stats["draft"]["grade"]


def _hut_begun():
    from nexel_agent.rl.actions import built
    from nexel_agent.rl.core import SimEnv
    from rl_kit import idx
    from test_rl_build import flat_round
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    flat_round(env, 6)
    a, s = env.a, env.social
    a.inventory.update({"plank": 80, "door": 1, "campfire": 1, "roof": 40, "torch": 4, "chest": 1})
    s.home = (a.x + 2, a.y + 2)
    env.obs = look(env.sim, a)
    for _ in range(10):
        if built(env.obs, s) is None:
            break
        env.step(idx("build"))
    return env, s


def test_a_drawing_ready_is_taken_only_for_its_own_words_else_the_new_words_are_drawn(tmp_path):
    """#273's review: a new home with other words (or none) took the drawing ready for the old ones, and the new words
    were never drawn. Ready is for its own words; a new home with others drops it and draws them, as a first home."""
    env, s = _hut_begun()
    d = architect.Drafting(lambda msgs: f"```{GOOD}```", tmp_path / "plan.json")
    d.holds(s, True, env.obs, {}, "a round house")
    d.task.result()
    d.holds(s, True, env.obs, {}, "a round house")
    assert s.ready == "a round house"
    s.home = None                                                       # (new_home, with other words)
    assert d.holds(s, True, env.obs, {}, "a stone tower") and d.drawing()   # (drawn as the first home: held, masked)
    assert s.ready is None and d.ready is None and d.want[1] == "a stone tower"
    d.task.result()


def test_a_new_home_while_its_words_are_drawn_over_the_hut_makes_that_drawing_the_home(tmp_path):
    """#273's review: new_home while the words were drawn over the hut: the body sited a hut at once and the drawing,
    back, was only told again (its words spent). Now that drawing is the new home's: held and masked till it is back,
    then the plan."""
    import threading
    env, s = _hut_begun()
    go = threading.Event()
    d = architect.Drafting(lambda msgs: go.wait() and f"```{GOOD}```", tmp_path / "plan.json")
    try:
        assert not d.holds(s, True, env.obs, {}, "a round house") and not d.drawing()   # (over the hut: it goes on)
        s.home = None                                                   # (new_home while it is drawn)
        assert d.holds(s, True, env.obs, {}, "a round house") and d.drawing()
    finally:
        go.set()
    d.task.result()
    d.holds(s, True, env.obs, {}, "a round house")
    assert s.plan.pieces == blueprint.pieces(blueprint.parse(GOOD)) and s.home is None and not getattr(s, "ready", None)


def test_a_new_home_with_other_words_while_the_old_are_drawn_waits_it_out_then_draws_the_new(tmp_path):
    """#279's review: new_home with other words (or none) while the old words were drawn over the hut made the old
    drawing the home, and the new words were never drawn. Now it is for nothing ("void"): waited out (build masked, no
    hut sited meanwhile), nothing kept, then the new words drawn as the first home."""
    import threading
    env, s = _hut_begun()
    go, asked = threading.Event(), []

    def ask(msgs):
        asked.append(msgs)
        return go.wait(60) and f"```{GOOD}```"
    d = architect.Drafting(ask, tmp_path / "plan.json")
    try:
        assert not d.holds(s, True, env.obs, {}, "a round house")      # (over the hut)
        s.home = None                                                   # (new_home, other words)
        assert d.holds(s, True, env.obs, {}, "a stone tower") and d.drawing() and d.want[0] == "void"
    finally:
        go.set()
    d.task.result()
    stats = {}
    assert not d.holds(s, True, env.obs, stats, "a stone tower")       # (back: logged, nothing kept)
    assert d.kept is None and d.ready is None and not getattr(s, "ready", None) and stats["draft"]["grade"]
    assert d.holds(s, True, env.obs, {}, "a stone tower") and d.want[:2] == ("first", "a stone tower") and d.drawing()
    d.task.result()


def test_a_build_named_no_more_drops_the_drawing_ready_and_its_line(tmp_path):
    """#279's review: words gone ("none"), the facts still told a drawing ready for them."""
    env, s = _hut_begun()
    d = architect.Drafting(lambda msgs: f"```{GOOD}```", tmp_path / "plan.json")
    d.holds(s, True, env.obs, {}, "a round house")
    d.task.result()
    d.holds(s, True, env.obs, {}, "a round house")
    assert s.ready == "a round house"
    d.holds(s, False, env.obs, {}, None)
    assert d.ready is None and s.ready is None


def test_the_old_words_named_again_before_their_void_drawing_is_back_make_it_the_home_again(tmp_path):
    """#279's review: words A drawn over the hut, a new home with B (A's drawing void), then A again before it was back:
    A stayed void, was thrown away at full marks, and A, tried, was never drawn again - the body sited the default hut."""
    import threading
    env, s = _hut_begun()
    go = threading.Event()
    d = architect.Drafting(lambda msgs: go.wait(60) and f"```{GOOD}```", tmp_path / "plan.json")
    try:
        assert not d.holds(s, True, env.obs, {}, "a round house")      # (over the hut)
        s.home = None
        d.holds(s, True, env.obs, {}, "a stone tower")
        assert d.want[0] == "void"
        assert d.holds(s, True, env.obs, {}, "a round house") and d.want[0] == "first"   # (A again: the home's)
    finally:
        go.set()
    d.task.result()
    d.holds(s, True, env.obs, {}, "a round house")
    assert s.plan.pieces == blueprint.pieces(blueprint.parse(GOOD)) and (tmp_path / "plan.json").exists()
