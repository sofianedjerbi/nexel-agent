"""The mind's side of a home (rl/home.py, rl/mind.py; #30): kept across sessions and handed back to the body, told in
one line of facts from the judge and the blueprint, and an aim the planner can name. A fake model throughout."""

import asyncio
import json
from types import SimpleNamespace

from test_rl_mind import FakeHTTP

from nexel_agent.rl import home
from nexel_agent.rl.build import PLAN
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.mind import Mind
from nexel_agent.rl.stream import look

PLAN_JSON = '{"goal": "free", "aims": ["a home with a bed"]}'


def hut(laid):
    """A sim world and its player, the hut's blueprint (rl/build.py PLAN) laid from the inside's corner one SE of it,
    the pieces `laid` of it (walls, the door, the furniture; never the roof). -> env, home, obs"""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    hx, hy = a.x + 1, a.y + 1
    for i in range(-3, 7):
        for j in range(-3, 7):
            sim.world.set(hx + i, hy + j, ground="grass", block="none")
    for dx, dy, p in PLAN:
        if p != "roof" and p in laid:
            sim.world.set(hx + dx, hy + dy, block={"wall": "wood_wall", "door": "door"}.get(p, p))
    a.inventory.clear()
    a.inventory.update({"wood": 2})
    return env, (hx, hy), look(sim, a)


def test_its_home_is_told_from_the_judge_and_what_it_lacks():
    _, at, obs = hut({"wall", "door", "campfire"})
    line = home.told(obs, at)
    assert line.startswith("Your home right here: closed, a door, no roof (0% covered), lit, no bed"), line
    assert "it makes no sense yet: no chest" in line and "it does not look good:" in line and "no roof" in line
    lack = home.lacks(obs, at)                                 # (the roof, the bed: in wood and fiber, the 2 wood carried off)
    assert lack and lack.get("wood", 0) > 0 and "fiber" in lack and line.endswith(f"it lacks {', '.join(f'{n:g} {k}' for k, n in lack.items())}.")
    _, at, obs = hut(set())                                    # nothing laid: not closed, and all of it lacking
    assert home.told(obs, at).startswith("Your home right here: not closed") and home.lacks(obs, at)["wood"] > lack["wood"]


def test_the_home_is_kept_across_sessions_and_handed_back(tmp_path):
    body = SimpleNamespace(home=(12, -4))
    m = Mind("Rook", "", "http://x", FakeHTTP(PLAN_JSON), tmp_path / "memory.json")
    m.social = body
    m.see({"tick": 1, "self": {"x": 0, "y": 0, "inventory": {}}})
    assert m.home == (12, -4)
    asyncio.run(m.think({"tick": 2, "self": {"x": 0, "y": 0, "hp": 20, "hunger": 20, "inventory": {}}, "grid": [], "legend": {}}))
    assert json.loads((tmp_path / "memory.json").read_text())["home"] == [12, -4]
    body2 = SimpleNamespace(home=None)                                # the next session: a body with no home yet
    again = Mind("Rook", "", "http://x", FakeHTTP("{}"), tmp_path / "memory.json")
    again.social = body2
    again.see({"tick": 1, "self": {"x": 0, "y": 0, "inventory": {}}})
    assert body2.home == (12, -4) and again.home == (12, -4)          # handed back
    body2.home = None                                                 # the body gives it up (no room there): kept so
    again.see({"tick": 2, "self": {"x": 0, "y": 0, "inventory": {}}})
    assert body2.home is None and again.home is None


def test_the_planner_can_aim_at_its_home_and_sees_what_it_lacks(tmp_path):
    env, at, obs = hut({"wall", "door"})
    m = Mind("Rook", "", "http://x", FakeHTTP(PLAN_JSON), tmp_path / "memory.json")
    m.social, m.now.items = SimpleNamespace(home=at), {"bed", "door", "wood_wall"}
    m.see(obs)
    asyncio.run(m.think(obs))
    assert m.aims == ["home", "bed"], m.aims
    facts = m.facts(obs)
    assert f"home (it lacks {', '.join(f'{n:g} {k}' for k, n in home.lacks(obs, at).items())})" in facts
    assert "Your home right here: closed" in facts


def test_a_players_day_night_falls_and_its_home_and_bed(tmp_path):
    """(#15) From five minutes before night: how long until night (or dawn), where its home is, its bed there."""
    from nexel_worlds.sim.constants import DAY_TICKS, TICK_HZ
    _, at, obs = hut({"wall", "door", "campfire"})
    day = DAY_TICKS * 10
    obs = {**obs, "tick": day + int(.3 * DAY_TICKS)}                       # morning: nothing to say
    assert home.day(obs, at) is None
    obs["tick"] = day + int(.75 * DAY_TICKS) - 2 * 60 * TICK_HZ           # two minutes before night
    assert home.day(obs, at) == ("Night falls in 2 min: glooms come out; your home is right here, with no bed yet: aim for one, "
                                 "and sleep in it (a bed is where you wake after dying).")
    obs["tick"] = day + int(.9 * DAY_TICKS)
    assert home.day(obs, at).startswith("It is night: glooms are out, dawn in 2 min")
    assert home.day(obs, None).endswith("you have no home to go to: a bed is where you wake after dying.")
    _, at, obs = hut({"wall", "door", "campfire", "bed"})
    obs["tick"] = day + int(.9 * DAY_TICKS)
    assert "with a bed (" in home.day(obs, at)
    m = Mind("Rook", "", "http://x", FakeHTTP("{}"), tmp_path / "memory.json")
    m.social = SimpleNamespace(home=at)
    m.see(obs)
    assert "It is night: glooms are out" in m.facts(obs)


def test_the_reading_is_what_the_line_says():
    """told() words reading(): the brain view shows the reading, the mind the line, one reading."""
    _, at, obs = hut({"wall", "door", "campfire"})
    r = home.reading(obs, at)
    assert home.told(obs, r=r) == home.told(obs, at)
    assert r["at"] == list(at) and not r["far"] and r["verdict"]["of"] == 6 and set(r["verdict"]["checks"]) >= {"closed", "bed"}
    assert r["closed"] and "chest" in r["sense"]["failed"] and "roof" in r["looks"]["failed"] and r["lacks"] == home.lacks(obs, at)



def test_the_build_goal_ends_graded_by_how_the_home_stands(tmp_path):
    """The planner's build: while it lasts, the goal says how the home stands; when it ends (nothing left to lay, or
    another goal set), the next facts tell it graded by the judge's v1, and it is tallied done at 5 of 6 or more."""
    import numpy as np
    from nexel_agent.rl.actions import ACTIONS
    _, at, obs = hut({"wall", "door", "campfire"})
    m = Mind("Rook", "", "http://x", FakeHTTP('{"goal": "build"}'), tmp_path / "memory.json")
    m.social = SimpleNamespace(home=at)
    m.see(obs)
    asyncio.run(m.think(obs))
    assert m.building
    assert "Your goal now: build your home: it stands at 4/6, lacking a roof, a bed." in m.facts(obs)
    mask = np.ones(len(ACTIONS), bool)
    mask[next(k for k, a in enumerate(ACTIONS) if a[0] == "build")] = False
    m.steer(3, mask, 0.0)
    facts = m.facts(obs)
    assert "Your last goal: build your home: it stands at 4/6, lacking a roof, a bed; nothing more it can lay" in facts
    assert "build your home: 0 of 1" in facts and "You have no goal now." in facts
    _, at, obs = hut({"wall", "door", "campfire", "bed"})
    m.social.home = at
    m.see(obs)
    m.apply({"goal": "build"})
    m.apply({"goal": "gather", "item": "wood"})                   # (another goal: the building ends there)
    facts = m.facts(obs)
    assert "Your last goal: build your home: it stands at 5/6, lacking a roof; you set another goal." in facts, facts
    assert "build your home: 1 of 2" in facts


def test_a_build_left_for_another_goal_is_set_aside_as_a_goal_is(tmp_path):
    """#155: a goal left before it is done goes on the agenda (GOALS_DOC, rl/agenda.py), but the planner's build is no
    goal the body knows (its goal is free while it steers), so a build left undone was forgotten. Now it is set aside
    with how the home stood, told in the facts; set again, it comes off. A build left done (5 of 6) is not set aside."""
    _, at, obs = hut({"wall", "door", "campfire"})
    m = Mind("Rook", "", "http://x", FakeHTTP("{}"), tmp_path / "memory.json")
    m.social = SimpleNamespace(home=at)
    m.see(obs)
    m.apply({"goal": "build"})
    m.facts(obs)                                                  # (as think: the planner reads its facts, then sets)
    m.apply({"goal": "gather", "item": "wood"})
    saved = m.agenda.saved()
    assert [(x["kind"], x["how"]) for x in saved] == [("build", "it stands at 4/6, lacking a roof, a bed")], saved
    facts = m.facts(obs)
    assert "Goals you set aside, yours to go back to or let go: build (" in facts, facts
    m.apply({"goal": "build"})
    assert not [x for x in m.agenda.saved() if x["kind"] == "build"], m.agenda.saved()
    _, at, obs = hut({"wall", "door", "campfire", "bed"})
    m.social.home = at
    m.see(obs)
    m.facts(obs)
    m.apply({"goal": "gather", "item": "wood"})
    assert not [x for x in m.agenda.saved() if x["kind"] == "build"], m.agenda.saved()


def test_a_wall_is_read_from_what_the_game_shows_not_from_what_the_body_laid():
    """#220: Seen took a wall from up_laid, the blocks the body remembers laying. A wall broken since still read as
    standing, and one it did not lay (a roof over it hides it) as none. Now its tile is a wall where the game's built
    layer reaches down to the wall's first layer over the floor and the heights layer up to its last."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    a, sim = env.a, env.sim
    x, y = a.x + 1, a.y + 1
    lv = sim.world.level(x, y)
    env.social.home = (a.x + 2, a.y + 2)
    seen = home.Seen(env.look(), env.social)
    assert seen.floor is not None and not seen.walled(x, y)
    env.social.up_laid = {(x, y, seen.floor + h, "block") for h in (1, 2)}      # (remembered laid, never there)
    assert not home.Seen(env.look(), env.social).walled(x, y)
    for h in (1, 2):
        sim.set_block(x, y, lv + h, "plank")
    env.social.up_laid = set()                                                  # (laid by another hand: not remembered)
    assert home.Seen(env.look(), env.social).walled(x, y)
    sim.set_block(x, y, lv + 2, None)                                           # (broken since: one block is no wall)
    assert not home.Seen(env.look(), env.social).walled(x, y)


def test_block_reads_a_wall_under_a_roof_from_the_game_not_from_what_was_laid():
    """#220 (review of #240): through Seen.block, a tile of two blocks with a roof block over them reads as a wall
    though none was remembered laid; with none built there it reads none."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    a, sim = env.a, env.sim
    x, y = a.x + 1, a.y + 1
    lv = sim.world.level(x, y)
    env.social.home, env.social.up_laid = (a.x + 2, a.y + 2), set()
    assert home.Seen(env.look(), env.social).block(x, y) == "none"
    for h in (1, 2):
        sim.set_block(x, y, lv + h, "plank")
    sim.set_block(x, y, lv + 3, "stone_block")                                     # (its roof over the wall)
    assert home.Seen(env.look(), env.social).block(x, y) == home.WALL_OF["plank"]
