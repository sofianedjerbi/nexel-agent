"""#362: the way a search looks when none of what it is after is in view. It came from the world's tick (a way kept
600 ticks, then the next): qa2's home from (9, -15) placed 59 pieces from one start tick, 0 from another. Now the
body chooses it, from what it sees, as a player picks a way to go looking: a look action, kept for that search."""

import numpy as np

from nexel_agent.rl.actions import ACTIONS, legal, pursued, to_command
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.goals import Goal
from nexel_agent.rl.project import LOOKS, OWN, PURSUE, SEEK, Project, played

LOOK_E = ACTIONS.index(("look", "E", None))
LOOK_W = ACTIONS.index(("look", "W", None))


def _searching(item="fiber", r=80):
    """A body with nothing that gives `item` within r tiles, its goal to gather it, looking further (the planner's)."""
    from nexel_worlds.tiles import BLOCKS, PICKED
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, played=1)
    env.reset(5)
    env.folk = []
    sim, a = env.sim, env.a
    gives = {b.name for b in BLOCKS if item in b.drops}
    gives |= {n for n, (p, *_) in PICKED.items() if p in gives}
    for x in range(a.x - r, a.x + r + 1):
        for y in range(a.y - r, a.y + r + 1):
            if sim.world.block(x, y) in gives:
                sim.set_tile(x, y, block="none")
    env.obs = env.look()
    g = Goal("gather", item, None, env.obs["tick"], 0)
    g.look = True
    env.goals.goal = g
    return env, g


def test_the_way_a_search_looks_is_not_the_worlds_tick():
    """The same body, the same land, the same memory, a look 600 ticks apart: the same step. (Red before #362: east
    at one tick, south at the next.)"""
    env, g = _searching()
    steps = []
    for tick in (0, 600, 1200, 1800):
        obs = {**env.obs, "tick": tick}
        steps.append(pursued(obs, g, env.social))
    assert all(s == steps[0] for s in steps), steps


def test_with_no_way_chosen_the_search_asks_the_body_and_its_look_is_kept_for_that_search():
    env, g = _searching()
    m = env.mask(g)
    state = f"mask {m.nonzero()[0].tolist()}, seek {env.social.__dict__.get('seek')}"
    assert not m[PURSUE] and m[LOOKS].all() and not (m & ~(OWN | LOOKS)).any(), state   # (its own acts or a look)
    x0 = env.a.x
    env.step(LOOK_W)                                         # (the body's choice: west)
    assert env.social.headings.get("fiber") == (-1, 0), env.social.headings
    for _ in range(4):                                       # (the search goes on that way, the skill's own steps)
        m = env.mask(g)
        assert m[PURSUE] and not m[LOOKS].any(), (env.a.x, env.a.y, m.nonzero()[0].tolist())
        assert to_command(PURSUE, env.obs, env.facing, env.social, g)[1]["x"] < env.a.x
        env.step(PURSUE)
    assert env.a.x < x0 - 20, (x0, env.a.x)


def test_a_way_chosen_for_one_search_is_not_another_searchs():
    """A look chosen while seeking fiber is fiber's: a search for stone asks its own way."""
    env, g = _searching()
    env.mask(g)
    env.step(LOOK_E)
    stone = Goal("gather", "stone", None, env.obs["tick"], 0)
    stone.look = True
    env.social.sources = {}
    m = legal(env.obs, env.facing, env.social, stone)
    if not m[PURSUE]:                                        # (stone in view here: dug, the look is not asked)
        assert env.social.seek == "stone" and m[LOOKS].all(), env.social.seek
    assert env.social.headings.get("fiber") == (1, 0), env.social.headings


def test_found_in_view_the_next_search_asks_again():
    env, g = _searching()
    env.mask(g)
    env.step(LOOK_E)
    bush = (env.a.x + 3, env.a.y)
    env.sim.set_tile(*bush, block="berry_bush")
    env.obs = env.look()
    env.mask(g)
    assert "fiber" not in env.social.__dict__.get("headings", {}), env.social.headings


def test_the_builds_search_asks_the_body_its_way_and_the_body_answers_with_a_look():
    """Live, a home lacking stone with none in view: the project's search asks the body (SEEK); Building.drive lets its
    pick stand, and the next choice is among its own acts and the looks (rl/project.py played) - qa2's home."""
    from types import SimpleNamespace
    from nexel_agent.rl.building import Building
    from nexel_agent.rl.dug import design_of
    from nexel_agent.rl.plan import of_structure
    env, _ = _searching("stone")
    env.social.plan = of_structure(design_of({"width": 3, "depth": 3, "door": "south", "roof": {"style": "gable"},
                                              "material": "stone"}))
    env.social.home = (env.a.x, env.a.y)
    p = Project()
    a = p.act(env.obs, env.social, False)
    if a != SEEK:                                            # (another of its lacks gathered first: seek stone alone)
        p.item, p.until = "stone", 99
        a = p.act(env.obs, env.social, False)
    assert a == SEEK, a
    b = SimpleNamespace(building=True, stop_building=lambda *a, **k: (_ for _ in ()).throw(AssertionError(a)))
    i, goal = Building.drive(b, p, LOOK_W, None, 0.0, env.obs, env.social, None)
    assert i == LOOK_W, i                                    # (its pick stands: the building goes on)
    m = legal(env.obs, env.facing, env.social, None)
    assert m[LOOKS].all() and (played(m, None, False, False) == (m & (OWN | LOOKS))).all()
    assert np.array_equal(LOOKS.nonzero()[0], np.array([ACTIONS.index(("look", d, None)) for d in "NESW"]))


def test_an_axes_two_searches_each_keep_their_own_way():
    """#362, seed 1005015 (r78, live-like): craft axe, its stone and the stone block that stone is made of searched in
    turn, one way kept for both - each search found the other's way and asked again, 88 asks in 116 decisions though
    every walk went a view on. Each item keeps the way chosen for it: none is asked a way twice (the wood
    the bench takes is a new search, its own ask)."""
    from nexel_worlds.tiles import BLOCKS
    env, _ = _searching("stone")
    sim, a = env.sim, env.a
    gives = {b.name for b in BLOCKS if {"stone", "stone_block"} & set(b.drops)}
    for x in range(a.x - 60, a.x + 61):
        for y in range(a.y - 60, a.y + 61):
            if sim.world.block(x, y) in gives:
                sim.set_tile(x, y, block="none")
    a.inventory.update({"wood": 3, "fiber": 2})
    g = Goal("craft", "axe", None, env.obs["tick"], 0, until=10 ** 12)
    g.look = True
    env.goals.goal = g
    env.obs = env.look()
    asked = []
    for k in range(12):
        m = env.mask(g)
        asked.append(env.social.__dict__.get("seek"))
        env.step(LOOK_E if m[LOOKS].any() and not m[PURSUE] else PURSUE)
    items = [s for s in asked if s is not None]
    assert len(items) == len(set(items)), f"an item asked again: {asked}, ways kept {env.social.__dict__.get('headings')}"


def test_the_ways_shut_for_the_search_are_facts_it_sees():
    """#362, #399 (C): in a pocket the body picked a way already refused 54% of the time - it was never told which.
    The four looks' ways, each 1 when its view's walk goes where this search already found no way (site.py no_way),
    0 when open; all 0 when no search asks. Facts, not a pick (#150). After every slot r78 reads: its vec unchanged."""
    from nexel_agent.rl.encode import SHUT, V6, VEC, encode
    from nexel_agent.rl.pursue import looked
    from nexel_agent.rl.site import no_way
    env, g = _searching()
    env.mask(g)                                               # (the search asks a way)
    assert env.social.seek == "fiber"
    assert SHUT == 4, SHUT
    assert V6 + SHUT + len(ACTIONS) - 244 == VEC, VEC
    v = env.encoded()["vec"]
    assert not v[V6:V6 + SHUT].any(), v[V6:V6 + SHUT]
    east = looked(env.obs, (1, 0), None)[1]                   # (where a look east walks: refused there)
    no_way(env.social).add((east["x"], east["y"]))
    v = env.encoded()["vec"]
    assert list(v[V6:V6 + SHUT]) == [0, 1, 0, 0], list(v[V6:V6 + SHUT])
    env.social.seek = None
    old = encode(env.obs, goal=g)["vec"]
    assert not old[V6:V6 + SHUT].any() and len(old) == VEC
