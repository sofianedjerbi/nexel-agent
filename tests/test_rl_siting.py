"""Where to live is the planner's (#150 item 5): the places in view are told, it chooses one; a home far off or dug
into is told, not given up by code. With no planner (the sim), the nearest, as before."""

import re

from nexel_agent.rl.actions import GROUND_CH, STEP, tool_for
from nexel_agent.rl.build import HUT, next_step
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.siting import SHOWN, choose, told
from test_rl_build import flat_round


def _env():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    flat_round(env, 8)
    env.social.home = None
    env.obs = env.look()
    return env


def test_the_planner_is_told_the_places_and_its_choice_is_where_it_builds():
    env, s = _env(), None
    s = env.social
    s.site = None                                                  # (live: the planner's to choose)
    assert choose(env.obs, s, GROUND_CH, HUT, frozenset()) is None and s.site_wait == "choose"
    assert 1 <= len(s.site_options) <= SHOWN
    line = told(env.obs, s)
    assert line.startswith("Places to build: place 1 (") and f'"site": the place\'s number, 1 to {len(s.site_options)}' in line, line
    assert not re.search(r"\b\d+\. \d", line), line          # (#222: '1. 9 tiles E' read as place 9)
    s.site = len(s.site_options)                                   # (it chooses the last told)
    want = tuple(s.site_options[-1][:2])
    assert choose(env.obs, s, GROUND_CH, HUT, frozenset()) == want and s.site_wait is None


def test_the_build_verb_waits_for_the_choice_and_never_sites_by_itself():
    env = _env()
    env.social.site = None
    assert next_step(env.obs, env.social, ground_ch=GROUND_CH, tool_for=tool_for, dirs=STEP) is None
    assert env.social.home is None and env.social.site_wait == "choose"


def test_with_no_planner_the_nearest_exactly_as_site_chose_it():
    from nexel_agent.rl.site import site
    env = _env()
    assert env.social.site == "nearest"
    assert choose(env.obs, env.social, GROUND_CH, HUT, frozenset()) == site(env.obs, GROUND_CH, HUT, frozenset())


def test_live_memory_waits_for_the_planner_even_through_the_mask():
    from nexel_agent.rl.actions import legal
    from nexel_agent.rl.social import SocialMemory
    assert SocialMemory("Rook", ("wood",)).site == "nearest"        # (no planner: nearest; live with one: None)
    env = _env()
    env.social.site = None
    legal(env.obs, "S", env.social)                                  # (the mask asks the build verb every step)
    assert env.social.home is None and env.social.site_wait == "choose"


def test_a_number_counts_only_against_the_list_it_was_told_and_the_places_are_distinct():
    env = _env()
    s = env.social
    s.site = 1                                                       # (said before any list: no blind pick)
    assert choose(env.obs, s, GROUND_CH, HUT, frozenset()) is None and s.site is None
    assert choose(env.obs, s, GROUND_CH, HUT, frozenset()) is None and s.home is None
    feet = [{(x + dx, y + dy) for dx, dy in HUT.clear} for x, y, _ in s.site_options]
    assert all(not a & b for i, a in enumerate(feet) for b in feet[i + 1:])   # (no two overlap)
    told(env.obs, s)                                                 # (the list shown to the planner)
    s.site = 9                                                       # (out of range: told)
    assert choose(env.obs, s, GROUND_CH, HUT, frozenset()) is None
    assert s.site_wait.startswith("no place 9 free: choose 1 to") and "No place 9" in told(env.obs, s)


def test_a_home_far_off_is_told_not_given_up_and_home_walks_there():
    env = _env()
    s = env.social
    s.site, s.home = None, (env.a.x + 400, env.a.y)                # (far: past FAR)
    assert next_step(env.obs, s, ground_ch=GROUND_CH, tool_for=tool_for, dirs=STEP) is None
    assert s.home == (env.a.x + 400, env.a.y) and s.site_wait == "far" and "Your home is far off" in told(env.obs, s)
    s.rest = True                                                  # (the planner's goal home: it walks there)
    step = next_step(env.obs, s, ground_ch=GROUND_CH, tool_for=tool_for, dirs=STEP)
    assert step is not None and step[0] in ("move_to", "step") and s.home == (env.a.x + 400, env.a.y), step
    assert s.site_wait is None and told(env.obs, s) is None          # (on its way home: no longer told far)



def test_the_list_stays_while_the_body_walks_and_the_pick_is_the_place_it_was_shown():
    env = _env()
    s = env.social
    s.site = None
    choose(env.obs, s, GROUND_CH, HUT, frozenset())
    first = list(s.site_options)
    told(env.obs, s)
    for step in range(1, 7):                                         # (it walks east while the planner thinks)
        env.a.x += 1
        env.obs = env.look()
        choose(env.obs, s, GROUND_CH, HUT, frozenset())
        assert s.site_options == first, (step, s.site_options, first)
    s.site = 2
    assert choose(env.obs, s, GROUND_CH, HUT, frozenset()) == tuple(first[1][:2])


def test_a_place_told_gone_at_the_west_edge_of_the_view_is_told_anew():
    from nexel_agent.rl.chars import VIEW_R
    env = _env()
    s = env.social
    s.site = None
    choose(env.obs, s, GROUND_CH, HUT, frozenset())
    first = list(s.site_options)
    x, y, _ = first[0]
    x0, y0, _, _ = HUT.box()
    env.a.x = x + x0 + VIEW_R - 1                                  # (it walked east: the place's west side at the view's
    env.sim.set_tile(x + x0 + 1, y + y0 + 1, block="rock")         # edge, where site() still judges it; a rock on it since)
    env.obs = env.look()
    choose(env.obs, s, GROUND_CH, HUT, frozenset())
    assert (x, y) not in [p[:2] for p in s.site_options or []], (x, y, s.site_options)


def test_each_place_told_names_the_nearest_wood_stone_and_water_in_view_from_it():
    from nexel_agent.rl.facts import compass
    env = _env()
    s = env.social
    s.site = None
    choose(env.obs, s, GROUND_CH, HUT, frozenset())
    (x, y, _), *_ = s.site_options
    sx, sy = HUT.ground[0]
    fx, fy = x + sx, y + sy                                        # (measured from its first floor tile, as ranked)
    for X in range(env.a.x - 10, env.a.x + 11):                   # (the view cleared of what gives wood or stone, and
        for Y in range(env.a.y - 10, env.a.y + 11):               # of water: only what is set below)
            if env.sim.world.get(X, Y)[1] or env.sim.world.get(X, Y)[0] != env.sim.world.get(fx, fy)[0]:
                env.sim.set_tile(X, Y, ground="grass", block="none")
    tree, rock = (fx + 4, fy - 1), (fx - 2, fy + 6)
    env.sim.set_tile(*tree, block="tree")
    env.sim.set_tile(*rock, block="rock")
    env.obs = env.look()
    line = told(env.obs, s)
    first = line.split("place 2")[0]
    want = f"wood {compass(tree[0] - fx, tree[1] - fy)}, stone {compass(rock[0] - fx, rock[1] - fy)}, no water in view"
    assert want in first, (want, line)


def test_each_place_told_names_the_nearest_person_and_door_or_bed_not_its_own():
    from nexel_agent.rl.facts import compass
    from nexel_agent.rl.siting import near
    env = _env()
    s = env.social
    s.site = None
    choose(env.obs, s, GROUND_CH, HUT, frozenset())
    (x, y, _), *_ = s.site_options
    sx, sy = HUT.ground[0]
    fx, fy = x + sx, y + sy
    door, bed = (fx - 5, fy + 1), (fx + 2, fy - 7)
    env.sim.set_tile(*door, block="door")
    env.sim.set_tile(*bed, block="bed")
    env.obs = env.look()
    me = env.obs["self"]
    env.obs["entities"] = [{"kind": "agent", "name": "Mira", "dx": fx + 3 - me["x"], "dy": fy + 3 - me["y"]},
                           {"kind": "agent", "name": "Bob", "dx": fx - 8 - me["x"], "dy": fy - me["y"]},
                           {"kind": "tusker", "dx": fx + 1 - me["x"], "dy": fy - me["y"]}]
    line = told(env.obs, s).split("place 2")[0]
    want = f"Mira {compass(3, 3)}, a door or bed {compass(door[0] - fx, door[1] - fy)}"
    assert want in line, (want, line)
    s.home = (door[0] - 1, door[1] - 3)                            # (its own home's door: not another's)
    s.home = s.home if door in __import__("nexel_agent.rl.build", fromlist=["own"]).own(s) else None
    assert s.home is not None, "the door is not on its own home's tiles: the test's own geometry"
    got = near(env.obs, fx, fy, s)
    assert f"a door or bed {compass(bed[0] - fx, bed[1] - fy)}" in got, got


def test_a_wide_builds_place_told_gone_where_it_is_judged_is_not_picked():
    """A build wider than the view is judged on what of it is in view (site.py site); the place told is checked
    again there when its number is picked: a rock on it since, it is no longer free (#166)."""
    from nexel_agent.rl.plan import of_pieces
    from test_rl_build import flat_round
    wide = of_pieces([(dx, dy, "floor") for dx in range(22) for dy in range(2)], [(0, 0)])
    env = _env()
    flat_round(env, 10)
    env.social.plan = wide
    s = env.social
    s.site = None
    choose(env.obs, s, GROUND_CH, wide, frozenset())
    assert s.site_options, "no place for the wide build in view"
    told(env.obs, s)
    x, y, _ = s.site_options[0]
    env.sim.set_tile(x + 1, y, block="rock")                         # (on its tiles in view: judged, not free)
    env.obs = env.look()
    s.site = 1
    got = choose(env.obs, s, GROUND_CH, wide, frozenset())
    assert got is None and s.site_wait == "that place is no longer free", (got, s.site_wait, s.site_options)


def test_a_number_before_the_list_was_shown_picks_nothing():
    env = _env()
    s = env.social
    s.site = None
    choose(env.obs, s, GROUND_CH, HUT, frozenset())                  # (a list made, not yet in its facts)
    s.site = 1
    assert choose(env.obs, s, GROUND_CH, HUT, frozenset()) is None and s.home is None
