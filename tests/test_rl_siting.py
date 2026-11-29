"""Where to live is the planner's (#150 item 5): the places in view are told, it chooses one; a home far off or dug
into is told, not given up by code. With no planner (the sim), the nearest, as before."""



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
    env.obs = env.sim.observe(env.a)
    return env


def test_the_planner_is_told_the_places_and_its_choice_is_where_it_builds():
    env, s = _env(), None
    s = env.social
    s.site = None                                                  # (live: the planner's to choose)
    assert choose(env.obs, s, GROUND_CH, HUT, frozenset()) is None and s.site_wait == "choose"
    assert 1 <= len(s.site_options) <= SHOWN
    line = told(env.obs, s)
    assert line.startswith("Places to build in view: 1. ") and '"site": its number' in line, line
    s.site = len(s.site_options)                                   # (it chooses the last told)
    want = tuple(s.site_options[-1][:2])
    assert choose(env.obs, s, GROUND_CH, HUT, frozenset()) == want and s.site_wait is None


def test_the_build_verb_waits_for_the_choice_and_never_sites_by_itself():
    env = _env()
    env.social.site = None
    assert next_step(env.obs, env.social, ground_ch=GROUND_CH, tool_for=tool_for, dirs=STEP) is None
    assert env.social.home is None and env.social.site_wait == "choose"


def test_with_no_planner_the_nearest_as_before():
    env = _env()
    assert env.social.site == "nearest"
    assert choose(env.obs, env.social, GROUND_CH, HUT, frozenset()) is not None


def test_a_home_far_off_is_told_not_given_up_and_home_walks_there():
    env = _env()
    s = env.social
    s.site, s.home = None, (env.a.x + 400, env.a.y)                # (far: past FAR)
    assert next_step(env.obs, s, ground_ch=GROUND_CH, tool_for=tool_for, dirs=STEP) is None
    assert s.home == (env.a.x + 400, env.a.y) and s.site_wait == "far" and "Your home is far off" in told(env.obs, s)
    s.rest = True                                                  # (the planner's goal home: it walks there)
    step = next_step(env.obs, s, ground_ch=GROUND_CH, tool_for=tool_for, dirs=STEP)
    assert step is not None and step[0] in ("move_to", "step") and s.home == (env.a.x + 400, env.a.y), step

