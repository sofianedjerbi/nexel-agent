"""Its bed, slept in (#135, wave 1): once its home is laid, the build verb's last step lies in the bed, so it wakes
there after dying (the showcase: a house with a bed never lain in; killed, Rook woke far from home)."""

from test_rl_project import HOUSE, run

from nexel_agent.rl.bed import slept


def test_a_home_laid_whole_ends_with_its_bed_where_it_wakes():
    env, left, n = run(HOUSE, 306, 1500)
    assert not left, (n, left[:4])
    hx, hy = env.social.home
    bed = next((hx + dx, hy + dy) for dx, dy, _, p in env.social.plan.cells if p == "bed")
    assert env.a.spawn and tuple(env.a.spawn[:2]) == bed, (env.a.spawn, bed)
    assert slept(env.obs, *bed)


def test_it_lies_in_its_bed_once_and_not_again():
    env, left, n = run(HOUSE, 306, 1500)
    env2, _, n2 = run(HOUSE, 306, n + 50)
    assert n2 == n                                       # (slept, the build verb has nothing left: the project ends)


def test_the_planner_sends_it_home_and_the_body_goes_by_the_build_verb():
    """A goal "home" (back home: what it lacks finished, its bed lain in - before night, or far off): the body's action
    is the build verb, as for "build", which walks it home from afar (rl/build.py) and ends lying in its bed."""
    import asyncio

    import numpy as np
    from test_rl_mind import OBS, FakeHTTP, tmp_path_factory

    from nexel_agent.rl.actions import ACTIONS
    from nexel_agent.rl.mind import GOALS_DOC, Mind
    assert "home (back to your home" in GOALS_DOC
    b = next(k for k, a in enumerate(ACTIONS) if a[0] == "build")
    m = Mind("Rook", "a quiet player", "http://x", FakeHTTP('{"goal": "home"}'), tmp_path_factory())
    m.now.see(OBS)
    m.see(OBS)
    asyncio.run(m.think(OBS))
    assert m.building and m.steer(3, np.ones(len(ACTIONS), bool), 0.0) == b
