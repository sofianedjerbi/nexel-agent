"""The planner's build, end to end through the mind's drive (rl/building.py Building.drive, #155): a real Project from
an empty pack, the building kept on across the start where build is masked (nothing to lay yet: the material is
gathered first), the house standing whole at its end and the building ended then, not before. Each decision as the
live body makes it (rl/live.py _chosen): the policy's pick (here a noop), the game's mask, the drive, a gather or craft
goal's skill, and a look when the search asks the body a way (#362)."""

from types import SimpleNamespace

from rl_kit import body_look
from test_rl_mind import FakeHTTP

from nexel_agent.rl.actions import ACTIONS, legal
from nexel_agent.rl.build import laid_by, plan_of
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.dug import design_of
from nexel_agent.rl.mind import Mind
from nexel_agent.rl.plan import of_structure
from nexel_agent.rl.project import BUILD, LOOKS, PURSUE, Project

HOUSE = {"width": 3, "depth": 3, "door": "south", "roof": {"style": "gable", "eaves": "plank"},
         "furniture": {"bed": [0, 0], "campfire": [2, 0], "chest": [0, 2], "chair": [2, 2]}}
NOOP = ACTIONS.index(("noop", None, None))


def test_from_an_empty_pack_the_planners_build_stands_through_the_drive(tmp_path):
    env = SimEnv(ep_ticks=10 ** 7, roam=0, rivals=0)
    env.reset(7)
    env.folk = []
    env.goals = SimpleNamespace(goal=None, step=lambda *a: 0, draw=lambda *a, **k: None, counts={})
    env.social.plan = of_structure(design_of(HOUSE))
    env.a.inventory.clear()
    m = Mind("Rook", "", "http://x", FakeHTTP("{}"), tmp_path / "memory.json")
    m.social = env.social
    m.apply({"goal": "build"})
    assert m.building
    project, masked, kinds, n = Project(), 0, set(), 0
    for n in range(6000):
        obs = env.obs
        mask = legal(obs, env.facing, env.social, m.goal)
        masked += not mask[BUILD]
        i, goal = m.drive(project, NOOP, mask, 0.0, obs, env.social, m.goal)
        if ACTIONS[i][0] != "build" and goal is not None and goal.kind in ("gather", "craft") and mask[PURSUE]:
            i = PURSUE
        if ACTIONS[i][0] != "build" and mask[LOOKS].any():    # (a search asking a way: the stand-in body's look, #362)
            i = body_look(env)
        if not m.building:
            break
        kinds.add(ACTIONS[i][0])
        env.goals.goal = goal
        env.step(i)
    plan = plan_of(env.social)
    left = [c for c in plan.cells if not laid_by(env.obs, env.social, plan)(c)] if env.social.home else plan.cells
    state = f"step {n}, building {m.building}, ended {m.ended!r}, left {len(left)} {left[:6]}, pack {dict(env.a.inventory)}"
    assert masked > 0 and {"build", "pursue"} <= kinds, f"no masked start or no gathering: masked {masked}, {kinds}; {state}"
    assert env.social.home is not None and left == [], state
    assert not m.building and m.ended == "build your home: nothing more it can lay or make here now", state
