"""Scenario benchmark: the body on tasks other than building, in the game's simulator, from an empty pack, the
goal set as the language model sets it live. Two controllers on the same seeds (paired):

    learned   the shipped policy (models/rook.npz) chooses every action, the goal in its input, as live
    skills    the goal's verb (pursue: gather, craft) whenever it has a step; the policy otherwise

A run succeeds when the goal is done within the decision budget, read from the pack (gather: n more of the item;
craft: one made). Building runs through the project executor (rl/project.py). Reports the success share with a
Wilson 95% interval and the decisions to success (median), per scenario and controller.

    PYTHONPATH=src nice -n 10 .venv/bin/python tools/scenarios.py [--seeds 10] [--first 1000] [--budget 600] [--out scenarios.json]
"""

import argparse
import functools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexel_agent.rl.core import SimEnv                       # noqa: E402
from nexel_agent.rl.goals import Goal                        # noqa: E402
from nexel_agent.rl.npolicy import NumpyPolicy                # noqa: E402
from nexel_agent.rl.project import BUILD, OWN, PURSUE, Project, played    # noqa: E402

POLICY = Path(__file__).resolve().parents[1] / "models" / "rook.npz"
SCENARIOS = {                                  # name: (goal kind, item, how many more in the pack)
    "gather wood": ("gather", "wood", 10), "gather stone": ("gather", "stone", 10),
    "gather fiber": ("gather", "fiber", 5), "gather berries": ("gather", "berries", 5),
    "craft workbench": ("craft", "workbench", 1), "craft axe": ("craft", "axe", 1),
    "craft bed": ("craft", "bed", 1), "craft door": ("craft", "door", 1),
}
HOUSE = {"width": 3, "depth": 3, "door": "south", "roof": {"style": "gable"},
         "furniture": {"bed": [0, 0], "campfire": [2, 0], "chest": [0, 2], "chair": [2, 2]}}


def env_for(seed):
    env = SimEnv(ep_ticks=10 ** 7, roam=0, rivals=0)
    env.reset(seed)
    env.folk = []
    env.goals = SimpleNamespace(goal=None, step=lambda *a: 0, draw=lambda *a, **k: None, counts={})
    env.a.inventory.clear()
    env.obs = env.look()
    return env


def run_goal(pol, kind, item, n, seed, controller, budget):
    env, rng = env_for(seed), np.random.default_rng(seed)
    env.goals.goal = Goal(kind, item, None, env.obs["tick"], 0)
    env.goals.goal.look = controller.startswith("skills")          # (as the live mind sets it: rl/mind.py apply)
    env.goals.goal.by_home = env.goals.goal.look and kind == "craft"
    for d in range(1, budget + 1):
        enc = env.encoded()
        mask = enc["mask"]
        if controller == "skills+own":                     # (as live: what it chooses among, its own acts stand)
            hitter = env.social.hitter(env.obs)
            goal = env.goals.goal if env.goals else None
            chose = pol.act(enc, rng, played(mask, goal, env.hurt > 0 and hitter is not None, env.hurt > 0 or hitter is not None))
            i = chose if OWN[chose] or not mask[PURSUE] else PURSUE
        else:
            i = PURSUE if controller == "skills" and mask[PURSUE] else pol.act(enc, rng, mask)
        env.step(i)
        if env.a.inventory.get(item, 0) >= n:
            return d
        if env.a.hp <= 0 or getattr(env.a, "deaths", 0):
            return None
    return None


def run_build(seed, budget):
    from nexel_agent.rl.build import laid_by, plan_of
    from nexel_agent.rl.dug import design_of
    from nexel_agent.rl.plan import of_structure
    env = env_for(seed)
    env.social.plan = of_structure(design_of(HOUSE))
    p = Project()
    for d in range(1, budget + 1):
        a = p.act(env.obs, env.social, bool(env.encoded()["mask"][BUILD]))
        if a is None:
            break
        env.goals.goal = a[1]
        env.step(a[0])
    if env.social.home is None:
        return None
    plan = plan_of(env.social)
    return d if all(laid_by(env.obs, env.social, plan)(c) for c in plan.cells) else None


LIT = {**HOUSE, "furniture": {**HOUSE["furniture"], "torch": [1, 0]}}


def _project(env, budget):
    """The project executor (rl/project.py) on its home's plan until done or the budget: the decisions taken."""
    p = Project()
    for d in range(1, budget + 1):
        a = p.act(env.obs, env.social, bool(env.encoded()["mask"][BUILD]))
        if a is None:
            return d
        env.goals.goal = a[1]
        env.step(a[0])
    return budget


def _whole(env):
    from nexel_agent.rl.build import laid_by, plan_of
    plan = plan_of(env.social)
    return env.social.home is not None and all(laid_by(env.obs, env.social, plan)(c) for c in plan.cells)


def run_home(seed, budget, spec=HOUSE, pack=None, rest=False):
    """A home from `pack` (empty: everything gathered, mined, made): the env and the decisions, or None if not whole.
    rest: the planner's goal is home (its bed lain in once laid), not build."""
    from nexel_agent.rl.dug import design_of
    from nexel_agent.rl.plan import of_structure
    env = env_for(seed)
    env.social.plan, env.social.rest = of_structure(design_of(spec)), rest
    env.a.inventory.update(pack or {})
    env.obs = env.look()
    d = _project(env, budget)
    return env, (d if _whole(env) else None)


def run_lit(seed, budget):
    """The lit home (#135): whole, its torch hung on a wall (the game's torch_n/e/s/w), its campfire outside the door."""
    from nexel_agent.rl.structure import Structure
    env, d = run_home(seed, budget, LIT)
    if d is None:
        return None
    hx, hy = env.social.home
    s, w = Structure(LIT), env.sim.world
    torch = [w.block(hx + x, hy + y) for (x, y), t in s.storeys[0].items() if t == "torch"]
    fire = [w.block(hx + x, hy + y) for (x, y) in s.yard]
    return d if torch and all(t.startswith("torch_") for t in torch) and fire == ["campfire"] else None


def run_bed(seed, budget):
    """Its bed lain in, once its home stands: the game's spawn is the bed (it wakes there after dying)."""
    env, d = run_home(seed, budget, rest=True)                 # (the planner sends it home)
    if d is None:
        return None
    hx, hy = env.social.home
    bed = next((hx + x, hy + y) for x, y, _, p in env.social.plan.cells if p == "bed")
    return d if env.a.spawn and tuple(env.a.spawn[:2]) == bed else None


def run_chest(seed, budget):
    """Its home laid from a full pack (120 wood, 60 stone, 30 fiber), then the planner's store: all its wood but 16
    in its chest."""
    from nexel_agent.rl.actions import built
    KEEP = 16
    env, d = run_home(seed, budget, pack={"wood": 120, "stone": 60, "fiber": 30})
    if d is None:
        return None
    env.social.store = ("wood", KEEP)
    for _ in range(200):
        if built(env.obs, env.social) is None:
            break
        env.step(BUILD)
        d += 1
    hx, hy = env.social.home
    X, Y = next((hx + x, hy + y) for x, y, _, p in env.social.plan.cells if p == "chest")
    kept = env.sim.world.meta.get((X, Y), {}).get("items", {})
    return d if kept.get("wood") and env.a.inventory.get("wood", 0) == KEEP else None


def run_mine(seed, budget, n=4):
    """Coal out of the stone, from the surface with a wooden pickaxe (rl/mine.py): n coal in the pack."""
    env = env_for(seed)
    env.a.inventory.update({"wood_pickaxe": 1})
    env.obs = env.look()
    for d in range(1, budget + 1):
        g = Goal("gather", "coal", None, env.obs["tick"], env.a.inventory.get("coal", 0))
        g.look = True
        env.goals.goal = g
        env.step(PURSUE)
        if env.a.inventory.get("coal", 0) >= n:
            return env, d
    return env, None


def run_climb(seed, budget):
    """Its coal mined, back up its own mine to its home on the land (the walk, or steps cut up): decisions to the
    height it began at."""
    env, d = run_mine(seed, 1500)
    if d is None:
        return None
    top, (fx, fy) = env.social.mine_top, env.social.mine_from
    env.social.home = (fx + 3, fy + 3)
    for k in range(1, budget + 1):
        if env.sim.height(env.a) >= top:
            return k
        env.step(BUILD)
    return None


def run_pile(seed, budget):
    """Killed carrying 40 stone blocks, 12 wood and an axe, woken 9 tiles off, the planner's goal fetch: all of it
    taken back up."""
    env = env_for(seed)
    a = env.a
    a.inventory.update({"stone_block": 40, "wood": 12, "axe": 1})
    env.obs = env.look()
    env.social.see(env.obs)
    fell = (a.x, a.y)
    env.sim.kill_agent(a, "bitten", None)
    a.x, a.y = fell[0] + 9, fell[1] + 4
    env.obs = env.look()
    env.social.see(env.obs)
    env.social.fetch = True                                  # (the planner's goal: back for its things)
    for d in range(1, budget + 1):
        if a.inventory.get("stone_block") == 40 and a.inventory.get("axe") == 1:
            return d
        env.step(BUILD)
    return None


HOME = {                                       # name: (run, budget): the home and its skills (#135), the project's
    "build house from nothing": (lambda s, b: run_home(s, b)[1], 4000),
    "lit house from nothing": (run_lit, 5000),
    "sleep in its bed": (run_bed, 4000),
    "store in its chest": (run_chest, 4000),
    "mine coal": (lambda s, b: run_mine(s, b)[1], 1500),
    "climb out of its mine": (run_climb, 400),
    "take back its pile": (run_pile, 80),
    **{f"{v} {item.replace('_', ' ')}": (lambda s, b, item=item: run_goal(_policy(), "craft", item, 1, s, "skills", b), b)
       for v, item, b in (("smelt", "copper_ingot", 3000), ("craft", "copper_pickaxe", 4000), ("craft", "iron_sword", 3000),
                          ("craft", "copper_helmet", 3000))},     # (the gear ladder, #131: mined, smelted, made)
}


@functools.cache
def _policy():
    return NumpyPolicy(str(POLICY))


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def summary(ds):
    ok = [d for d in ds if d is not None]
    return {"success": len(ok), "of": len(ds), "wilson95": wilson(len(ok), len(ds)),
            "median_decisions": float(np.median(ok)) if ok else None, "runs": ds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--first", type=int, default=1000, help="the first seed: a fresh range once a fix was made on these")
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--out", default="scenarios.json")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    pol = _policy()
    seeds = [a.first + k for k in range(a.seeds)]
    out = {}
    for name, (kind, item, n) in SCENARIOS.items():
        if a.only and a.only not in name:
            continue
        out[name] = {c: summary([run_goal(pol, kind, item, n, s, c, a.budget) for s in seeds]) for c in ("learned", "skills", "skills+own")}
        print(name, {c: (v["success"], v["of"], v["median_decisions"]) for c, v in out[name].items()}, flush=True)
    if not a.only or "build" in a.only:
        out["build house"] = {"project": summary([run_build(s, 4000) for s in seeds])}
        print("build house", out["build house"]["project"]["success"], flush=True)
    for name, (run, budget) in HOME.items():
        if a.only and a.only not in name:
            continue
        out[name] = {"project": summary([run(s, budget) for s in seeds])}
        print(name, out[name]["project"]["success"], "of", len(seeds), out[name]["project"]["median_decisions"], flush=True)
    Path(a.out).write_text(json.dumps({"seeds": seeds, "budget": a.budget, "results": out}, indent=1))


if __name__ == "__main__":
    main()
