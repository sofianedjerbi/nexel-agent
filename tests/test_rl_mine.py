"""Mining (#131): coal out of the land's stone, by the gather skill alone - a stairway down into the stone, a tunnel
on till coal shows in its walls, the coal beside it dug, the seen one tunnelled to (rl/mine.py)."""

from types import SimpleNamespace

import pytest

from nexel_agent.rl.actions import ACTIONS, pursued
from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.goals import Goal
from nexel_agent.rl.mine import pick_for
from nexel_agent.rl.stream import look

PURSUE = next(k for k, a in enumerate(ACTIONS) if a[0] == "pursue")


def _mine(seed, n, pack):
    env = SimEnv(ep_ticks=10 ** 7, roam=0, rivals=0)
    env.reset(seed)
    env.folk = []
    env.goals = SimpleNamespace(goal=None, step=lambda *a: 0, draw=lambda *a, **k: None, counts={})
    a = env.a
    a.inventory.clear()
    a.inventory.update(pack)
    env.obs = look(env.sim, a)
    for i in range(n):
        g = Goal("gather", "coal", None, env.obs.get("tick", 0), a.inventory.get("coal", 0))
        g.look = True
        env.goals.goal = g
        if pursued(env.obs, g, env.social) is None:
            break
        env.step(PURSUE)
        if a.inventory.get("coal", 0) >= 4:
            break
    return env, i


@pytest.mark.parametrize("seed", [306, 703, 102])
def test_with_a_pickaxe_it_digs_down_and_tunnels_till_it_has_coal(seed):
    env, n = _mine(seed, 1500, {"wood_pickaxe": 1})
    assert env.a.inventory.get("coal", 0) >= 4, (seed, n, env.sim.height(env.a), dict(env.a.inventory))
    assert env.sim.height(env.a) < 0                               # (out of the stone: under the land)


def test_without_a_pickaxe_it_makes_one_first():
    env, n = _mine(703, 1500, {"wood": 6, "fiber": 2})
    assert pick_for(env.a.inventory, "coal") and env.a.inventory.get("coal", 0) >= 4, (n, dict(env.a.inventory))


@pytest.mark.parametrize("seed", [306, 7])
def test_its_coal_got_it_climbs_back_up_its_own_stairway_to_its_home(seed):
    """Down its mine and after anything else - the walk home - it goes back up its own stairway first (the game's walk
    finds its way up the steps, 64 tiles at the most: seed 7's tunnel ran 82 tiles, walked a stretch at a time)."""
    from nexel_agent.rl.project import BUILD
    env, n = _mine(seed, 1500, {"wood_pickaxe": 1})
    a, social = env.a, env.social
    top, (fx, fy) = social.mine_top, social.mine_from
    assert env.sim.height(a) < top and a.inventory.get("coal", 0) >= 4
    social.home = (fx + 3, fy + 3)                         # (its home on the land, by where it began digging)
    for _ in range(400):                                   # (a walk, or steps cut up: 4 actions a layer)
        if env.sim.height(a) >= top or not env.encoded()["mask"][BUILD]:
            break
        env.step(BUILD)
    assert env.sim.height(a) >= top, (seed, (a.x, a.y, env.sim.height(a)), (fx, fy, top))



def test_the_planners_gather_mines_where_it_stands_the_builds_by_its_home():
    """#150 item 6: a mine was always begun near home. Where to dig is the planner's: its own gather (mind sets look
    True) mines where it stands; the build's own gathering (Project.gather, look 'build') still walks home first."""
    from nexel_agent.rl.project import Project
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.a.inventory.clear()
    env.a.inventory["pickaxe"] = 1
    obs = env.look()
    s, x0, y0 = env.social, env.a.x, env.a.y
    s.home = (x0 + 60, y0)                                          # (home 60 tiles east)
    pr = Project()
    pr.item = "coal"
    kind, g = pr.gather(obs, s)
    assert g.look is True and g.by_home is True, (g.look, g.by_home)
    walk = pursued(obs, g, s)
    dx = walk[1].get("x", x0 + {"E": 1, "W": -1}.get(walk[1].get("dir"), 0)) - x0
    assert walk[0] in ("move_to", "step") and dx > 0, walk          # (strictly toward home)
    assert s.__dict__.get("mine_from") is None, s.mine_from         # (no mine begun far from home)
    own = Goal("gather", "coal", None, 0, 0)
    own.look = True
    assert pursued(obs, own, s)[0] == "dig"                          # (its own goal: dug here)
    assert s.mine_from == (x0, y0), s.mine_from


@pytest.mark.parametrize("z0", [0, 5])
def test_the_planner_is_told_its_height_and_the_ores_its_goal_takes(z0):
    """Heights in the ores' own frame and the game's item names: told when the goal takes an ore (a torch takes coal)
    or while it digs; nothing on the land for a goal of wood. A mine begun at height 5 reads 3 under, not -2 down."""
    from nexel_agent.rl.mine import told
    s = SimpleNamespace(home=(9, 0))
    land = {"self": {"x": 0, "y": 0, "z": z0}}
    assert told(land, s, "wood") is None and told(land, s, None) is None
    line = told(land, s, "torch")
    assert line.startswith(f"You stand at height {z0};") and "coal lies from height 2 down to -80" in line, line
    assert "go home first" in line and "copper" not in line, line
    craft = told(land, s, "torch", "craft")                             # (a thing made: its ore by its home)
    assert "mined by your home" in craft and "go home first" not in craft, craft
    assert "copper_ore lies from height -2" in told(land, s, "copper_ingot")
    assert "go home first" not in told(land, SimpleNamespace(), "torch")             # (no home: nothing to go to)
    s.mine_from, s.mine_top = (0, 0), z0
    down = {"self": {"x": 0, "y": 0, "z": z0 - 3}}
    assert told(down, s, None) == f"You are digging a mine, at height {z0 - 3}, 3 under where you began.", told(down, s, None)
    assert "go home first" not in told(down, s, "torch")                                # (already down its mine)



def test_while_it_builds_the_planner_is_told_the_ores_its_build_lacks_are_mined_by_its_home():
    """#246: the build verb's crafts mine an ore by its home (by_home); the planner is told so while its goal is
    build or home, with the heights of the ores the pieces left take (a torch: coal), and nothing for a build that
    takes none."""
    from nexel_agent.rl.build import PLAN
    from nexel_agent.rl.mine import told
    from nexel_agent.rl.plan import of_pieces
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.a.inventory.clear()
    env.obs = env.look()
    s = env.social
    s.home = (env.a.x + 3, env.a.y + 3)
    assert told(env.obs, s, None, "build") is None                   # (the hut: wood and stone, no ore)
    s.plan = of_pieces(PLAN + [(0, 1, "torch")], ((1, 1),))
    for kind in ("build", "home"):
        line = told(env.obs, s, None, kind)
        assert line and "coal lies from height 2 down to -80" in line and "your build takes is mined by your home" \
            in line and "copper" not in line, (kind, line)
    env.a.inventory["torch"] = 1                                     # (the torch in the pack: no ore left to take)
    env.obs = env.look()
    assert told(env.obs, s, None, "build") is None, told(env.obs, s, None, "build")


def test_an_ore_a_craft_needs_is_mined_by_its_home_as_the_planner_is_told():
    """#172 made the planner's own gather of an ore mine where it stands; it also mined the ore a recipe needs where
    its search ended: the iron sword took 1240 decisions, not 695 (seeds 2000-2019, old game pin).
    An input of a thing made walks home to be mined, as the planner is told (mine.told, for a craft goal): by_home,
    whatever look is (#186: the build verb's own crafts pass it too, as the Project's gathering does). Without
    by_home, where it stands."""
    from nexel_agent.rl.actions import GROUND_CH, STEP, tool_for
    from nexel_agent.rl.pursue import craft
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.a.inventory.clear()
    env.a.inventory.update({"pickaxe": 1, "workbench": 1, "wood": 5, "fiber": 5})   # (the torch lacks its coal only)
    env.obs = env.look()
    s, x0 = env.social, env.a.x
    s.home = (x0 + 60, env.a.y)                                      # (home 60 tiles east)
    walk = craft(env.obs, "torch", GROUND_CH, tool_for, STEP, look=True, social=s, by_home=True)
    dx = walk[1].get("x", x0 + {"E": 1, "W": -1}.get(walk[1].get("dir"), 0)) - x0
    assert walk[0] in ("move_to", "step") and dx > 0 and s.__dict__.get("mine_from") is None, walk
    assert craft(env.obs, "torch", GROUND_CH, tool_for, STEP, look=False, social=s)[0] == "dig"   # (no by_home: here)
    s.__dict__.pop("mine_from", None)
    walk = craft(env.obs, "torch", GROUND_CH, tool_for, STEP, look=False, social=s, by_home=True)   # (the build verb's)
    assert walk[0] in ("move_to", "step") and s.__dict__.get("mine_from") is None, walk


def test_the_build_verbs_crafts_ask_for_the_ore_by_its_home(monkeypatch):
    """#186: the build verb's own crafts (a piece it lacks) pass by_home, as the Project's gathering does."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nexel_agent.rl import build as B
    from nexel_agent.rl.stream import look as stream_look
    from test_rl_build import flat_round
    seen = []
    real = B.craft
    monkeypatch.setattr(B, "craft", lambda *a, **k: (seen.append(k.get("by_home")), real(*a, **k))[1])
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    flat_round(env, 6)
    env.a.inventory.clear()
    env.social.home = (env.a.x + 2, env.a.y + 2)
    env.obs = stream_look(env.sim, env.a)
    for _ in range(30):
        env.step(next(k for k, a in enumerate(ACTIONS) if a[0] == "build"))
    assert seen and all(seen), seen


def test_the_planners_gather_of_a_tier_3_ore_digs_the_pickaxes_ore_where_it_stands():
    """#186: the planner's own gather digs where it stands (mine.told); the pickaxe it crafts first took its ingots'
    ore home. With the pickaxe's inputs in the pack but its ingots lacking, a gather of gold_ore far from home digs."""
    from nexel_agent.rl.actions import GROUND_CH, STEP, tool_for
    from nexel_agent.rl.pursue import gather
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.a.inventory.clear()
    env.a.inventory.update({"pickaxe": 1, "workbench": 1, "furnace": 1, "wood": 20, "fiber": 5, "coal": 20, "stone": 20})
    env.obs = env.look()
    s, x0 = env.social, env.a.x
    s.home = (x0 + 60, env.a.y)
    step = gather(env.obs, "gold_ore", GROUND_CH, tool_for, STEP, look=True, social=s)
    assert step[0] == "dig" and s.__dict__.get("mine_from") == (x0, env.a.y), (step, s.__dict__.get("mine_from"))


def test_out_of_its_mine_it_digs_the_block_the_game_says_is_over_its_head_before_a_jump(monkeypatch):
    """#210 (seed 2007): the climb out jumped 1300 times, each refused 'no room over your head to jump', because the
    view's heights read the cell over its head open. The game says it (obs self over_head): that block is dug first."""
    from nexel_agent.rl import mine
    from nexel_agent.rl.mine import out
    monkeypatch.setattr(mine, "_known_open", lambda *a: True)      # (the view reads every cell open)
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, x0, y0 = env.social, env.a.x, env.a.y
    s.mine_from, s.mine_top = (x0 + 90, y0), obs["self"].get("z", 0) + 6      # (its mine began far off: no walk back)
    obs["self"]["in_cave"], obs["self"]["over_head"] = True, True
    obs["self"].setdefault("inventory", {})["pickaxe"] = 1
    assert out(obs, s) == ("dig", {"dir": "up", "with": "pickaxe"})


def test_a_dig_up_the_game_refuses_under_a_block_over_its_head_is_let_go_told_and_asked_again_with_a_better_pick():
    """#248: need_tool / cannot_dig for the dig up was asked every decision, then a jump the game masks while a block is
    over its head. Refused TRIES times from its stand: nothing asked from there (no dig up, no jump), the planner is
    told, a new try (reach_again) or a better pick asks again."""
    from nexel_agent.rl.mine import out
    from nexel_agent.rl.site import TRIES, reach_told
    from nexel_agent.rl.social import reach_again
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, me = env.social, obs["self"]
    s.mine_from, s.mine_top = (me["x"] + 90, me["y"]), me.get("z", 0) + 6
    me["in_cave"], me["over_head"] = True, True
    me.setdefault("inventory", {})["pickaxe"] = 1
    here = (me["x"], me["y"])
    for i in range(TRIES):                                     # (interrupted digs are no refusals)
        s.achieved("dig", {"dir": "up", "with": "pickaxe"}, False, i, 99, why=None, code=None, stand=here)
        s.achieved("dig", {"dir": "up", "with": "pickaxe"}, False, i, 99, why="interrupted", code="interrupted", stand=here)
    assert out(obs, s)[1].get("dir") == "up" and reach_told(obs, s) is None
    for i in range(TRIES):
        assert out(obs, s)[1].get("dir") == "up"
        s.achieved("dig", {"dir": "up", "with": "pickaxe"}, False, i, 99, why="the block over you needs a better tool", code="need_tool", stand=here)
    assert out(obs, s) is None                                 # (not a jump either: the game masks it under a block)
    told = reach_told(obs, s)
    assert "dig up where you stand" in told and "needs a better tool" in told and f"{TRIES} times" in told and "another stand" not in told
    reach_again(s)
    assert out(obs, s)[1].get("dir") == "up"
    for i in range(TRIES):
        s.achieved("dig", {"dir": "up", "with": "pickaxe"}, False, 9 + i, 99, why="x", code="need_tool", stand=here)
    assert out(obs, s) is None
    me["inventory"]["iron_pickaxe"] = 1                        # (a better pick: asked again)
    assert out(obs, s)[1].get("dir") == "up"


def test_an_ore_the_game_refuses_to_dig_is_passed_over_for_the_next_one():
    """#210 (seed 2003): an ore the view showed under the water's bottom was asked 3390 times, each refused cannot_dig
    ('the water is as deep as it goes here'). A dig the game refuses is kept as refused (social.refused); the ore
    beside it is dug instead."""
    from nexel_agent.rl.mine import mine
    from nexel_agent.rl.social import REFUSED
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, me = env.social, obs["self"]
    z = me.get("z", 0)
    me.setdefault("inventory", {})["pickaxe"] = 1
    obs["ores"] = [{"dx": 0, "dy": 1, "z": z, "ore": "copper_ore"}, {"dx": 1, "dy": 0, "z": z, "ore": "copper_ore"}]
    dirs = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
    tool, args = mine(obs, "copper_ore", s, dirs)
    assert (tool, args["dir"]) == ("dig", "S"), (tool, args)
    for t in range(REFUSED):
        assert mine(obs, "copper_ore", s, dirs)[1]["dir"] == "S"
        s.achieved("dig", args, False, t, 99, why="deepest", code="cannot_dig")
    tool, args = mine(obs, "copper_ore", s, dirs)
    assert (tool, args["dir"]) == ("dig", "E"), (tool, args)


def test_swimming_it_is_out_of_its_mine():
    """#210 (seed 2003): up out of its mine into a lake, the way up (a jump at the water) was asked 2500 times. Swimming,
    it is not down a mine: it is let go."""
    from nexel_agent.rl.mine import out
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, me = env.social, obs["self"]
    s.mine_from, s.mine_top = (me["x"] + 25, me["y"]), me.get("z", 0) + 1
    me["in_cave"], me["swimming"] = False, True
    assert out(obs, s) is None and s.__dict__.get("mine_from") is None


def test_a_step_the_game_says_is_blocked_is_not_asked_again_by_the_mine():
    """#210 (seeds 2002, 2017): a bench it had set in its own tunnel closed the way north; 'N is workbench on grass' was
    answered 3800 times. A step refused REFUSED times is kept; the tunnel turns aside to a way not shut."""
    from nexel_agent.rl.mine import SIDES, _clear
    from nexel_agent.rl.social import REFUSED, shut
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, me = env.social, obs["self"]
    stand = (me["x"], me["y"])
    north = (stand[0], stand[1] + SIDES["N"][1])
    assert not shut(s, *north)
    for t in range(REFUSED):
        s.achieved("step", {"dir": "N"}, False, t, 0.0, code="blocked", why="N is workbench on grass", stand=stand)
    assert shut(s, *north)
    assert _clear(obs, me, SIDES, "N", s) != "N"


def test_a_tunnel_under_a_tree_keeps_its_way(monkeypatch):
    """#210 (seed 2008): nine layers down, a tree on the land over the tunnel's next cell turned it round, 3900 decisions
    to and fro. In a cave the land's top over its feet is not what stands at its level: the way is clear."""
    from nexel_agent.rl import site
    from nexel_agent.rl.actions import SOLID_CH
    from nexel_agent.rl.mine import SIDES, _clear
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    me = obs["self"]
    me["in_cave"], me["z"] = True, -9
    tree = next(iter(SOLID_CH))
    monkeypatch.setattr(site, "_at", lambda o, key, X, Y: tree if me["x"] < X else ".")   # (a tree east)
    monkeypatch.setattr(site, "level_at", lambda o, X, Y: 0)            # (the land over its head)
    assert _clear(obs, me, SIDES, "E", env.social, True) == "E"
    assert _clear(obs, me, SIDES, "E", env.social) != "E"               # (out of a tunnel the tree still stops a step)


def test_a_bench_the_game_refuses_to_put_by_a_direction_is_kept_by_its_tile():
    """#210 (seed 2004): over the abyss, 'place a workbench N' was refused 2247 times: the refusal named no tile, so
    nothing was kept. By a direction it is the tile beside where it stood."""
    from nexel_agent.rl.actions import STEP
    from nexel_agent.rl.social import REFUSED, refused
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    s, me = env.social, env.look()["self"]
    stand = (me["x"], me["y"])
    X, Y = stand[0] + STEP["N"][0], stand[1] + STEP["N"][1]
    assert not refused(s, X, Y, None, 0, items=("workbench",))
    for t in range(REFUSED):
        s.achieved("place", {"dir": "N", "item": "workbench"}, False, t, 0.0, code="bad_target", why="no ground", stand=stand)
    assert refused(s, X, Y, None, 0, items=("workbench",))
    assert not refused(s, X, Y, None, 0, items=("stone",))      # (a block it may put where a bench it may not)


def _blocked(env, n=3):
    from nexel_agent.rl.actions import STEP
    s, me = env.social, env.look()["self"]
    stand = (me["x"], me["y"])
    s.seen_z = me.get("z")
    for t in range(n):
        s.achieved("step", {"dir": "N"}, False, t, 0.0, code="blocked", why="N is workbench on grass", stand=stand)
    return s, stand, (stand[0] + STEP["N"][0], stand[1] + STEP["N"][1])


def test_a_blocked_step_is_kept_by_height_and_cleared_once_the_way_opens():
    """#266 review: shut at one height is not shut at another, and a way it went through or dug is open again."""
    from nexel_agent.rl.social import shut
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    s, stand, (X, Y) = _blocked(env)
    z = s.seen_z
    assert shut(s, X, Y, z) and shut(s, X, Y) and not shut(s, X, Y, z - 9)
    s.achieved("step", {"dir": "N"}, True, 9, 0.0, stand=stand)
    assert not shut(s, X, Y, z)
    s, stand, (X, Y) = _blocked(env)
    s.achieved("dig", {"dir": "N"}, True, 9, 0.0, cell=(X, Y, z), stand=stand)
    assert not shut(s, X, Y, z)


def test_a_blocked_step_is_no_build_refusal_for_try_again():
    """#266 review: its key has a word for a height; a piece laid on that tile crashed _beside (z - 1 on a str)."""
    from nexel_agent.rl.social import shut, try_again
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    s, stand, (X, Y) = _blocked(env)
    try_again(s, near={(X, Y, 0)})
    assert shut(s, X, Y)


def test_the_tunnel_turns_to_a_way_ahead_before_the_tile_it_came_from():
    """#266: with its way shut, the way back is the last it takes (a bench closed the tunnel's end: 3800 steps to and fro)."""
    from nexel_agent.rl.mine import SIDES, _clear
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    me = obs["self"]
    s, stand, _ = _blocked(env)
    s.came_from = (me["x"], me["y"] + SIDES["S"][1])
    assert _clear(obs, me, SIDES, "N", s) != "S"


def test_a_step_that_went_clears_the_tile_it_went_onto_not_the_one_ahead():
    """#266 re-review: the sim's result comes after the move, so a step's stand was the tile it arrived on and the tile
    ahead was cleared (the bench's, in its tunnel): the blocked loop came back. Live reads the stand before the move."""
    from nexel_agent.rl.actions import ACTIONS, STEP
    from nexel_agent.rl.social import REFUSED, shut
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    went = False
    for d in STEP:
        x, y = env.a.x, env.a.y
        one, two = (x + STEP[d][0], y + STEP[d][1]), (x + 2 * STEP[d][0], y + 2 * STEP[d][1])
        env.social.seen_z = env.a.z
        for t in range(REFUSED):
            env.social.achieved("step", {"dir": d}, False, t, 0.0, code="blocked", why="blocked", stand=one)
        env.step(next(i for i, a in enumerate(ACTIONS) if a[0] == "step" and a[1] == d))
        if (env.a.x, env.a.y) == one:
            went = True
            assert shut(env.social, *two), (d, one, two)
            break
        env.social.refused.clear()
    assert went


def test_a_bench_the_game_refused_in_front_is_masked_not_a_block():
    """#266: the place mask drops a station the game refused on the tile in front (a bench over the abyss, 2247 times),
    not another piece it may put there."""
    from nexel_agent.rl.actions import ACTIONS, STEP, legal
    from nexel_agent.rl.social import REFUSED
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    me = obs["self"]
    me["inventory"] = {**me.get("inventory", {}), "workbench": 1, "dirt": 1}
    row = {a[2]: i for i, a in enumerate(ACTIONS) if a[0] == "place" and a[2] in ("workbench", "dirt")}
    facing = next((d for d in STEP if legal(obs, d, env.social)[row["workbench"]]), None)
    assert facing, "a free tile in front"
    stand = (me["x"], me["y"])
    for t in range(REFUSED):
        env.social.achieved("place", {"dir": facing, "item": "workbench"}, False, t, 0.0, code="bad_target", why="no ground", stand=stand)
    m = legal(obs, facing, env.social)
    assert not m[row["workbench"]] and m[row["dirt"]]


def test_a_tunnel_cell_the_game_refused_is_not_dug_again():
    """#263: a lake's bottom, 'as deep as it goes': the tunnel's dig, refused REFUSED times, was asked again 1100 times
    (seed 2013). Every height of the cell refused, the tunnel does not dig it."""
    from nexel_agent.rl.mine import SIDES, mine
    from nexel_agent.rl.social import REFUSED
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    obs["ores"] = []
    s, me = env.social, obs["self"]
    me["inventory"] = {**me.get("inventory", {}), "pickaxe": 1}
    h = me.get("z", 0)
    first = mine(obs, "copper_ore", s, SIDES)
    assert first[0] == "dig", first
    X, Y = first[1]["x"], first[1]["y"]
    for z in (h, h + 1, h + 2):
        s.__dict__.setdefault("refused", {})[(X, Y, z)] = {"item": "dig", "with": "pickaxe", "n": REFUSED, "tries": REFUSED, "why": "deepest", "at": 0}
    again = mine(obs, "copper_ore", s, SIDES)
    assert not (again[0] == "dig" and (again[1].get("x"), again[1].get("y")) == (X, Y)), again


def test_a_dig_that_went_drops_its_refusal():
    """#263: a cell the game would not dig ('enclosed') can open once a cell beside it is dug: a dig that went is no
    longer refused."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    s = env.social
    s.__dict__.setdefault("refused", {})[(3, 4, -2)] = {"item": "dig", "with": "pickaxe", "n": 3, "tries": 3, "why": "enclosed", "at": 0}
    s.achieved("dig", {"dir": "E", "x": 3, "y": 4, "z": -2}, True, 1, 0.0, cell=[3, 4, -2])
    assert (3, 4, -2) not in s.__dict__["refused"]


def test_a_jump_that_only_hops_is_kept_by_its_tile_and_the_mine_is_let_go_under_the_sky_once_every_way_is():
    """#267 (seed 2019): out of its mine on the level, no step to climb, the jump the way up hopped on the spot (the
    game's `hopped`, ok, no move) 2500 times. A hop is kept by its tile and height (not a blocked step); every way a
    hop, under the sky, the mine is let go; underground (a cave's walls) it is not: it digs up."""
    from nexel_agent.rl.mine import SIDES, out
    from nexel_agent.rl.social import REFUSED, hopped, shut
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, me = env.social, obs["self"]
    me["in_cave"], me["swimming"], me["over_head"] = True, False, False
    h = me.get("z", 0)
    s.mine_from, s.mine_top = (me["x"] + 100, me["y"]), h + 1     # (began on a rise, far: it is on the ground, below it)
    stand = (me["x"], me["y"])
    for _ in range(REFUSED):
        for d in SIDES:
            s.achieved("jump", {"dir": d}, True, 1, 0.0, code="hopped", stand=stand)
    assert hopped(s, me["x"] + 1, me["y"], h) and not shut(s, me["x"] + 1, me["y"], h)
    assert out(obs, s) is not None and s.__dict__.get("mine_from") is not None      # (underground: kept)
    me["in_cave"] = False
    assert out(obs, s) is None and s.__dict__.get("mine_from") is None


def test_a_jump_that_hopped_reaches_the_social_memory_as_a_hop_from_the_sim():
    """core.py turns the result's `hopped` into the code the memory keeps as a hop (live.py does as well)."""
    from nexel_agent.rl.actions import ACTIONS, STEP
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    x, y = env.a.x, env.a.y
    for d in STEP:
        env.step(ACTIONS.index(("jump", d, None)))
        if env.running[1].result.get("hopped"):
            assert (x + STEP[d][0], y + STEP[d][1], "hop") in env.social.refused
            return
    raise AssertionError("no jump hopped on level ground")


def test_in_a_cave_with_every_way_a_hop_the_way_up_is_a_step_not_a_jump_again():
    """Review of #272: every way a hop, underground, out() fell back to a jump on the level, a loop; it steps."""
    from nexel_agent.rl.mine import SIDES, out
    from nexel_agent.rl.social import REFUSED
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, me = env.social, obs["self"]
    me["in_cave"], me["swimming"], me["over_head"] = True, False, False
    s.mine_from, s.mine_top = (me["x"] + 100, me["y"]), me.get("z", 0) + 1
    stand = (me["x"], me["y"])
    for _ in range(REFUSED):
        for d in SIDES:
            s.achieved("jump", {"dir": d}, True, 1, 0.0, code="hopped", stand=stand)
    r = out(obs, s)
    assert r is not None and r[0] != "jump", r


def test_down_a_cave_it_fell_into_the_last_spot_under_the_sky_is_the_way_out():
    """#267 (seed 2013): swimming, then sunk to a cave at -16 with no mine of its own, out() had no way up. The last
    spot it stood on dry land under the sky is remembered (seen) and out() walks back to it; under the sky, none."""
    from nexel_agent.rl.mine import out
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, me = env.social, obs["self"]
    s.see(obs)
    assert s.sky_at == (me["x"], me["y"], me.get("z", 0))
    me.update(in_cave=True, over_head=False, swimming=False, z=-16, x=me["x"] + 5)
    s.see(obs)
    assert s.sky_at[2] != -16 and s.__dict__.get("mine_from") is None            # (a cave is not a spot under the sky)
    r = out(obs, s)
    assert r == ("move_to", {"x": s.sky_at[0], "y": s.sky_at[1]}), r
    me.update(in_cave=False, z=s.sky_at[2])
    s.mine_from = None
    assert out(obs, s) is None                                                    # (under the sky: no way out wanted)


def test_out_of_a_cave_it_fell_into_onto_lower_land_the_way_out_is_let_go_and_the_planner_is_told_a_cave():
    """#284 review: out() took the sky spot as mine_top, so coming out under the sky on land lower than it (fell from a
    hill top, respawned lower) left 'as high as it began' false: it walked back up. Out under the sky: let go."""
    from nexel_agent.rl.mine import out, told
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, me = env.social, obs["self"]
    s.sky_at = (me["x"] + 3, me["y"], 5)
    me.update(in_cave=True, over_head=False, swimming=False, z=-16)
    assert out(obs, s) is not None and s.mine_sky
    assert "down a cave" in told(obs, s) and "21 under where you last stood under the sky" in told(obs, s)
    me.update(in_cave=False, z=2)                                                  # (out on land lower than the spot)
    assert out(obs, s) is None
    assert s.__dict__.get("mine_from") is None and "mine_sky" not in s.__dict__


@pytest.mark.parametrize("seed", [5, 306])
def test_the_mine_by_the_home_never_digs_the_homes_own_tiles(seed):
    """#296 (lit house from nothing, seeds 2010 and 2015): the mine for a build's coal began where the body stood by
    its home, inside the home's tiles, and dug away from it, along them or down through them: the site dug before
    anything was laid was given up and sited anew, the same tunnel then ran under the new one, and every roof was
    refused over the pit. The mine begins outside the home's tiles and never digs one (the home's, as a gather's keep)."""
    from nexel_agent.rl.build import own
    env = SimEnv(ep_ticks=10 ** 7, roam=0, rivals=0)
    env.reset(seed)
    env.folk = []
    env.goals = SimpleNamespace(goal=None, step=lambda *a: 0, draw=lambda *a, **k: None, counts={})
    a, s = env.a, env.social
    a.inventory.clear()
    a.inventory.update({"pickaxe": 1})
    s.home = (a.x, a.y)                                     # (it stands on its home's tile: by it, as the build walks it)
    env.obs = look(env.sim, a)
    tiles = own(s)
    lv = {t: env.sim.world.level(*t) for t in tiles}
    dug = []
    for i in range(1500):
        g = Goal("gather", "coal", None, env.obs.get("tick", 0), a.inventory.get("coal", 0))
        g.look, g.by_home = True, True
        env.goals.goal = g
        if pursued(env.obs, g, env.social) is None or a.inventory.get("coal", 0):
            break
        env.step(PURSUE)
        dug += [(i, t, lv[t], env.sim.world.level(*t)) for t in tiles if env.sim.world.level(*t) != lv[t]]
        lv.update({t: env.sim.world.level(*t) for t in tiles})
    under = sorted(k for k in getattr(s, "up_laid", ()) if k[3:] == ("dug",) and k[:2] in tiles)
    assert not under, f"dug under the home's tiles: {under[:6]}"
    assert not dug, f"the home's tiles dug (decision, tile, level before, after): {dug[:6]}; home {s.home}, mine from {s.__dict__.get('mine_from')}"
    assert a.inventory.get("coal", 0), f"no coal in {i} decisions: at {a.x},{a.y},{a.z}, mine from {s.__dict__.get('mine_from')}"


def _by_home(seed=5):
    env = SimEnv(ep_ticks=10 ** 7, roam=0, rivals=0)
    env.reset(seed)
    env.folk = []
    a, s = env.a, env.social
    a.inventory.clear()
    a.inventory.update({"pickaxe": 1})
    env.obs = look(env.sim, a)
    return env, a, s


def test_with_no_way_off_the_homes_tiles_no_mine_is_begun_on_them():
    """#309 (1): the mine by the home walks off its tiles first (#296); with no way off them in a walk, it began on
    them anyway, its first digs the site's. Now none is begun there: no step, as an ore with no way to it."""
    from nexel_agent.rl.actions import STEP
    from nexel_agent.rl.mine import mine
    env, a, s = _by_home()
    keep = {(a.x + dx, a.y + dy) for dx in range(-70, 71) for dy in range(-70, 71)}     # (all of it the home's)
    got = mine(env.obs, "coal", s, STEP, None, keep)
    assert got is None and s.__dict__.get("mine_from") is None, got


def test_a_turn_from_the_homes_tiles_is_a_way_it_can_go():
    """#309 (3): its way into a home tile, the turn took the first way not on them, a tile the game said is blocked
    too (a tree): turned back to it next, it stalled. Now the first way off them it can go."""
    from nexel_agent.rl.actions import STEP
    from nexel_agent.rl.mine import CLOCKWISE, mine
    from nexel_agent.rl.social import REFUSED
    env, a, s = _by_home()
    s.mine_from, s.mine_top, s.mine_dir = (a.x, a.y), a.z, "E"
    keep = {(a.x + 1, a.y)}                                                    # (east: the home's)
    sx, sy = a.x + STEP[CLOCKWISE["E"]][0], a.y + STEP[CLOCKWISE["E"]][1]     # (south, the first turn: a tree)
    s.refused = {(sx, sy, "blocked"): {"tries": REFUSED, "z": a.z}}
    from nexel_agent.rl.mine import _clear
    assert any(_clear(env.obs, env.obs["self"], STEP, w, s, True) == w for w in ("N", "W")), "seed 5: north or west is to be clear"
    got = mine(env.obs, "coal", s, STEP, None, keep)
    to = (got[1].get("x", a.x + STEP[got[1]["dir"]][0]), got[1].get("y", a.y + STEP[got[1]["dir"]][1]))
    assert to not in keep and to != (sx, sy), (got, s.mine_dir)


def test_out_of_the_mine_its_climb_cuts_no_step_through_the_homes_tiles():
    """#309 (2): its walk back to where it began shut, out() cuts steps up through the stone; its tunnel now runs
    beside the home's tiles (#296), and the step it cut could be one of them. Not now."""
    from nexel_agent.rl.actions import STEP
    from nexel_agent.rl.build import own
    from nexel_agent.rl.mine import out
    env, a, s = _by_home()
    s.home = (a.x, a.y - 3)                                         # (it stands on its home's south edge: N, E, W are home tiles)
    s.mine_from, s.mine_top, s.mine_up = (a.x + 200, a.y), a.z + 5, "N"   # (where it began: past a walk; up: north)
    got = out(env.obs, s, STEP)
    d = got[1].get("dir")
    to = (got[1].get("x", a.x + STEP.get(d, (0, 0))[0]), got[1].get("y", a.y + STEP.get(d, (0, 0))[1]))
    assert d != "up" and to not in own(s), (got, s.home)


def test_out_of_the_mine_shut_in_under_its_home_digs_none_of_it():
    """#318 (1): its walk back past a walk, every way from where it stands one of the home's tiles: out() kept its way
    and cut its step into the home. Now none is dug: the planner's other ways out keep the home's pieces."""
    from nexel_agent.rl.actions import STEP
    from nexel_agent.rl.build import own
    from nexel_agent.rl.mine import out
    env, a, s = _by_home()
    s.home = (a.x, a.y)                                             # (it stands in its home's middle: every way a home tile)
    s.mine_from, s.mine_top, s.mine_up = (a.x + 200, a.y), a.z + 5, "N"
    assert all((a.x + dx, a.y + dy) in own(s) for dx, dy in STEP.values()), sorted(own(s))
    got = out(env.obs, s, STEP)
    assert got is None, (got, s.home)


def test_out_of_the_mine_on_a_home_tile_digs_no_way_up_through_it():
    """#318 (1): on one of the home's tiles (after a fall), a block over its head, out() dug up from where it stood:
    through the home. Now it goes off them first, on the level, onto the tile its way goes to."""
    from nexel_agent.rl.actions import STEP
    from nexel_agent.rl.build import own
    from nexel_agent.rl.mine import out
    env, a, s = _by_home()
    s.home = (a.x, a.y - 3)                                         # (it stands on its home's south edge)
    s.mine_from, s.mine_top, s.mine_up = (a.x + 200, a.y), a.z + 5, "N"
    env.obs["self"]["over_head"] = True
    assert (a.x, a.y) in own(s), sorted(own(s))
    got = out(env.obs, s, STEP)
    d = got[1].get("dir")
    to = (got[1].get("x", a.x + STEP.get(d, (0, 0))[0]), got[1].get("y", a.y + STEP.get(d, (0, 0))[1]))
    assert d != "up" and to not in own(s), (got, s.home)


def test_a_turn_from_the_homes_tiles_goes_no_further_than_a_walk_back():
    """#318 (2): its way into a home tile, the turn took another way, not checked against the walk back from where
    the mine began (WALK - 4): the tunnel could run past it. Now every way past it or on the home's tiles: no mine here."""
    from nexel_agent.rl.actions import STEP
    from nexel_agent.rl.mine import WALK, mine
    env, a, s = _by_home()
    s.mine_from, s.mine_top, s.mine_dir = (a.x + WALK - 4, a.y), a.z, "E"   # (east: within the bound, the home's; north,
    keep = {(a.x + 1, a.y)}                                                 # south, west: one past it)
    got = mine(env.obs, "coal", s, STEP, None, keep)
    fx, fy = s.mine_from
    if got is not None:
        d = got[1]["dir"]
        to = (got[1].get("x", a.x + STEP[d][0]), got[1].get("y", a.y + STEP[d][1]))
        assert to not in keep and abs(to[0] - fx) + abs(to[1] - fy) <= WALK - 4, (got, s.mine_from)
