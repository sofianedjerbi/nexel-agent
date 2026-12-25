"""The `pursue` verb (rl/pursue.py): picked again and again in the game's own sim, it carries out the goal - a recipe
chain from the pack and the land, a walk to a person and the ask - with no rule of when: only how."""

from nexel_agent.rl.core import SimEnv
from nexel_agent.rl.goals import Goal
from rl_kit import idx, searched
from nexel_agent.rl import folk
from nexel_agent.rl.stream import look

PURSUE = idx("pursue")


def env_with(goal_kind, item=None, inv=None, person=None):
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    env.folk = []                                         # (no neighbours: the goal alone)
    env.a.inventory.clear()
    env.a.inventory.update(inv or {})
    env.goals.goal = Goal(goal_kind, item, person, env.sim.tick, env.a.count(item) if item else 0, until=10 ** 12)
    env.obs = env.look()
    return env


def run(env, n=200, done=lambda e: False):
    for _ in range(n):
        o = env.encoded()
        if not o["mask"][PURSUE] or done(env):
            break
        env.step(PURSUE)
    return env


def test_a_tool_from_raw_materials_by_pursuing_alone():
    """Wood, stone and fiber in the pack, no bench anywhere: pursue makes the bench from wood, puts it down, then the
    pickaxe (tiles.RECIPES: a pickaxe is made at a workbench)."""
    env = run(env_with("craft", "pickaxe", {"wood": 6, "stone": 3, "fiber": 1}), done=lambda e: e.a.count("pickaxe"))
    assert env.a.count("pickaxe") == 1


def test_gather_walks_to_what_drops_it_and_digs():
    env = env_with("gather", "wood")
    assert not env.encoded()["mask"][PURSUE]              # (nothing in view drops wood: finding a tree is the policy's)
    for dx in (4, 5):
        env.sim.set_tile(env.a.x + dx, env.a.y - 3, block="tree")
    env.obs = env.look()
    assert env.encoded()["mask"][PURSUE]
    run(env, 300, done=lambda e: e.a.count("wood") >= 3)
    assert env.a.count("wood") >= 3


def test_fibre_from_a_berry_bush_picked_then_dug():
    """No thicket (they grow in swamps): a berry bush picked is a bare bush, dug for fibre (tiles.PICKED)."""
    env = env_with("gather", "fiber")
    assert not env.encoded()["mask"][PURSUE]
    env.sim.set_tile(env.a.x + 3, env.a.y, block="berry_bush")
    env.obs = env.look()
    run(env, 300, done=lambda e: e.a.count("fiber"))
    assert env.a.count("fiber") >= 1


def test_no_dig_that_needs_a_tool_it_lacks():
    """Ore gives stone but needs a pickaxe in hand: without one, pursue leaves it for rock it can break."""
    env = env_with("gather", "stone")
    env.sim.set_tile(env.a.x + 1, env.a.y, block="ore")
    env.obs = env.look()
    assert not env.encoded()["mask"][PURSUE]
    env.a.inventory["pickaxe"] = 1
    env.obs = env.look()
    assert env.encoded()["mask"][PURSUE]


def test_no_step_no_pursue():
    env = env_with("craft", "no_such_thing")
    assert not env.encoded()["mask"][PURSUE]
    env = env_with("free")
    assert not env.encoded()["mask"][PURSUE]


def test_ask_walks_up_to_the_person_and_asks(monkeypatch):
    """A neighbour 10 tiles off carries wood: pursue walks over, asks once in earshot; she says yes and brings it."""
    monkeypatch.setattr(folk, "QUIET", 0)                       # (a neighbour who answers asks: a social one, #12)
    monkeypatch.setattr(folk, "ROUGH", 0)
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a, f = env.sim, env.a, env.folk[0]
    f.next = sim.tick + 1
    env.step(0)
    f.a.x, f.a.y, f.a.z = a.x + 10, a.y, 99
    sim.height(f.a)
    f.until, f.act = sim.tick + 10 ** 6, sim.tick + 10 ** 6       # (she stands there till asked)
    f.rng.random = lambda: 0.0                                     # (she says yes)
    f.a.inventory["wood"] = 2
    env.goals.goal = Goal("ask", "wood", f.a.name, sim.tick, until=10 ** 12)
    env.obs = look(sim, a)
    for _ in range(80):
        if a.count("wood"):
            break
        if env.encoded()["mask"][PURSUE]:
            env.step(PURSUE)
        else:
            f.act = sim.tick                                       # (asked: now she acts, and brings it)
            env.step(0)
    assert a.count("wood") >= 1 and env.goals.counts["ask"][0] == 1


def test_a_look_walk_with_no_way_turns_to_the_next():
    """Craft axe on seed 12: no tree in view, the way of the time a walk on the spot (ordered 586 times, the pack
    empty at the budget's end). A walk shut from where it stands is left for the next way."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from scenarios import env_for
    from nexel_agent.rl.goals import Goal
    env = env_for(12)
    env.goals.goal = Goal("craft", "axe", None, env.obs["tick"], 0)
    env.goals.goal.look = True
    for _ in range(300):
        env.step(searched(env))                                     # (asked a way: the stand-in body's, in turn)
        if env.a.inventory.get("axe"):
            break
    assert env.a.inventory.get("axe"), (env.a.x, env.a.y, dict(env.a.inventory))


def test_a_bush_seen_out_of_view_is_gone_back_to_for_fiber():
    """#121, seed 703: fiber sought from 45 tiles north of its home walked 200 tiles out, berry bushes 4 tiles from its
    home seen all along. A source it saw, now out of view, is walked back to; the land around it gives no other."""
    from nexel_worlds.tiles import BLOCKS, PICKED
    env = env_with("gather", "fiber")
    env.goals.goal.look = True
    sim, a = env.sim, env.a
    gives = {b.name for b in BLOCKS if "fiber" in b.drops}
    gives |= {n for n, (p, *_) in PICKED.items() if p in gives}
    for x in range(a.x - 80, a.x + 81):
        for y in range(a.y - 80, a.y + 81):
            if sim.world.block(x, y) in gives:
                sim.set_tile(x, y, block="none")
    bush = (a.x + 2, a.y)
    sim.set_tile(*bush, block="berry_bush")
    env.obs = env.look()
    env.social.see(env.obs)                                  # (seen once, from beside it)
    a.x -= 30                                                # (then far off: out of view)
    env.obs = env.look()
    walked = []
    run(env, 300, done=lambda e: walked.append(abs(e.a.x - bush[0]) + abs(e.a.y - bush[1])) or e.a.count("fiber") >= 1)
    assert env.a.count("fiber") >= 1, f"no fiber; at {(env.a.x, env.a.y)}, bush {bush}, farthest {max(walked)}, tick {sim.tick}"
    assert max(walked) <= 32, f"walked {max(walked)} tiles from the bush it saw"


def _no_fiber_near(env, r=80):
    from nexel_worlds.tiles import BLOCKS, PICKED
    sim, a = env.sim, env.a
    gives = {b.name for b in BLOCKS if "fiber" in b.drops}
    gives |= {n for n, (p, *_) in PICKED.items() if p in gives}
    for x in range(a.x - r, a.x + r + 1):
        for y in range(a.y - r, a.y + r + 1):
            if sim.world.block(x, y) in gives:
                sim.set_tile(x, y, block="none")


def test_a_remembered_bush_with_no_way_nearer_is_forgotten_not_walked_back_to():
    """#256's review: a bush remembered across a band of rock wider than the view. The walk toward it ends at the rock,
    no nearer; kept, the search walked a view off and the next look walked back to the rock, for ever (400 picks of
    pursue, never 10 tiles from it, no fiber). It is forgotten and the search goes on."""
    from nexel_agent.rl import chars
    from nexel_agent.rl.chars import VIEW_R
    env = env_with("gather", "fiber")
    env.goals.goal.look = True
    sim, a = env.sim, env.a
    _no_fiber_near(env)
    rim = a.x + 4
    for x in range(rim, rim + 2 * VIEW_R + 1):
        for y in range(a.y - 90, a.y + 91):
            sim.set_tile(x, y, block="rock")
    bush = (rim + 2 * VIEW_R + 5, a.y)
    sim.set_tile(*bush, block="berry_bush")
    env.obs = env.look()
    env.social.sources = {bush: chars.ch("berry_bush")}       # (seen once, from the far side)
    xs, at = [], (a.x, a.y)
    for _ in range(400):
        env.step(searched(env))
        xs.append(env.a.x)
        if env.a.count("fiber"):
            break
    off = max(abs(env.a.x - at[0]), abs(env.a.y - at[1]))
    state = f"at {(env.a.x, env.a.y)}, rock from x {rim}, nearest {rim - max(xs)}, {off} from its start, fiber {env.a.count('fiber')}"
    assert bush not in env.social.sources, state
    assert max(xs) < rim and off > VIEW_R, state            # (never onto the rock; a view away and on, the way its body
    #                                                         chose - the tick chose west before #362)
    assert env.a.count("fiber") >= 1, state


def test_a_remembered_source_seen_gone_is_forgotten():
    """A bush it saw, picked bare by someone else since or dug: seen again, the tile shows no source; it is forgotten."""
    env = env_with("gather", "fiber")
    sim, a = env.sim, env.a
    bush = (a.x + 2, a.y)
    sim.set_tile(*bush, block="berry_bush")
    env.obs = env.look()
    env.social.see(env.obs)
    assert bush in env.social.sources, sorted(env.social.sources)[:8]
    sim.set_tile(*bush, block="none")
    env.obs = env.look()
    env.social.see(env.obs)
    assert bush not in env.social.sources


def test_shut_in_a_pocket_a_look_that_walks_nowhere_leads_out():
    """#362, seed 1005002 (r78, live-like): after a torch's tunnel it came up in a pocket, every look's walk refused,
    the search asked a way again - 1893 times for stone, 873 for wood, two ticks apart, on one tile. A look's walk
    ordered again and again from where it stands is the same walk to nowhere as pursue's: out of the pocket, dug
    through (a pocket of walls stands for that one here: its ground is not kept)."""
    from nexel_worlds.tiles import BLOCKS
    from nexel_agent.rl.encode import ACTIONS
    env = env_with("gather", "wood")
    env.goals.goal.look = True
    sim, a = env.sim, env.a
    wood = {b.name for b in BLOCKS if "wood" in b.drops}
    for x in range(a.x - 40, a.x + 41):
        for y in range(a.y - 40, a.y + 41):
            if sim.world.block(x, y) in wood:
                sim.set_tile(x, y, block="none")
    x0, y0 = a.x, a.y
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if max(abs(dx), abs(dy)) == 2:
                sim.set_tile(x0 + dx, y0 + dy, block="wood_wall")
    env.obs = env.look()
    picks = []
    for _ in range(120):
        i = searched(env)
        picks.append(ACTIONS[i][0])
        env.step(i)
        if max(abs(a.x - x0), abs(a.y - y0)) > 2:
            break
    assert max(abs(a.x - x0), abs(a.y - y0)) > 2, f"still shut in at {(a.x - x0, a.y - y0)} after {len(picks)} picks: {picks[-6:]}"


def test_every_item_a_dig_gives_has_a_way_to_be_gathered():
    """#398: what digging gives, from the game's own tables - a block's drops (and what it leaves picked), the land's
    own blocks (landblocks.py: earth, stone) and the ores - each has a source the gather skill reads: a block in view
    (DROPS), the mine (ORE_OF) or the land itself (rl/mine.py dig_land). The next item the game gives by digging, with
    none, is red here. (Before: dirt had none, its goal was drawn and never done - live-like, .00 of them.)"""
    from nexel_worlds.landblocks import LAND_BLOCKS
    from nexel_worlds.ores import ORE_OF
    from nexel_worlds.tiles import BLOCKS, ORES, PICKED
    from nexel_agent.rl.mine import LAND_CH
    from nexel_agent.rl.pursue import DROPS
    by = {b.name: b for b in BLOCKS}
    dug = {k for b in BLOCKS for k in b.drops} | {k for n, (p, *_) in PICKED.items() for k in by[p].drops}
    dug |= set(LAND_BLOCKS) | {o.item for o in ORES}
    none = sorted(k for k in dug if not (DROPS.get(k) or k in ORE_OF or k in LAND_CH))
    assert not none, f"dug in the game, no source in ours: {none}"


def test_gather_dirt_digs_the_land_beside():
    """#398: a meadow, earth over the stone line (world.py made_of): a gather of dirt digs the land itself, by hand."""
    env = env_with("gather", "dirt")
    assert env.encoded()["mask"][PURSUE]
    z0, sent = env.a.z, []
    for _ in range(200):
        if not env.encoded()["mask"][PURSUE] or env.a.count("dirt") >= 3:
            break
        env.step(PURSUE)
        sent.append(env.step_sent[0] if env.step_sent else None)
    state = f"dirt {env.a.count('dirt')}, at {(env.a.x, env.a.y, env.a.z)} from z {z0}, sent {sent[-8:]}"
    assert env.a.count("dirt") >= 3, state
    assert "dig_down" not in sent and env.a.z == z0, state    # (never under its own feet: no hole it stands in)


def test_dirt_is_dug_only_from_the_lands_own_ground():
    """#400: the game digs the land under grass, earth or ash (tiles.LAND); a path, a floor, a bridge it refuses, and a
    garden's tilled soil is somebody's work: none of them a source. Paved and tilled all round: no dirt from beside."""
    env = env_with("gather", "dirt")
    a = env.a
    r = len(env.obs["land"]) // 2
    assert {env.obs["land"][r][r + 1], env.obs["land"][r + 1][r]} == {"d"}, env.obs["land"][r]   # (a meadow: earth)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            env.sim.set_tile(a.x + dx, a.y + dy, ground="cobble" if (dx + dy) % 2 else "tilled")
    env.obs = env.look()
    near = {ch for row in env.obs["land"] for ch in row}
    assert near == {"-"}, near
