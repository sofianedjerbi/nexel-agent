"""The learning env over the in-process sim (rl/core.py): shapes, determinism, reward accounting."""

import random

import numpy as np
import pytest

from nexel_agent.rl.achieve import ACHIEVEMENTS, Ledger, crafter_score
from nexel_agent.rl.core import HURT, SimEnv
from rl_kit import during_next_tick, idx
from nexel_agent.rl.encode import ACTIONS, N_ACTIONS, N_CHARS, SIDE, VEC
from nexel_agent.rl.stream import look


def test_obs_shape():
    o = SimEnv(ep_ticks=200).reset(7)
    assert o["grid"].shape == (SIDE, SIDE) and o["grid"].dtype == np.uint8
    assert o["height"].shape == (SIDE, SIDE) and o["vec"].shape == (VEC,)
    assert o["grid"].max() < N_CHARS and o["grid"][SIDE // 2, SIDE // 2] != 0     # (the player, `@`)
    assert np.abs(o["height"]).max() <= 1


def rollout(seed, n=300):
    env, rng, out = SimEnv(ep_ticks=10 ** 6, roam=0), random.Random(1), []
    env.reset(seed)
    for _ in range(n):
        o, r, d, t, _ = env.step(rng.randrange(N_ACTIONS))
        out.append((o["grid"].tobytes(), o["vec"].tobytes(), r, d))
    return out


def test_deterministic():
    assert rollout(11) == rollout(11)


def test_truncates_at_episode_end():
    env = SimEnv(ep_ticks=50)
    env.reset(3)
    for i in range(100):
        _, _, d, t, info = env.step(0)
        if t:
            assert info["ticks"] >= 50 and "achievements" in info
            return
    raise AssertionError("never truncated")


def test_first_time_only_and_crafts():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    env.a.inventory.update({"wood": 12})
    rewards = [env.step(idx("craft_plank"))[1] for _ in range(8)]
    assert rewards.count(1.0) == 1 and sum(rewards) == 1.0          # craft_plank once (planks came from a craft: no collect)
    assert "craft_plank" in env.ledger.done and "collect_plank" not in env.ledger.done
    r = env.step(idx("craft_workbench"))[1] + sum(env.step(0)[1] for _ in range(3))
    from nexel_agent.rl.achieve import DEEP
    assert r == DEEP["workbench"] and env.ledger.counts["crafts"] >= 2      # (a first craft pays as deep as it is)


def test_collect_and_hurt_penalty():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    during_next_tick(env, lambda: env.a.inventory.update(fiber=2))
    _, r, *_ = env.step(0)
    assert r == 1.0 and "collect_fiber" in env.ledger.done
    during_next_tick(env, lambda: env.sim.damage(env.a, 2, "test"))
    _, r, *_ = env.step(0)
    assert abs(r + 2 * HURT) < 1e-6 and env.ledger.counts["hits"] == 1
    during_next_tick(env, lambda: setattr(env.a, "hp", env.a.hp + 2))
    _, r, *_ = env.step(0)
    assert r == 0.0                                             # (healing does not pay the loss back)


def test_a_start_one_step_from_a_tool():
    from nexel_worlds.tiles import RECIPES
    from nexel_agent.rl.starts import TOOLS
    plain, benches, ready, kinds = SimEnv(ep_ticks=100, rivals=0, folk=0), 0, 0, set()
    for seed in range(30):
        env = SimEnv(ep_ticks=100, rivals=0, folk=0, gear_pct=100)
        env.reset(seed)
        plain.reset(seed)
        assert (env.a.x, env.a.y, env.a.hunger) == (plain.a.x, plain.a.y, plain.a.hunger)      # (the same start otherwise)
        assert set(env.a.inventory) - set(plain.a.inventory) <= {"wood", "stone", "fiber"}
        benches += env.sim.near_block(env.a, "workbench") and not plain.sim.near_block(plain.a, "workbench")
        can = [t for t in TOOLS if all(env.a.count(k) >= n for k, n in RECIPES[t].inputs.items())]
        ready += bool(can)
        kinds |= set(can)
    assert 6 <= benches <= 24 and 12 <= ready < 30 and len(kinds) == 3       # (varied: a bench or not, all there or not)


def test_an_episode_rarely_starts_full():
    food = []
    for seed in range(12):
        env = SimEnv(ep_ticks=100, roam=0, rivals=0, folk=0)
        env.reset(seed)
        food.append(env.a.hunger)
    assert min(food) >= 8 and max(food) <= 20 and len(set(food)) > 3 and sum(f < 20 for f in food) >= 8


def test_death_ends_episode():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    during_next_tick(env, lambda: env.sim.damage(env.a, 100, "admin"))
    _, r, d, t, info = env.step(0)
    assert d and not t and info["died"] and r < 0


def test_failed_actions_counted():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    env.step(idx("craft_sword"))
    env.step(0)
    assert env.ledger.counts["fails"] == 1


def test_ledger_and_score():
    L = Ledger()
    assert L.unlock("survive_night") == 1.0 and L.unlock("survive_night") == 0.0
    assert L.unlock("not_a_thing") == 0.0
    assert crafter_score({}) == 0.0
    assert abs(crafter_score({a: 1.0 for a in ACHIEVEMENTS}) - 100) < 1e-9
    assert len(set(ACTIONS)) == N_ACTIONS


def test_the_same_action_again_goes_on():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    a = env.a
    env.sim.set_tile(a.x + 1, a.y, block="tree")
    for _ in range(40):                          # chopping by hand takes ~5 s: asked again each 0.5 s, it is not started over
        env.step(idx("dig_E"))
        if a.count("wood"):
            break
    assert a.count("wood") and "collect_wood" in env.ledger.done


def test_an_action_runs_till_it_ends():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    a = env.a
    env.sim.set_tile(a.x + 1, a.y, block="tree")
    t0 = env.sim.tick
    _, r, *_ = env.step(idx("dig_E"))             # one decision: the chop (~2.4 s by hand) goes to its end
    assert a.count("wood") and r >= 1.0 and env.sim.tick - t0 >= 20


def test_a_pit_is_not_a_trap():
    """Dug down three layers, the actions can cut steps up out of it (dig the land in front at head height, jump)."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(1000003)
    sim, a = env.sim, env.a

    def until_done(name, n=60):
        for _ in range(n):
            env.step(idx(name))
            if env.running and env.running[1].result is not None:
                return env.running[1].result
        return env.running[1].result

    for _ in range(3):
        assert until_done("dig_down")["ok"]
    low = sim.height(a)
    assert env.encoded()["mask"][idx("dig_at_N_2")]                  # (legal in a pit: land in front, that high)
    for _ in range(3):
        until_done("dig_at_N_2")
        can = bool(env.encoded()["mask"][idx("jump_N")])              # (the notch cut: the jump into it legal, #217)
        assert can == bool(until_done("jump_N")["ok"])                # (the mask is the game's answer, each time)
    assert sim.height(a) > low


def test_farming_and_depth_milestones():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    a = env.a
    env.sim.set_tile(a.x + 1, a.y, block="none")
    a.inventory.update({"hoe": 1, "seed": 2, "watering_can": 1})
    env.obs = look(env.sim, a)
    for name in ("dig_E_hoe", "place_seed", "water"):
        assert env.encoded()["mask"][idx(name)]
        env.step(idx(name))
        env.step(0)
    assert {"till", "plant", "water_crop", "place_seed"} <= env.ledger.done, env.ledger.done
    for _ in range(6):
        env.step(idx("dig_down"))
    assert env.sim.height(a) <= -5 and "depth_5" not in env.ledger.done      # (counted once back up)
    for _ in range(40):
        env.step(idx("climb_N") if env.encoded()["mask"][idx("climb_N")] else idx("step_N"))
        if env.sim.height(a) >= 0 and not env.sim.in_cave(a):
            break
    env.step(0)
    assert "depth_5" in env.ledger.done, env.sim.height(a)


def test_climb_out_of_a_deep_pit():
    """Ten layers down, the same action (climb N) asked again and again brings it back up."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(1000003)
    sim, a = env.sim, env.a
    for _ in range(10):
        env.step(idx("dig_down"))
    low = sim.height(a)
    assert low <= -8
    for _ in range(30):
        if env.encoded()["mask"][idx("climb_N")]:
            env.step(idx("climb_N"))
        else:
            env.step(idx("step_N"))
    assert sim.height(a) >= low + 6, (low, sim.height(a))


def test_a_sparring_partner_comes_and_can_be_beaten():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    env.rival.next = env.sim.tick + 1
    env.step(0)
    assert env.rival.on and env.rival.dist() <= 7
    hp = env.a.hp
    for _ in range(80):
        m = env.encoded()["mask"]
        env.step(idx("attack") if m[idx("attack")] else 0)
        if "defeat_player" in env.ledger.done:
            break
    assert "defeat_player" in env.ledger.done and not env.rival.on
    assert env.a.hp < hp or env.ledger.counts["hits"] >= 0


def test_each_swing_is_the_bodys_choice_and_swung_on_it_wins():
    """#150 item 9: one attack used to be a whole fight (12 swings, no flight at 1 hp). Now one attack is one swing;
    the fight goes on as long as the body chooses it, and chosen on it wins as fast."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    sim, a, rv = env.sim, env.a, env.rival
    rv.next = sim.tick + 1
    env.step(0)
    rv.a.x, rv.a.y, rv.a.z = a.x + 1, a.y, 99          # (right beside: in reach)
    env.social.hit_me[rv.a.name] = sim.tick            # (it has just hit the player)
    env.social.began[rv.a.name] = rv.a.name            # (it began it: a fight back)
    env.obs = look(sim, a)
    hp0, t0 = rv.a.hp, sim.tick
    env.step(idx("attack"))                            # one decision: one swing
    assert rv.a.hp < hp0 and "defeat_player" not in env.ledger.done, (rv.a.hp, hp0)
    for _ in range(20):                                # (swung on, decision by decision)
        if "defeat_player" in env.ledger.done:
            break
        env.step(idx("attack") if env.encoded()["mask"][idx("attack")] else 0)
    assert "defeat_player" in env.ledger.done and sim.tick - t0 <= 60, sim.tick - t0


def test_a_sparring_partner_spares_you():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    env.rival.next = env.sim.tick + 1
    for _ in range(200):
        _, _, died, _, _ = env.step(0)
        assert not died
        if env.ledger.done & {"survive_attack", "escape_attack"}:
            break
    assert "survive_attack" in env.ledger.done


def test_another_one_while_one_sits_in_the_pack_costs_a_little():
    """A second mailbox while one is unused in the pack costs WASTE; planks (a material) and walls (a room) never."""
    from nexel_agent.rl.achieve import KEEP, WASTE
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    L = env.ledger
    assert "plank" in KEEP and "wood_wall" in KEEP and "mailbox" not in KEEP
    assert L.result("craft", {"recipe": "mailbox"}, {"ok": True}, have=lambda k: 1) > 0           # (the first: paid)
    assert L.result("craft", {"recipe": "mailbox"}, {"ok": True}, have=lambda k: 2) == -WASTE
    assert L.result("craft", {"recipe": "mailbox"}, {"ok": True}, have=lambda k: 1) == 0          # (the last one went)
    L.result("craft", {"recipe": "plank"}, {"ok": True}, have=lambda k: 4)
    assert L.result("craft", {"recipe": "plank"}, {"ok": True}, have=lambda k: 8) == 0



@pytest.mark.parametrize("dx,dy", [(2, 0), (1, 1), (0, -1), (-2, 1)])
def test_a_bed_in_reach_is_slept_in_wherever_it_stands(dx, dy):
    """The game's sleep takes a bed within its reach by where it is (sim/needs.py, bodies.target with x, y). The
    command sent the way the body faced, so a bed in reach elsewhere was "grass, not a bed": r68, 95 times."""
    from nexel_agent.rl.encode import to_command
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    for i in range(-3, 4):
        for j in range(-3, 4):
            if i or j:
                sim.set_tile(a.x + i, a.y + j, block="none")
    sim.set_tile(a.x + dx, a.y + dy, block="bed")
    env.obs = look(sim, a)
    assert env.encoded()["mask"][idx("sleep")]
    tool, args = to_command(idx("sleep"), env.obs, "S", env.social, None)
    assert (args.get("x"), args.get("y")) == (a.x + dx, a.y + dy), args
    env.step(idx("sleep"))
    assert "sleep_bed" in env.ledger.done, (dx, dy, env.ledger.done)


def _beds_on_heights(beds):
    """A cleared patch round the body, a bed on each (dx, dy, layers above or below its land)."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    z0 = sim.height(a)
    for i in range(-3, 4):
        for j in range(-3, 4):
            if i or j:
                sim.set_tile(a.x + i, a.y + j, block="none")
    for dx, dy, up in beds:
        sim.world.set(a.x + dx, a.y + dy, level=z0 + up)
        sim.set_tile(a.x + dx, a.y + dy, block="bed")
    env.obs = look(sim, a)
    return env, sim, a


@pytest.mark.parametrize("dx,dy", [(1, 0), (2, 2), (3, 1)])
@pytest.mark.parametrize("up", [-7, -5, -3, 0, 3, 4, 5, 6, 7])
def test_a_bed_is_offered_only_when_the_game_takes_it_at_its_height(dx, dy, up):
    """#244: the mask offered a bed by its place on the map alone, so one 2.5+ tiles above or below (beside: from 7
    layers; at the corner (2, 2): from 5) was offered, then refused "out of reach"; and (3, 1), in the game's reach with
    its lead, was never offered. The mask is the game's verdict."""
    from nexel_agent.rl.encode import to_command
    env, sim, a = _beds_on_heights([(dx, dy, up)])
    x, y = a.x + dx, a.y + dy
    takes = sim.within(a, "use", x, y, sim.world.stands(x, y)) and not sim.land_between(a, x, y, sim.world.stands(x, y))
    state = f"bed ({dx},{dy}) {up:+} layers, me z {sim.height(a)}, bed at {sim.world.stands(x, y)}, game takes {takes}"
    assert bool(env.encoded()["mask"][idx("sleep")]) == takes, state
    if takes:
        assert to_command(idx("sleep"), env.obs, "S", env.social, None)[1] == {"x": x, "y": y}, state
        env.step(idx("sleep"))
        assert "sleep_bed" in env.ledger.done, (state, env.ledger.done)


def test_the_bed_slept_in_is_the_nearest_the_game_takes():
    """#244: the nearest bed on the map, 7 layers up beside it, is out of reach; the one two tiles off on its own land
    is the one the sleep goes to."""
    from nexel_agent.rl.encode import to_command
    env, sim, a = _beds_on_heights([(1, 0, 7), (-2, 0, 0)])
    assert env.encoded()["mask"][idx("sleep")]
    assert to_command(idx("sleep"), env.obs, "S", env.social, None)[1] == {"x": a.x - 2, "y": a.y}
    env.step(idx("sleep"))
    assert "sleep_bed" in env.ledger.done, env.ledger.done




def _bed_by_the_land(kind):
    """A cleared patch round the body and a bed beside it (#250), as the scene `kind` lays the land round them."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    w, z0, x, y = sim.world, sim.height(a), a.x + 1, a.y
    for i in range(-3, 4):
        for j in range(-3, 4):
            if i or j:
                sim.set_tile(a.x + i, a.y + j, block="none")
    if kind == "up, a roof over me":                  # its own column shut on the way up
        w.set(x, y, level=z0 + 2)
        w.set_cell(a.x, a.y, z0 + 2, True)
    elif kind == "down, under the land":              # the bed's own column shut over it: a cave
        w.set(x, y, level=z0 - 3)
        w.set_cell(x, y, z0, True)
    elif kind == "down, open":
        w.set(x, y, level=z0 - 3)
    elif kind.startswith("stood"):                    # up where it stood, a tunnel dug under it to my floor
        up = 7 if kind == "stood 7 up, a roof high over me" else 2
        if up == 7:                                   # (a roof over me reads the land by its floors)
            w.set_cell(a.x, a.y, z0 + 11, True)
        w.set(x, y, level=z0 + up)
        sim.set_tile(x, y, block="bed")
        for c in range(z0 + up - 1, z0, -1):
            w.set_cell(x, y, c, False)
    if w.block(x, y) != "bed":
        sim.set_tile(x, y, block="bed")
    env.obs = look(sim, a)
    return env, sim, a, x, y


@pytest.mark.parametrize("kind", ["up, a roof over me", "down, under the land", "down, open", "stood 2 up",
                                  "stood 7 up, a roof high over me"])
def test_a_bed_behind_the_land_or_up_where_it_stood_is_offered_as_the_game_takes_it(kind):
    """#250: the mask asked the game's in_reach but not its land_between, and read a bed's height off the land's level
    (heights), not where it stands (world.stands): a bed beside it over a tunnel's roof, or in a cave under the land,
    was offered and refused "behind the land"; one left up 7 layers over a tunnel, from under a roof, read as on the
    floor. The view says both from the land sent (stream.py reached): the mask is the game's verdict."""
    from nexel_agent.rl.encode import to_command
    env, sim, a, x, y = _bed_by_the_land(kind)
    z = sim.world.stands(x, y)
    takes = sim.within(a, "use", x, y, z) and not sim.land_between(a, x, y, z)
    state = f"{kind}: me z {sim.height(a)}, bed at {z} (level {sim.world.level(x, y)}), game takes {takes}"
    assert bool(env.encoded()["mask"][idx("sleep")]) == takes, state
    if takes:
        assert to_command(idx("sleep"), env.obs, "S", env.social, None)[1] == {"x": x, "y": y}, state
        env.step(idx("sleep"))
        assert "sleep_bed" in env.ledger.done, (state, env.ledger.done)


def _lay(env, x, y, z, item):
    """A piece laid with the game's own place, and kept in mind as the env keeps it (social.achieved)."""
    a, args = env.a, {"x": x, "y": y, "z": z, "item": item}
    a.inventory[item] = a.inventory.get(item, 0) + 1
    act = env.sim.submit(a, "place", dict(args))
    while act.result is None:
        env.sim.step()
    assert act.result.get("ok"), (args, act.result)
    env.social.achieved("place", args, True, env.sim.tick, 99.0)


@pytest.mark.parametrize("item,high,climbs", [("plank", 2, True), ("plank", 3, False), ("stone_block", 3, True)])
def test_a_wall_it_built_is_climbed_unless_a_built_cell_is_under_another(item, high, climbs):
    """The game digs a built cell (a plank, a roof) only with nothing on top of it (sim/storeys.py "take the block on
    top of it first"); the climb digs ahead at head height, so its own plank wall three high is refused, dig and jump
    both (r68: 3020 refused digs in 21 episodes, all at its own house). Stone and earth laid are land, as the land a
    pit or a hill is: climbed at any height. After a climb's dig took its top plank, that plank is no longer kept."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    x, y, z0 = a.x, a.y - 1, sim.height(a)
    for ty in (y, y - 1):                                            # (the wall in front, and the tile behind it)
        sim.set_tile(x, ty, block="none")                            # (its flower picked: nothing in the way)
        for z in range(z0 + 1, z0 + high + 1):
            _lay(env, x, ty, z, item)
    env.obs = look(sim, a)
    env.social.see(env.obs)                                          # (as each step of the env sees)
    assert bool(env.encoded()["mask"][idx("climb_N")]) == climbs, (item, high, env.social.built)
    fails = env.ledger.counts["fails"]
    env.step(idx("climb_N"))                                         # (asked anyway: what the game does)
    assert (sim.height(a) > z0) == climbs and (env.ledger.counts["fails"] > fails) != climbs, (sim.height(a), z0)
    if climbs and item == "plank":
        assert (x, y, z0 + 2) not in env.social.built and (x, y, z0 + 2, "block") not in env.social.up_laid
        assert (x, y - 1, z0 + 2) in env.social.built and (x, y - 1, z0 + 2, "block") in env.social.up_laid   # (stands)


def _do(env, tool, args):
    """A tool sent as the env sends it: from its last look, the result told (achieved), then the next look."""
    sim, a = env.sim, env.a
    env.social.see(look(sim, a))
    act = sim.submit(a, tool, dict(args))
    while act.result is None:
        sim.step()
    res = act.result
    env.social.achieved(tool, args, bool(res.get("ok")), sim.tick, 99.0, res.get("to"), res.get("cell"), res.get("error"))
    env.obs = look(sim, a)
    env.social.see(env.obs)
    return res


def test_its_own_dig_forgets_the_block_the_game_took_and_only_that():
    """A plank dug with no height named (the game picks it) is forgotten; a dig that took the chair standing on a
    plank keeps the plank, which stands (the game's event says what went: storeys.py take_block)."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    x, y, z0 = a.x, a.y - 1, sim.height(a)
    sim.set_tile(x, y, block="none")
    for z in (z0 + 1, z0 + 2):
        _lay(env, x, y, z, "plank")
    assert _do(env, "dig", {"dir": "N"}).get("ok")
    gone = [z for z in (z0 + 1, z0 + 2) if sim.floors.get(x, y, z) is None]
    assert gone and all((x, y, z) not in env.social.built for z in gone), (gone, env.social.built)
    assert all((x, y, z) in env.social.built for z in (z0 + 1, z0 + 2) if z not in gone)
    top = max(z for z in (z0 + 1, z0 + 2) if z not in gone)
    sim.set_block(x, y, top, "plank", "chair", by=a)                # (a chair stood on its plank: the cell's own thing)
    res = _do(env, "dig", {"dir": "N", "z": top})
    assert res.get("ok") and "chair" in (res.get("got") or {}), res
    assert sim.floors.get(x, y, top) is not None and (x, y, top) in env.social.built, (sim.floors.get(x, y, top), env.social.built)


def test_with_ach_0_the_achievements_are_counted_not_paid():
    """r69's analysis: the one-shot achievements paid 6-7x a person goal while one was on, so the body left the person
    to build (24% of its picks, r63 3%), and they are mostly the skill's doing. With ach=0 they are unlocked and
    counted as ever (metrics, the done-bits it sees) but add nothing; goals, hurt, death and the goal shaping stay."""
    import numpy as np
    runs = {}
    for ach in (1, 0):
        env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, ach=ach)
        env.reset(5)
        rng, total, over = np.random.default_rng(0), 0.0, []
        for _ in range(120):
            o = env.encoded()
            legal_ = np.flatnonzero(o["mask"])
            done0 = len(env.ledger.done)
            r = env.step(int(rng.choice(legal_)))[1]
            total += r
            if not ach and len(env.ledger.done) > done0 and r > 1.0:     # (an unlock paid: more than a goal's pay)
                over.append((sorted(env.ledger.done)[-1], r))
        runs[ach] = (set(env.ledger.done), total)
        assert not over, over
    assert runs[1][0] == runs[0][0] and runs[1][0], runs                # (the same unlocked, counted)
    assert runs[1][1] > runs[0][1] + 1.0, runs                          # (paid only with ach=1)


@pytest.mark.parametrize("land, planks, climbs", [(0, 3, False), (0, 2, True), (3, 0, True), (2, 1, True), (1, 2, False)])
def test_a_wall_it_did_not_lay_is_climbed_as_the_game_shows_it(land, planks, climbs):
    """#198: live, 416 climb parts were refused at a plank wall of an earlier session, unknown to its memory of what
    it laid. What is seen says it now (observe's built layer, nexel-worlds#622): a built cell under another at head
    height is masked; land, and a plank over land, are climbed."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    x, y, z0 = a.x, a.y - 1, sim.height(a)
    for ty in (y, y - 1):
        sim.set_tile(x, ty, block="none")
        if land:
            sim.world.set(x, ty, level=z0 + land)
        for z in range(z0 + land + 1, z0 + land + planks + 1):
            sim.set_block(x, ty, z, "plank")                             # (not laid by it: nothing in its memory)
    env.obs = look(sim, a)
    assert not planks or "built" in env.obs, env.obs.keys()               # (the game shows it: nexel-worlds#623)
    env.social.see(env.obs)
    assert bool(env.encoded()["mask"][idx("climb_N")]) == climbs, (land, planks, env.obs.get("built"))
    a.inventory["pickaxe"], env.facing = 1, "N"                          # (the plain dig, a pickaxe: head height first)
    env.obs = look(sim, a)
    assert bool(env.encoded()["mask"][idx("dig_N_pickaxe")]) == climbs, env.obs.get("built")
    fails = env.ledger.counts["fails"]
    env.step(idx("climb_N"))                                             # (asked anyway: what the game does)
    assert (sim.height(a) > z0) == climbs and (env.ledger.counts["fails"] > fails) != climbs, (sim.height(a), z0)
    if not climbs:                                                       # (the wall stands: the plain dig asked too)
        act = sim.submit(a, "dig", {"dir": "N", "with": "pickaxe"})
        while act.result is None:
            sim.step()
        assert act.result.get("error") == "bad_target", act.result


@pytest.mark.parametrize("roofed", [False, True])
def test_a_climb_digs_over_its_head_only_when_a_block_is_there(roofed):
    """#198: live, outside a cave under a built roof the climb jumped with a block over its head (168 refused, 'no room
    over your head') and dug up into nothing in a tall cave (15): the game says it now (self.over_head, nexel-worlds#629)."""
    from nexel_agent.rl.core import split
    from nexel_agent.rl.encode import to_command
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    a.inventory["pickaxe"] = 1
    z0 = sim.height(a)
    sim.set_tile(a.x, a.y - 1, block="none")
    sim.world.set(a.x, a.y - 1, level=z0 + 1)                           # (a step up, N)
    if roofed:
        sim.set_block(a.x, a.y, z0 + 2, "plank")                       # (a plank over its head: a roof, not a cave's land)
    env.obs = look(sim, a)
    assert "over_head" in env.obs["self"], env.obs["self"]               # (the game says it: nexel-worlds#629)
    assert not env.obs["self"].get("in_cave"), env.obs["self"]          # (outside a cave: in_cave told it nothing)
    cmd = to_command(idx("climb_N"), env.obs, "N", env.social, None)
    assert [s[1].get("dir") for s in split(cmd) if s[0] == "dig"][:1] == (["up"] if roofed else []), cmd
    env.step(idx("climb_N"))
    assert sim.height(a) == z0 + 1, (sim.height(a), z0, cmd)


def test_in_a_tall_cave_a_climb_does_not_dig_up_into_nothing():
    """in_cave is land at any height over it: in a cave whose roof is high, nothing is over its head (15 refused)."""
    from nexel_agent.rl.core import split
    from nexel_agent.rl.encode import to_command
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    z0 = sim.height(a)
    sim.set_tile(a.x, a.y - 1, block="none")
    sim.world.set(a.x, a.y - 1, level=z0 + 1)
    sim.world.set_cell(a.x, a.y, z0 + 6, True)                          # (the cave's roof, high over its head)
    env.obs = look(sim, a)
    assert env.obs["self"].get("in_cave") and env.obs["self"]["over_head"] is False, env.obs["self"]
    cmd = to_command(idx("climb_N"), env.obs, "N", env.social, None)
    assert "up" not in [s[1].get("dir") for s in split(cmd) if s[0] == "dig"], cmd


def test_under_its_own_home_roof_the_climb_is_masked():
    """Its dig up would take its own roof's plank (the review of #198's fix): the home guard holds for it too."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    z0 = sim.height(a)
    sim.set_tile(a.x, a.y - 1, block="none")
    sim.world.set(a.x, a.y - 1, level=z0 + 1)
    sim.set_block(a.x, a.y, z0 + 2, "plank")
    env.obs = look(sim, a)
    assert env.encoded()["mask"][idx("climb_N")]                        # (another's roof, or none of its own here)
    env.social.built.add((a.x, a.y, z0 + 2))                            # (it laid that plank: its own roof)
    assert not env.encoded()["mask"][idx("climb_N")]


def test_the_climb_does_not_dig_through_a_wall_of_its_own_home():
    """Loop hunt on the w world: inside its stone hut, the body chose climb_E and climb_N, whose dig at head height took
    the wall's upper block out of the home it had just laid (two holes at z 2, so the judge read the home 0 of 6 and the
    build laid them again no more, as it counted them laid). A block the game said it laid (stone is land too, so social.built
    does not keep it) is not a climb's dig either."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    z0 = sim.height(a)
    sim.set_tile(a.x, a.y - 1, block="none")
    sim.world.set(a.x, a.y - 1, level=z0 + 1)
    env.obs = look(sim, a)
    assert env.encoded()["mask"][idx("climb_N")]                        # (a ledge, nobody's home: climbed as ever)
    env.social.up_laid.add((a.x, a.y - 1, z0 + 2, "block"))            # (it laid a block there, as the game answered)
    assert env.encoded()["mask"][idx("climb_N")]                        # (off its home: a block laid is land, climbed)
    env.social.home = (a.x, a.y - 1)                                    # (on its home: its wall's block, not dug)
    assert not env.encoded()["mask"][idx("climb_N")]


@pytest.mark.parametrize("up, roofed, can", [(0, False, True), (1, False, True), (1, True, False), (2, False, False)])
def test_a_jump_is_masked_as_the_game_lands_it(up, roofed, can):
    """#208: the plain jump had no mask: onto a step two layers high, or one with a block over its head, the game
    refuses it ('too high to jump', 'no room over your head'): 14 and more refused live."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    z0 = sim.height(a)
    sim.set_tile(a.x, a.y - 1, block="none")
    sim.world.set(a.x, a.y - 1, level=z0 + up)
    if roofed:
        sim.set_block(a.x, a.y, z0 + 2, "plank")
    env.obs = look(sim, a)
    assert bool(env.encoded()["mask"][idx("jump_N")]) == can, (up, roofed, env.obs["self"].get("over_head"))
    act = sim.submit(a, "jump", {"dir": "N"})
    while act.result is None:
        sim.step()
    assert bool(act.result.get("ok")) == can, act.result


def test_up_a_notch_cut_and_up_a_ladder_the_masks_say_what_the_game_lands():
    """#217's review: the heights show a column's top, not a notch cut at head height nor a ladder's reach; the masks
    read the game's own landing (self.step_up, jump_up: nexel-worlds#630)."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    x, y, h = a.x, a.y, sim.height(a)
    sim.set_tile(x, y - 1, block="none")
    sim.world.set(x, y - 1, level=h + 3)                                 # (a cliff N...)
    sim.world.set_cell(x, y - 1, h + 2, False)                           # (...a notch cut at head height)
    env.obs = look(sim, a)
    assert "jump_up" in env.obs["self"], env.obs["self"]
    assert env.encoded()["mask"][idx("jump_N")]
    env.step(idx("jump_N"))
    assert sim.height(a) == h + 1
    env2 = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env2.reset(5)
    sim, a = env2.sim, env2.a
    x, y = a.x, a.y
    for i in (-1, 0, 1):
        sim.world.set(x + i, y - 2, level=6)
    sim.set_tile(x, y - 1, block="ladder")
    a.x, a.y = x, y - 1                                                  # (on the ladder)
    env2.obs = look(sim, a)
    assert env2.encoded()["mask"][idx("step_N")], env2.obs["self"].get("step_up")
    env2.step(idx("step_N"))
    assert sim.height(a) == 6


def test_a_climb_under_a_block_the_game_refuses_to_dig_is_masked_from_that_stand_and_asked_again_after():
    """#257: a climb starts with the dig up; the game refused it (need_tool) TRIES times from this stand: the climb is
    not offered from there, until a new try (the refusal is recorded from the climb's own dig up, as any dig)."""
    from nexel_agent.rl.site import TRIES
    from nexel_agent.rl.social import reach_again
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    x, y, z0 = a.x, a.y - 1, sim.height(a)
    sim.set_tile(x, y, block="none")
    sim.world.set(x, y, level=z0 + 1)
    env.obs = look(sim, a)
    env.obs["self"]["over_head"] = True
    env.social.see(env.obs)
    ok = lambda: bool(env.encoded()["mask"][idx("climb_N")])           # noqa: E731
    assert ok()
    for i in range(TRIES):
        env.social.achieved("dig", {"dir": "up"}, False, i, 99, why="needs a better tool", code="need_tool", stand=(a.x, a.y))
    assert not ok()
    reach_again(env.social)
    assert ok()


def test_a_climb_whose_dig_ahead_the_game_refused_there_goes_without_it_till_it_would_take_another_tool():
    """#312: live, a climb's dig ahead at head height was refused need_tool ("tilling needs a hoe") 216 times on 20
    cells, never recorded, while every one of those climbs still went up (the jump alone: in a cave the dig ahead is
    sent blind). Each refusal is kept at the cell beside where it stood (the dig is answered after the climb's jump
    has moved it); refused REFUSED times there, the climb is still offered and still climbs, without the dig ahead,
    while it would take the same tool; with a pickaxe the dig ahead is sent again."""
    from nexel_agent.rl.core import split
    from nexel_agent.rl.encode import to_command
    from nexel_agent.rl.social import REFUSED
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    a.inventory.pop("pickaxe", None)
    x0, y0, z0 = a.x, a.y, sim.height(a)
    for ty in (y0 - 1, y0 - 2):
        sim.set_tile(x0, ty, block="none")
        sim.world.set(x0, ty, level=z0 + 1)                            # (a step up, N)

    def digs_ahead():                                                   # (back at the foot of the step: offered, and
        a.x, a.y, a.z = x0, y0, z0                                      #  whether its calls dig ahead)
        env.obs = look(sim, a)
        env.obs["self"]["in_cave"] = True               # (its dig ahead sent, as live: the view read a cave there)
        env.social.see(env.obs)
        assert env.encoded()["mask"][idx("climb_N")], env.social.__dict__.get("refused")
        cmd = to_command(idx("climb_N"), env.obs, "N", env.social, None)
        return any(s[0] == "dig" and s[1].get("dir") == "N" for s in split(cmd))

    for k in range(REFUSED + 2):
        ahead = digs_ahead()
        assert ahead == (k < REFUSED), (k, env.social.__dict__.get("refused"))
        fails = env.ledger.counts["fails"]
        env.step(idx("climb_N"))
        assert env.ledger.counts["fails"] == fails + ahead and sim.height(a) == z0 + 1, (k, env.ledger.counts["fails"] - fails, sim.height(a))
    kept = env.social.__dict__.get("refused", {})
    assert set(kept) == {(x0, y0 - 1, z0 + 2)}, kept                     # (the cell ahead of where it stood)
    a.inventory["pickaxe"] = 1                                          # (another tool it would take: sent again)
    assert digs_ahead(), kept


def test_a_climb_whose_jump_only_hops_there_is_not_offered_from_that_height():
    """#330: live, 2680 climb_N (76% of a session) at two tiles, the body never moving: the land north was level with
    its own, under an overhang (its floor at the body's height, air over it, land at z+3), and outside a cave the
    heights show a column's top - read as a wall three up, the climb offered. Its dig ahead at head height is air (read
    as tilling, refused); its jump the game answers ok, `hopped`, with no move. A jump there that only hopped REFUSED
    times from this height (social.hopped, as the mine reads it): the climb is not offered."""
    from nexel_worlds.cells import runs_col
    from nexel_agent.rl.social import REFUSED
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    a.inventory["wood_pickaxe"] = 1
    x0, y0, z0 = a.x, a.y, sim.height(a)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            sim.set_tile(x0 + dx, y0 + dy, block="none")
            sim.world.set(x0 + dx, y0 + dy, level=z0)
    x, y = x0, y0 - 1                                                   # (north, as dev_col lays it: solid up to z0,
    sim.raze(x, y)                                                      #  empty up to z0 + 2, solid up to z0 + 3)
    sim.world.chunk(x >> 5, y >> 5).cols[(y & 31) * 32 + (x & 31)] = runs_col([z0, z0 + 2, z0 + 3])
    sim.world.relay(x, y)
    sim.set_tile(x, y, cause="dev", ores=True)

    def offered():                                                      # (from where it stood, at its height)
        a.x, a.y, a.z = x0, y0, z0
        env.obs = look(sim, a)
        env.obs["self"].pop("step_in", None)            # (the game's landing not sent, as before #331, which reads it
        env.social.see(env.obs)                         #  first: the hops are what is left to tell)
        return bool(env.encoded()["mask"][idx("climb_N")])

    for k in range(REFUSED):
        assert offered(), (k, env.social.__dict__.get("refused"))
        env.step(idx("climb_N"))
        assert (a.x, a.y) == (x0, y0), (k, a.x - x0, a.y - y0)          # (the game's answer: a hop, no move)
    assert not offered(), env.social.__dict__.get("refused")


def test_a_climb_whose_jump_the_game_refuses_blocked_is_not_offered_from_that_height():
    """#299 (hunt, world w): `jump dir=E` refused `blocked` ("a wall, too high to jump") 30 times, climb_E offered each
    tick: the climb's jump was refused and held as a shut way (social.shut) but only a hop (#333) masked the climb.
    A jump there refused REFUSED times from this height: the climb is not offered."""
    from nexel_worlds.cells import runs_col
    from nexel_agent.rl.social import REFUSED
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    a.inventory["wood_pickaxe"] = 1
    x0, y0, z0 = a.x, a.y, sim.height(a)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            sim.set_tile(x0 + dx, y0 + dy, block="none")
            sim.world.set(x0 + dx, y0 + dy, level=z0)
    x, y = x0, y0 - 1
    sim.raze(x, y)
    sim.world.chunk(x >> 5, y >> 5).cols[(y & 31) * 32 + (x & 31)] = runs_col([z0, z0 + 2, z0 + 3])
    sim.world.relay(x, y)
    sim.set_tile(x, y, cause="dev", ores=True)

    def offered():
        a.x, a.y, a.z = x0, y0, z0
        env.obs = look(sim, a)
        env.obs["self"].pop("step_in", None)
        env.social.see(env.obs)
        return bool(env.encoded()["mask"][idx("climb_N")])

    for k in range(REFUSED):
        assert offered(), (k, env.social.__dict__.get("refused"))
        env.social.achieved("jump", {"dir": "N"}, False, k, 0.0, code="blocked", stand=(x0, y0),
                            why="N is a wall, too high to jump")
    assert not offered(), env.social.__dict__.get("refused")


def test_under_an_overhang_the_step_in_is_offered_and_the_climb_is_not():
    """#331: live (#330), the land north was level with the body's, under an overhang (its floor at the body's height,
    air over it, land at z+3); outside a cave the heights show a column's top, read as a wall three up: the step was
    masked, the climb offered (its jump only hops). The game's own landing (stream.climbs step_in, bodies.lands) says
    a step there goes in at its height: the step is offered and walks, the climb is not offered."""
    from nexel_worlds.cells import runs_col
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    x0, y0, z0 = a.x, a.y, sim.height(a)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            sim.set_tile(x0 + dx, y0 + dy, block="none")
            sim.world.set(x0 + dx, y0 + dy, level=z0)
    x, y = x0, y0 - 1                                                   # (north, as dev_col lays it: solid up to z0,
    sim.raze(x, y)                                                      #  empty up to z0 + 2, solid up to z0 + 3)
    sim.world.chunk(x >> 5, y >> 5).cols[(y & 31) * 32 + (x & 31)] = runs_col([z0, z0 + 2, z0 + 3])
    sim.world.relay(x, y)
    sim.set_tile(x, y, cause="dev", ores=True)
    env.obs = look(sim, a)
    env.social.see(env.obs)
    mask = env.encoded()["mask"]
    state = f"self {env.obs['self']}, heights {(env.obs.get('heights') or [])[9:12]}"
    assert mask[idx("step_N")] and not mask[idx("climb_N")], state
    env.step(idx("step_N"))
    assert (a.x, a.y, sim.height(a)) == (x0, y0 - 1, z0), ((a.x, a.y, sim.height(a)), state)


def test_a_wood_pickaxe_digs_as_a_pickaxe():
    """#332: live (#330), the body carried a wood_pickaxe and its climbs dug by hand: tool_for wanted an item named
    "pickaxe". The game takes any tier (ores.best_tool, underground.pickaxe): the ore's dig is offered with the wood
    one, sends it, and the game takes the ore; the climb and the dig down send it too."""
    from nexel_agent.rl.encode import to_command
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a = env.sim, env.a
    a.inventory = {"wood_pickaxe": 1}
    x, y = a.x, a.y - 1
    sim.set_tile(x, y, block="ore")
    env.facing = "N"
    env.obs = look(sim, a)
    env.social.see(env.obs)
    state = f"inventory {a.inventory}, north {sim.world.block(x, y)}"
    assert env.encoded()["mask"][idx("dig_N_pickaxe")], state
    for act in ("dig_N_pickaxe", "dig_N", "climb_N", "dig_down"):
        cmd = to_command(idx(act), env.obs, "N", env.social, None)
        assert cmd[1].get("with") == "wood_pickaxe", (act, cmd, state)
    fails = env.ledger.counts["fails"]
    env.step(idx("dig_N_pickaxe"))
    assert env.ledger.counts["fails"] == fails and sim.world.block(x, y) == "none", (sim.world.block(x, y), state)


@pytest.mark.parametrize("phase,wakes_there,offered", [(.3, True, False), (.3, False, True), (.8, True, True), (.8, False, True)])
def test_sleep_is_offered_when_it_does_something(phase, wakes_there, offered):
    """#260: live, by day, the body slept 1297 of 1506 decisions in the bed it already woke at; the game's sleep by
    day only sets where you wake ("why": "day"), so there it did nothing and the home stood unbuilt. Sleep is offered
    at night, or by day while it does not yet wake at that bed."""
    from nexel_worlds.sim.constants import DAY_TICKS
    env, sim, a = _beds_on_heights([(1, 0, 0)])
    sim.tick = sim.tick - sim.tick % DAY_TICKS + int(phase * DAY_TICKS)      # (that time of the same day)
    a.spawn = [a.x + 1, a.y] if wakes_there else None
    env.obs = look(sim, a)
    state = f"tick {sim.tick} (phase {phase}), spawn {env.obs['self'].get('spawn')}, bed at {(a.x + 1, a.y)}"
    assert bool(env.encoded()["mask"][idx("sleep")]) == offered, state
    if offered and phase < .75:                          # (by day, what it does: it wakes at that bed now; at night
        env.step(idx("sleep"))                           #  it lies down till dawn, a long act)
        assert (env.obs["self"].get("spawn") or [])[:2] == [a.x + 1, a.y], (state, env.obs["self"].get("spawn"))


def test_a_bed_someone_else_lies_in_is_not_offered_till_they_get_up():
    """#278: another player lying in the bed (sim/sleeping.py lying) and the game refuses the sleep, bed_taken; the mask
    offered it. The view knows who lies where from the game's "sleep" events, told to every page as the browser hears
    them (views.py, state.js sleepSaid): down, up, the night passed; and nobody lies in a bed by day."""
    from nexel_worlds.sim.constants import DAY_TICKS
    env, sim, a = _beds_on_heights([(1, 0, 0)])
    sim.tick = sim.world.tick = sim.tick - sim.tick % DAY_TICKS + int(.8 * DAY_TICKS)      # (night)
    b = sim.login("Bea", "tok-bea")
    b.x, b.y = a.x + 2, a.y                                         # (beside the bed, east of it)
    lie = sim.submit(b, "sleep", {"x": a.x + 1, "y": a.y})
    for _ in range(10):
        if sim.lying:
            break
        sim.step()
    assert sim.lying, lie.result
    sight = env.sight
    take = lambda: bool(env.encoded()["mask"][idx("sleep")])        # noqa: E731
    env.obs = sight.observe()
    assert env.obs.get("beds_taken") == [[1, 0, 0]] and not take(), (env.obs.get("beds_taken"), sim.lying)
    mine = sim.submit(a, "sleep", {"x": a.x + 1, "y": a.y})         # (the game says so too)
    while mine.result is None:
        sim.step()
    assert mine.result.get("error") == "bed_taken", mine.result
    from nexel_agent.rl.stream import SimSight
    late = SimSight(sim, a)                                         # (a view made after she lay down: no "down" heard)
    assert "beds_taken" not in late.observe()
    late.view.answered("sleep", {"x": a.x + 1, "y": a.y}, mine.result, sim.tick)   # (the refusal names her: she lies there)
    assert late.observe().get("beds_taken") == [[1, 0, 0]], mine.result   # (the bed it aimed at, as it saw it)
    sim.logout(b)                                                   # (gone: out of its bed, and "up" told)
    for _ in range(10):
        if not sim.lying:
            break
        sim.step()
    env.obs = sight.observe()
    assert "beds_taken" not in env.obs and take(), (env.obs.get("beds_taken"), sim.lying)


@pytest.mark.parametrize("scene", ["over a land bed", "alone", "beside a land bed under an empty floor"])
def test_a_bed_upstairs_is_offered_and_slept_in_where_it_lies(scene):
    """#278: a bed laid on a built floor is no char of the grid (the land's), so the mask never offered it; and a bed of
    the land under a floor was offered, though the game reaches the floor there, not the bed under it (nexel-worlds#670).
    The view's beds are the game's own choice (sleeping.py bed_at, as nexel-worlds#674 gives it to the land sent): the
    one upstairs, at its floor's height, and the sleep lies in it. ("beside...": the land bed is nearer on the map, the
    one upstairs a tile further: the grid's mask picked the land's, which the game refuses, no_bed.)"""
    from nexel_worlds.sim.constants import DAY_TICKS
    from nexel_agent.rl import bed
    env, sim, a = _beds_on_heights([])
    z0 = sim.height(a)
    x, y = (a.x + 2, a.y) if scene.startswith("beside") else (a.x + 1, a.y)
    if scene == "over a land bed":
        sim.world.set(x, y, block="bed")                            # (the land's own bed, under the floor)
    if scene.startswith("beside"):
        sim.world.set(a.x + 1, a.y, block="bed")                    # (a land bed nearer, under an empty floor)
        sim.set_block(a.x + 1, a.y, z0 + 5, "plank")
    sim.set_block(x, y, z0 + 5, "plank", "bed")                     # (a floor, a bed on it)
    sim.set_block(a.x, a.y, z0 + 5, "plank")                        # (and you up on a floor beside it)
    a.z = z0 + 5
    sim.tick = sim.world.tick = sim.tick - sim.tick % DAY_TICKS + int(.8 * DAY_TICKS)      # (night)
    env.obs = look(sim, a)
    state = f"beds {env.obs.get('beds')}, in_reach {bed.in_reach(env.obs)}, me {(a.x, a.y, sim.height(a))}, bed at {(x, y, z0 + 5)}"
    assert bed.in_reach(env.obs) == {"x": x, "y": y} and bool(env.encoded()["mask"][idx("sleep")]), state
    act = sim.submit(a, "sleep", bed.in_reach(env.obs))
    for _ in range(10):
        if act.result is not None or sim.lying:
            break
        sim.step()
    assert sim.lying.get(a.id) == (x, y, z0 + 5), (state, act.result, sim.lying)


def _beds_stacked():
    """A bed of the land east, a bed on a floor 5 layers over it, and you up on a floor beside them (#676)."""
    env, sim, a = _beds_on_heights([])
    x, y, z0 = a.x + 1, a.y, sim.height(a)
    sim.world.set(x, y, block="bed")
    sim.set_block(x, y, z0 + 5, "plank", "bed")
    sim.set_block(a.x, a.y, z0 + 5, "plank")
    a.z = z0 + 5
    return env, sim, a, x, y, z0


def test_someone_in_the_land_bed_leaves_the_one_upstairs_on_its_tile_offered():
    """#676: the sleep events said x and y, so someone lying in the land bed under a bed upstairs read as both taken,
    and the one the game's sleep lies in, upstairs and free, was not offered. The events say its height now."""
    from nexel_worlds.sim.constants import DAY_TICKS
    from nexel_agent.rl import bed
    env, sim, a, x, y, z0 = _beds_stacked()
    sim.tick = sim.world.tick = sim.tick - sim.tick % DAY_TICKS + int(.8 * DAY_TICKS)      # (night)
    b = sim.login("Bea", "tok-bea")
    b.x, b.y, b.z = x + 1, y, z0                                    # (down on the land, east of the land bed)
    lie = sim.submit(b, "sleep", {"x": x, "y": y})
    for _ in range(10):
        if sim.lying:
            break
        sim.step()
    assert sim.lying.get(b.id) == (x, y, z0), (lie.result, sim.lying)
    env.obs = env.sight.observe()
    state = f"taken {env.obs.get('beds_taken')}, beds {env.obs.get('beds')}, lying {sim.lying}"
    assert env.obs.get("beds_taken") == [[1, 0, -5]] and bed.in_reach(env.obs) == {"x": x, "y": y}, state
    assert bool(env.encoded()["mask"][idx("sleep")]), state
    mine = sim.submit(a, "sleep", bed.in_reach(env.obs))            # (and the game lays it upstairs, not refused)
    for _ in range(10):
        if mine.result is not None or sim.lying.get(a.id):
            break
        sim.step()
    assert sim.lying.get(a.id) == (x, y, z0 + 5), (state, mine.result, sim.lying)


def test_waking_at_the_land_bed_by_day_the_one_upstairs_on_its_tile_still_does_something():
    """#676 (agent#285's review): slept() read the spawn's x and y, so waking at the land bed read as waking at the
    one upstairs on its tile, and by day its sleep (which sets where it wakes) was not offered there. The view's beds
    say which one it wakes at, by the spawn the game's sleep sets there."""
    from nexel_worlds.sim.constants import DAY_TICKS
    env, sim, a, x, y, z0 = _beds_stacked()
    sim.tick = sim.world.tick = sim.tick - sim.tick % DAY_TICKS + int(.3 * DAY_TICKS)      # (day)
    for spawn, offered in (([x, y], True), ([x, y, z0 + 5], False)):
        a.spawn = spawn
        env.obs = look(sim, a)
        state = f"spawn {spawn}, beds {env.obs.get('beds')}"
        assert env.obs.get("beds") == [[1, 0, 0, int(not offered)]], state
        assert bool(env.encoded()["mask"][idx("sleep")]) == offered, state


def test_mid_leap_the_beds_are_the_ones_the_game_reaches_from_the_height_it_leapt_from():
    """#676 (agent#285's review): in the air the game counts you at the height you leapt from (bodies.py height:
    flying), the height the tick says; the land's copy put the body down on the ground under it, so it asked the
    beds from there. Leapt off the floor beside a bed upstairs, over the land 5 layers down: the game's sleep lies
    upstairs; the view says so too."""
    from nexel_worlds.sim.entities import ActionError
    env, sim, a, x, y, z0 = _beds_stacked()
    a.y += 1                                                        # (off the floor's edge, south: in the air over the land,
    a.flying = z0 + 5                                               #  the bed upstairs a corner off, the land 5 layers down)
    try:
        game = list(sim.bed_at(a, {"x": x, "y": y}))
    except ActionError as e:
        game = e.code
    env.obs = look(sim, a)
    assert sim.height(a) == z0 + 5 and game == [x, y, z0 + 5], (sim.height(a), game)
    assert [b[:3] for b in env.obs.get("beds", ())] == [[1, -1, 0]], (env.obs.get("beds"), game)


def test_waking_at_a_land_bed_is_not_waking_at_the_bed_upstairs_out_of_sight():
    """#676 (review): a bed out of the view's beds is read by the spawn; [x, y] is a land bed's, so the bed of a plan
    upstairs on that tile (above the land: on a built floor, [x, y, z]) is not where it wakes."""
    from nexel_agent.rl.bed import slept
    obs = {"self": {"x": 0, "y": 0, "z": 0, "spawn": [9, 9]}}
    assert slept(obs, 9, 9, 3, 3) and not slept(obs, 9, 9, 8, 3) and slept(obs, 9, 9), obs


def test_night_is_what_the_game_says_when_it_says_it():
    """#260's review: the game's tick says "night" (sim.is_night); the agent reads that, not a sum from its own
    DAY_TICKS (an installed game older or newer than the server's would drift). The obs carries the game's word."""
    from nexel_agent.rl import bed
    from nexel_worlds.sim.constants import DAY_TICKS
    assert bed.night({"tick": int(.3 * DAY_TICKS), "night": True})
    assert not bed.night({"tick": int(.8 * DAY_TICKS), "night": False})
    env, sim, a = _beds_on_heights([(1, 0, 0)])
    assert env.obs.get("night") == sim.is_night(), {k: env.obs.get(k) for k in ("tick", "night")}


@pytest.mark.parametrize("at,asleep,offered,up", [((5, 0), False, False, 0), ((5, 0), True, True, 0), ((9, 0), False, True, 0),
                                                  (None, False, True, 0), ((8, 8), False, False, 0),     # (Chebyshev 8)
                                                  ((5, 0), False, False, 4), ((5, 0), False, True, 5)])  # (SEES_HIGH, +1)
def test_sleep_is_not_offered_at_night_with_a_biter_prowling_in_the_bed_it_wakes_at(at, asleep, offered, up):
    """#264: at night with a creature that bites awake within PROWL_R, the game's sleep only sets where you wake
    ("why": "prowl"), as by day: in the bed it wakes at already, nothing. Asleep, or further off, it lies down."""
    from nexel_worlds.sim.constants import DAY_TICKS
    from nexel_worlds.sim.entities import CREATURES, Creature
    env, sim, a = _beds_on_heights([(1, 0, 0)])
    sim.creatures.clear()
    if at is not None:
        c = Creature(10 ** 6, "tusker", a.x + at[0], a.y + at[1], CREATURES["tusker"]["hp"])
        if asleep:
            c.mode = "sleep"
        if up:
            c.flying = sim.height(a) + up                                         # (layers over it: wild.py level)
        sim.creatures[c.id] = c
    sim.tick = sim.tick - sim.tick % DAY_TICKS + int(.8 * DAY_TICKS)                 # (night, the same day)
    a.spawn = [a.x + 1, a.y]                                                          # (it wakes at that bed already)
    env.obs = look(sim, a)
    beasts = [(e["kind"], e["dx"], e["dy"], e.get("act")) for e in env.obs.get("entities", []) if e.get("kind") != "agent"]
    state = f"night {env.obs.get('night')}, prowls (game) {sim.prowls(a)}, beasts {beasts}"
    assert sim.prowls(a) == (not offered), state                                    # (the game's own verdict)
    assert bool(env.encoded()["mask"][idx("sleep")]) == offered, state
