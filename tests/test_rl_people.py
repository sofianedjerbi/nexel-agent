"""The RL env's neighbours and rivals: blows, grudges, packs, attack slots; live-like land and rooms."""



from nexel_agent.rl.core import SimEnv
from rl_kit import idx, neighbour_beside, to_command_for


def test_a_neighbour_hit_hits_back_and_goes():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    f = neighbour_beside(env)
    hp = env.a.hp
    o, *_ = env.step(idx("attack"))
    from nexel_agent.rl.encode import ACTIONS_V3, PEOPLE, V3
    late = ACTIONS_V3 - 181
    assert o["vec"][V3 - late - PEOPLE + 1] == 1               # (the nearest: "I hit it lately")
    f.act = 0
    for _ in range(40):
        env.step(0)
    assert env.a.hp < hp and not f.on                          # (it hit back, then went)


def test_the_chat_cooldown():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    neighbour_beside(env)
    assert env.encoded()["mask"][idx("say")]
    env.step(idx("say"))
    env.step(0)
    assert not env.encoded()["mask"][idx("say")]                # (just spoke, nobody answered: not for 30 s)
    env.sim.submit(env.folk[0].a, "say", {"text": "hey"})
    env.step(0)
    assert env.encoded()["mask"][idx("say")]                    # (spoken to: a line back is fine)


def test_a_kill_costs_the_pack_and_the_game_goes_on():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, folk=0, death_ends=0)
    env.reset(5)
    sim, a, rv = env.sim, env.a, env.rival
    a.inventory.update({"wood": 5})
    rv.next = sim.tick + 1
    env.step(0)
    rv.a.x, rv.a.y, rv.a.z = a.x + 1, a.y, 99
    a.hp = 1
    for _ in range(20):
        _, _, end, _, _ = env.step(0)
        assert not end
        if a.deaths:
            break
    env.step(0)
    assert a.deaths == 1 and not a.count("wood") and rv.a.count("wood") == 5 and env.ledger.counts["deaths"] == 1


def test_neighbours_remember_a_blow():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    f = neighbour_beside(env)
    env.step(idx("attack"))
    env.step(0)
    assert f.grudge
    f.angry = 0
    f.a.events = [{"type": "say", "from": env.a.name, "text": "could you spare some wood?"}]
    f.a.inventory["wood"] = 2
    f.tick()
    assert f.asked is None                                      # (it says no)


def test_a_fallen_neighbours_pack_is_not_collected():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    f = neighbour_beside(env)
    f.a.inventory.clear()
    f.a.inventory["fiber"] = 2
    f.a.hp = 1
    env.step(idx("attack"))
    for _ in range(20):
        env.step(idx("pick_up") if env.encoded()["mask"][idx("pick_up")] else 0)
        if env.a.count("fiber"):
            break
    env.step(0)
    assert env.a.count("fiber") == 2 and "collect_fiber" not in env.ledger.done
    assert env.ledger.counts["hit_neighbour_unprovoked"] == 1


def test_a_grudge_fades():
    from nexel_agent.rl.folk import GRUDGE, GIFT_EASES
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    f = env.folk[0]
    f.grudge = True
    assert f.grudge
    env.sim.tick += GRUDGE - GIFT_EASES + 1
    assert f.grudge
    f.grudge_until -= GIFT_EASES                                # (as a gift does)
    assert not f.grudge


def test_attack_back_goes_for_the_hitter():
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    sim, a, rv = env.sim, env.a, env.rival
    f = neighbour_beside(env)                                   # (the nearest: the neighbour)
    rv.next = sim.tick + 1
    env.step(0)
    rv.a.x, rv.a.y, rv.a.z = a.x - 2, a.y, 99
    sim.submit(rv.a, "attack", {"target": a.id})
    env.step(0)
    env.step(0)
    o = env.obs
    assert env.encoded()["mask"][idx("attack_back")]
    cmd = to_command_for(env, "attack_back")
    assert cmd[1]["target"] == rv.a.id and o["entities"][0]["id"] == f.a.id


def test_a_first_blow_and_a_blow_back_are_each_one_swing():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, shadow_pct=0)
    env.reset(5)
    f = neighbour_beside(env)
    cmd = to_command_for(env, "attack")
    assert cmd[1]["target"] == f.a.id and not cmd[1].get("fight")
    from nexel_agent.rl.core import split
    assert len(split(cmd)) == 1
    env.social.hit_me[f.a.name] = env.sim.tick                 # (it hit me just now)
    env.social.began[f.a.name] = f.a.name                      # (and began it)
    cmd = to_command_for(env, "attack")                         # (a blow back: one swing too; swinging on is the
    assert not cmd[1].get("fight") and len(split(cmd)) == 1     # body's choice each decision - #150 item 9)


def test_a_shadowing_neighbour_comes_at_once():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, shadow_pct=100)
    env.reset(5)
    for _ in range(40):
        env.step(0)
    f = env.folk[0]
    assert f.shadowing and f.on and f.dist() <= 3


def test_live_like_land_and_fighting_armed():
    from collections import Counter
    lush, thin = SimEnv(ep_ticks=100, rivals=0, folk=0), SimEnv(ep_ticks=100, rivals=0, folk=0, thin_pct=100)
    counts = []
    for env in (lush, thin):
        env.reset(1000001)
        a = env.a
        counts.append(Counter(env.sim.world.block(a.x + dx, a.y + dy) for dx in range(-40, 41) for dy in range(-40, 41)))
    assert counts[1]["tree"] < counts[0]["tree"] / 2 and counts[1]["thicket"] >= 3
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, shadow_pct=0)
    env.reset(5)
    neighbour_beside(env)
    env.a.inventory["spear"] = 1
    env.obs = env.look()
    env.step(idx("attack"))
    env.step(0)
    assert "fought_armed" in env.ledger.done


def test_a_room_it_built():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    sim, a = env.sim, env.a
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if max(abs(dx), abs(dy)) == 2:
                if (dx, dy) == (0, 2):
                    sim.set_tile(a.x + dx, a.y + dy, block="door")
                else:                                        # (a wall: two planks, nexel-worlds#463)
                    sim.set_tile(a.x + dx, a.y + dy, block="none")
                    sim.wall_of_blocks(a.x + dx, a.y + dy, sim.world.level(a.x + dx, a.y + dy), "plank")
            elif (dx, dy) != (0, 0):
                sim.set_tile(a.x + dx, a.y + dy, block="none")
    sim.set_tile(a.x + 1, a.y + 1, block="bed")
    env.ledger.placed.add("plank")                           # (as if it had placed them)
    env.step(0)
    assert {"room_built", "room_with_door", "bed_in_room"} <= env.ledger.done
    assert "roofed_room" not in env.ledger.done


def test_the_attack_mask_is_the_servers_reach():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, shadow_pct=0)
    env.reset(5)
    f = neighbour_beside(env)
    for (dx, dy), can in (((1, 3), True), ((2, 3), False)):      # (3 tiles and the half tile to the far tile's edge)
        f.a.x, f.a.y, f.a.z = env.a.x + dx, env.a.y + dy, env.sim.height(env.a)
        env.obs = env.look()
        assert bool(env.encoded()["mask"][idx("attack")]) is can
        assert env.sim.near(env.a, f.a.x, f.a.y, 3, env.sim.height(f.a)) is can


def test_attack_picks_a_slot():
    from nexel_agent.rl.actions import to_command
    obs = {"tick": 0, "self": {"inventory": {}, "z": 0},
           "entities": [{"id": 7, "kind": "agent", "dx": 1, "dy": 0}, {"id": 9, "kind": "agent", "dx": 2, "dy": 0}]}
    assert to_command(idx("attack"), obs, "S")[1]["target"] == 7
    assert to_command(idx("attack_1"), obs, "S")[1]["target"] == 9


def test_no_fight_to_the_end_with_someone_it_struck_first():
    """Live trial 8: it struck the visitor first, she hit back, and a fight to the end killed her, again and again.
    Every blow is one choice now (#150 item 9), whoever began it."""
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, shadow_pct=0)
    env.reset(5)
    f = neighbour_beside(env)
    t = env.sim.tick
    env.social.i_hit[f.a.name], env.social.began[f.a.name] = t - 5, env.a.name     # (it struck first)
    env.social.hit_me[f.a.name] = t                                                # (she hit back)
    from nexel_agent.rl.core import split
    assert len(split(to_command_for(env, "attack"))) == 1
    env.social.began[f.a.name] = f.a.name                                          # (had she begun it: one swing too)
    assert len(split(to_command_for(env, "attack"))) == 1


def test_reach_to_a_person_counts_the_height_the_game_says():
    """#205: live, a give to Mira two tiles off on the map, a level apart, was refused 552 times in place. Reach is the
    game's in_reach with dz: what the game says (nexel-worlds#619), else the heights read off the grid."""
    from nexel_agent.rl.actions import within
    beside = {"dx": 1, "dy": 0}
    assert within({}, {**beside, "dz": 0}, "give") and not within({}, {**beside, "dz": 8}, "give")
    assert within({}, beside, "give")                                   # (nothing said, no heights: the same level)
    obs = {"self": {"x": 0, "y": 0, "z": 4}}
    from nexel_agent.rl.actions import to_person
    assert to_person(obs, {**beside, "dz": 8}) == {"x": 1, "y": 0, "z": 12}   # (a level apart: to their height)
    assert to_person(obs, {**beside, "dz": 0}) == {"x": 1, "y": 0}


def test_give_and_attack_are_masked_off_a_neighbour_on_a_ledge_above():
    from types import SimpleNamespace
    from nexel_agent.rl.goals import Goal
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, shadow_pct=0)
    env.reset(5)
    f = neighbour_beside(env)
    env.a.inventory["wood"] = 3
    g = Goal("give", "wood", f.a.name, env.sim.tick, 0)
    env.goals = SimpleNamespace(goal=g, step=lambda *x: 0, draw=lambda *x, **k: None, counts={})
    x, y = env.a.x + 1, env.a.y
    f.a.x, f.a.y = x, y
    for up, can in ((0, True), (8, False)):
        env.sim.world.set(x, y, level=env.sim.world.level(env.a.x, env.a.y) + up)
        f.a.z = -99                                                     # (stands on whatever ground is there)
        env.obs = env.look()
        mask = env.encoded()["mask"]
        assert bool(mask[idx("give")]) is can and bool(mask[idx("attack")]) is can, (up, env.sim.height(f.a))
        assert env.sim.near(env.a, x, y, 2, env.sim.height(f.a)) is can           # (the game's own answer)


def test_beside_a_person_a_level_apart_the_give_goal_walks_to_their_height():
    """#205 review: beside on the map, out of reach by height, the skill gave no step and approach walked to the tile
    at any height (a 0-step loop). With the game's dz (nexel-worlds#619) it goes to where they stand."""
    from types import SimpleNamespace
    from nexel_agent.rl.encode import to_command
    from nexel_agent.rl.goals import Goal
    from nexel_agent.rl.project import PURSUE
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, shadow_pct=0)
    env.reset(5)
    f = neighbour_beside(env)
    env.a.inventory["wood"] = 3
    g = Goal("give", "wood", f.a.name, env.sim.tick, 0)
    env.goals = SimpleNamespace(goal=g, step=lambda *x: 0, draw=lambda *x, **k: None, counts={})
    x, y = env.a.x + 1, env.a.y
    f.a.x, f.a.y, f.a.z = x, y, -99
    env.sim.world.set(x, y, level=env.sim.world.level(env.a.x, env.a.y) + 8)
    env.obs = env.look()
    seen = next(e for e in env.obs["entities"] if e.get("name") == f.a.name)
    assert seen["dz"] == env.sim.height(f.a) - env.sim.height(env.a), seen     # (the game says it: nexel-worlds#620)
    cmd = to_command(PURSUE, env.obs, env.facing, env.social, g)
    assert cmd == ("move_to", {"x": x, "y": y, "z": env.sim.height(f.a)}), cmd


def test_who_struck_the_first_blow_is_told_to_the_body_and_kept_by_the_mind():
    """#298, live: Rook struck Mira (a peaceful visitor) first, she hit back, and its 23 blows back killed her - the
    body's flags (hit me lately, I hit them lately) are both on in any fight, whoever began it. The body is told, per
    nearest being, that they struck the incident's first blow; the mind keeps who began each incident."""
    from nexel_agent.rl.facts import Attack
    from nexel_agent.rl.now import Now
    from nexel_agent.rl.social import HIT_S, SocialMemory
    from nexel_worlds.sim.constants import sec
    mira = {"kind": "agent", "name": "Mira", "id": 27, "dx": 2, "dy": 0, "hp": 20}
    me = {"x": 0, "y": 0, "hp": 20, "hunger": 20, "inventory": {}}

    def blow(by, target, tick):
        return {"type": "attack", "attacker": by, "target": target, "damage": 1, "tick": tick}

    def seen(s, tick, *evs):
        obs = {"tick": tick, "self": me, "entities": [mira], "events": list(evs)}
        s.see(obs)
        return obs

    mine = SocialMemory("Rook", ())                            # it struck first; she hit back
    seen(mine, 100, blow("Rook", "Mira", 100))
    o = seen(mine, 110, blow("Mira", "Rook", 110))
    assert mine.people_flags(o, 3)[:2] == [1.0, 1.0] and mine.began_flags(o, 3) == [0.0, 0.0, 0.0]
    theirs = SocialMemory("Rook", ())                          # she struck first; it hit back
    seen(theirs, 100, blow("Mira", "Rook", 100))
    o = seen(theirs, 110, blow("Rook", "Mira", 110))
    assert theirs.people_flags(o, 3)[:2] == [1.0, 1.0] and theirs.began_flags(o, 3) == [1.0, 0.0, 0.0]
    o = seen(theirs, 110 + HIT_S + 1)                        # (the incident over: no one began one on now)
    assert theirs.began_flags(o, 3) == [0.0, 0.0, 0.0]
    killed = SocialMemory("Rook", ())                        # she began it, it killed her; back, struck by it at once
    seen(killed, 100, blow("Mira", "Rook", 100))
    seen(killed, 106, blow("Rook", "Mira", 106), {"type": "death", "name": "Mira", "tick": 106})
    assert killed.began_flags(seen(killed, 108), 3) == [0.0, 0.0, 0.0]
    o = seen(killed, 110, blow("Rook", "Mira", 110))         # (a new incident: it began this one - live trial 8)
    assert killed.began_flags(o, 3) == [0.0, 0.0, 0.0] and killed.began["Mira"] == "Rook"
    o = seen(killed, 112, blow("Mira", "Rook", 112))
    assert killed.began_flags(o, 3) == [0.0, 0.0, 0.0]
    fell = SocialMemory("Rook", ())                          # it began it and she killed it; back, she strikes at once
    seen(fell, 100, blow("Rook", "Mira", 100))
    seen(fell, 104, blow("Mira", "Rook", 104), {"type": "death", "name": "Rook", "tick": 104})
    o = seen(fell, 108, blow("Mira", "Rook", 108))           # (a new incident: she began this one)
    assert fell.began_flags(o, 3) == [1.0, 0.0, 0.0], fell.began

    now = Now("Rook")                                        # (its clock: the game's ticks, the seen frame's when an
    now.obs = {"tick": 0}                                    #   event says none - never the wall's)
    hit = lambda by, to, t: now.outcome(Attack(by, to, 1, tick=int(t * sec(1)), by_kind="agent",   # noqa: E731
                                               target_kind="agent"), 0.0)
    hit("Rook", "Mira", 0.0)
    for t in (1.0, 2.0, 3.0):                                # (her blows back, its own: the same incident)
        hit("Mira", "Rook", t)
        hit("Rook", "Mira", t + 0.5)
    rec = now.relations["Mira"]["record"]
    assert rec.get("you struck first") == 1 and "they struck first" not in rec, rec
    hit("Mira", "Rook", 60.0)                                # (a new incident, later: she began this one)
    assert rec.get("they struck first") == 1 and rec.get("you struck first") == 1, rec
    assert "you struck first" in now.person("Mira") and "they struck first" in now.person("Mira")
    from nexel_agent.rl.facts import Death
    hit("Rook", "Mira", 61.0)
    now.outcome(Death("Mira"), 62.0)                         # (killed, back: its blow at once begins a new incident)
    hit("Rook", "Mira", 63.0)
    assert rec.get("you struck first") == 2, rec
    now.outcome(Death("Rook"), 0.0)                          # (it fell: back, her blow at once begins a new incident)
    hit("Mira", "Rook", 64.0)
    assert rec.get("they struck first") == 2, rec
    now.obs = {"tick": int(200 * sec(1))}                    # (an event without its tick: the frame's tick, not the wall's)
    now.outcome(Attack("Rook", "Mira", 1, by_kind="agent", target_kind="agent"), 1e9)
    assert rec.get("you struck first") == 3, rec
    now.obs = {"tick": int(201 * sec(1))}
    now.outcome(Attack("Mira", "Rook", 1, by_kind="agent", target_kind="agent"), 2e9)
    assert rec.get("they struck first") == 2, rec


def test_a_blow_back_in_a_fight_it_began_costs_no_trust():
    """#307, live291: Rook struck Mira (a peaceful visitor) first, she hit back 3 times and ended at trust -1.0 - the
    mind priced her defence as a betrayal. A blow back in an incident it began is kept ('hit you') but costs no trust;
    a blow that begins an incident still does."""
    from nexel_agent.rl.facts import Attack
    from nexel_agent.rl.now import Now
    from nexel_worlds.sim.constants import sec
    now = Now("Rook")
    now.obs = {"tick": 0}
    hit = lambda by, to, t: now.outcome(Attack(by, to, 1, tick=int(t * sec(1)), by_kind="agent",   # noqa: E731
                                               target_kind="agent"), 0.0)
    hit("Rook", "Mira", 0.0)
    for t in (1.0, 2.0, 3.0):
        hit("Mira", "Rook", t)
    rec = now.relations["Mira"]["record"]
    assert rec.get("hit you") == 3 and now.trust("Mira") == 0.0, (rec, now.relations["Mira"])
    hit("Mira", "Rook", 60.0)                                # (a new incident, later: she began this one)
    assert now.trust("Mira") < 0.0, now.relations["Mira"]
