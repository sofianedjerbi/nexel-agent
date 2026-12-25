"""The RL env's legal mask, live-seed starts, social achievements and goals."""


import numpy as np

from nexel_agent.rl.achieve import Ledger
from nexel_agent.rl.core import SimEnv
from rl_kit import finish, idx, neighbour_beside
from nexel_agent.rl.encode import ACTIONS, N_ACTIONS, N_CHARS, SIDE, VEC, legal
from nexel_agent.rl import folk
from nexel_agent.rl.stream import look


def test_legal_mask_follows_the_rules():
    from nexel_agent.rl.encode import legal
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    o = env.reset(5)
    assert o["mask"].shape == (N_ACTIONS,) and o["mask"][0]           # noop is always there
    env.a.inventory.update({"wood": 4, "stone": 3, "fiber": 1, "berries": 1})
    env.a.hunger = 10                                                 # (hungry: food can be eaten)
    m = legal(env.look())
    assert m[idx("craft_workbench")] and m[idx("eat_berries")] and not m[idx("eat_meat")]
    assert not m[idx("craft_axe")]                                    # (no workbench within reach)
    assert not m[idx("dig_N_axe")] and m[idx("dig_N")]
    if not env.look().get("heights"):                     # (flat all round: nothing in front that high)
        assert not m[idx("dig_at_N_1")] and not m[idx("dig_at_N_2")]


def test_live_seed_share_and_roaming_start():
    env = SimEnv(ep_ticks=100, live_seed=12, live_pct=100)
    env.reset(3)
    assert env.sim.seed == 12 and env.a.online
    spawn = SimEnv(ep_ticks=100, roam=0, rivals=0)
    spawn.reset(3)
    roam = SimEnv(ep_ticks=100, rivals=0)
    roam.reset(3)
    assert (spawn.a.x, spawn.a.y) != (roam.a.x, roam.a.y) and roam.rival is None


def test_social_once_each_and_helping():
    from nexel_agent.rl.social import SOCIAL
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a, f = env.sim, env.a, env.folk[0]
    f.next = sim.tick + 1
    env.step(0)
    assert f.on
    f.act = 10 ** 9                                   # (it stands still and does nothing more by itself)
    f.a.x, f.a.y, f.a.z = a.x + 1, a.y, 99
    a.inventory["wood"] = 3
    sim.submit(f.a, "say", {"text": "got any wood to spare?"})
    o, *_ = env.step(0)
    from nexel_agent.rl.encode import ACTIONS_V1, BODY, ITEMS, KINDS, N_NEAR
    s = BODY + len(ITEMS) + N_NEAR * (3 + len(KINDS)) + ACTIONS_V1
    assert o["vec"][s] == 1 and o["vec"][s + 1] == 1    # (spoken to; asked for something it carries)
    env.step(idx("give"))
    env.step(0)
    assert {"gave_item", "helped"} <= env.ledger.done and f.a.count("wood") >= 1
    env.step(idx("say"))
    env.step(0)
    assert "answered_someone" in env.ledger.done
    before = set(env.ledger.done) & set(SOCIAL)
    for _ in range(4):                                # (talking more earns nothing more)
        env.step(idx("say"))
    assert set(env.ledger.done) & set(SOCIAL) <= before | {"greeted_someone"} and len(SOCIAL) == 6


def test_live_body_imports():
    import nexel_agent.rl.live as live
    assert live.LiveBody and live.split


def test_refusals_the_obs_shows_are_masked():
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    a = env.a
    env.sim.set_tile(a.x + 1, a.y, block="none")
    a.inventory.update({"hoe": 1, "berries": 1})
    a.hunger = 20
    m = legal(look(env.sim, a), "E")
    assert not m[idx("dig_E")] and not m[idx("dig_E_axe")] and m[idx("dig_E_hoe")]    # (bare level ground: tilling)
    assert not m[idx("eat_berries")]                                                   # (full)
    env.sim.set_tile(a.x + 1, a.y, block="tree")
    m = legal(look(env.sim, a), "E")
    assert m[idx("dig_E")] and not m[idx("dig_E_hoe")] and not m[idx("step_E")]


def test_it_sees_what_it_has_already_done():
    from nexel_agent.rl.vocab import KNOWN          # (the encoder's own, frozen numbering)
    from nexel_agent.rl.encode import DONE_ID, V3
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    o = env.reset(5)
    bits = lambda o: {KNOWN[i] for i in np.flatnonzero(o["vec"][V3:V3 + len(KNOWN)])}   # noqa: E731
    assert bits(o) == set()
    env.a.inventory["wood"] = 6
    o, r, *_ = env.step(idx("craft_plank"))
    assert r >= 1.0 and "craft_plank" in bits(o)                 # (the first: paid, and now seen as done)
    o, r, *_ = env.step(idx("craft_plank"))
    assert r < 1.0 and bits(o) == env.ledger.done & set(DONE_ID)  # (the repeat pays nothing: the same record says so)
    assert "shelter" not in DONE_ID and "greeted_someone" not in DONE_ID    # (what takes a look at the world or at others)


def test_the_live_body_keeps_the_same_record():
    from nexel_agent.rl.achieve import from_wire
    sim, live = Ledger(), Ledger()
    script = [("craft", {"recipe": "plank"}, {"ok": True, "made": {"plank": 2}}),
              ("craft", {"recipe": "plank"}, {"ok": True, "made": {"plank": 2}}),
              ("place", {"item": "plank"}, {"ok": True}),
              ("eat", {"item": "berries"}, {"ok": True}),
              ("dig", {"dir": "E", "with": "hoe"}, {"ok": True}),
              ("attack", {"target": 7, "with": "spear"}, {"ok": True, "killed": True}),
              ("craft", {"recipe": "axe"}, {"ok": False, "status": "interrupted"}),
              ("wear", {"item": "bandana"}, {"ok": False})]
    for tool, args, res in script:
        wire = ({"ok": True, "result": {k: v for k, v in res.items() if k != "ok"}} if res["ok"]
                else {"ok": False, "error": "interrupted" if res.get("status") else "bad_target"})
        a = sim.result(tool, args, res, "tusker", 8)
        b = live.result(tool, args, from_wire(wire), "tusker", 8)
        assert a == b
    sim.gained({}, {"wood": 2, "plank": 4}, {"plank": 4})
    live.gained({}, {"wood": 2, "plank": 4}, {"plank": 4})
    assert sim.done == live.done == {"craft_plank", "place_plank", "eat_berries", "till", "fought_armed", "defeat_tusker",
                                     "win_hurt", "collect_wood"}
    assert sim.counts == live.counts


def test_goals_pay_once_when_done():
    from nexel_agent.rl.goals import Goal
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    env.goals.goal = Goal("craft", "plank", None, env.sim.tick, until=10 ** 9)
    env.a.inventory["wood"] = 3
    _, r, *_ = env.step(idx("craft_plank"))
    assert r >= 2.0 and env.goals.counts["craft"][0] == 1 and env.goals.goal.kind == "free"   # (achievement + goal)
    _, r, *_ = env.step(idx("craft_plank"))
    assert r < 1.0                                                                   # (nothing more for the same)


def test_a_goal_about_a_person_it_struck_is_not_paid():
    from nexel_agent.rl.goals import Goal
    for strike, paid in ((False, 1), (True, 0)):
        env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, shadow_pct=0)
        env.reset(5)
        f = neighbour_beside(env)
        env.goals.goal = Goal("avoid", None, f.a.name, env.sim.tick, until=10 ** 9)
        if strike:
            env.step(idx("attack"))
            env.step(0)
        f.a.x, f.a.y = env.a.x + 40, env.a.y + 40             # (far off for a minute: the goal's own measure of done)
        f.act = 10 ** 9
        for _ in range(140):
            env.step(0)
            f.a.x, f.a.y = env.a.x + 40, env.a.y + 40
        assert env.goals.counts["avoid"][0] == paid


def test_ask_goal_and_a_neighbour_who_says_yes(monkeypatch):
    monkeypatch.setattr(folk, "QUIET", 0)                       # (a neighbour who answers asks: a social one, #12)
    monkeypatch.setattr(folk, "ROUGH", 0)
    from nexel_agent.rl.goals import Goal
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    sim, a, f = env.sim, env.a, env.folk[0]
    f.next = sim.tick + 1
    env.step(0)
    f.a.x, f.a.y, f.a.z = a.x + 1, a.y, 99
    sim.height(f.a)                                   # (on the ground now: the game's hearing counts height)
    f.rng.random = lambda: 0.0                        # (it says yes)
    f.a.inventory["wood"] = 2
    env.goals.goal = Goal("ask", "wood", f.a.name, sim.tick, until=10 ** 9)
    env.obs = look(sim, a)
    assert env.encoded()["mask"][idx("ask")]
    env.step(idx("ask"))
    for _ in range(30):
        env.step(0)
        if env.goals.counts["ask"][0]:
            break
    assert env.goals.counts["ask"][0] == 1 and a.count("wood") >= 1



def test_the_goals_person_out_of_view_is_where_they_were_last_seen():
    """rl/actions.py person: in view as the game shows them ("seen" 1), kept on the goal; gone from view, where the
    player last saw them, from where it is now ("seen" 0), for the encoder, the mask and approach alike."""
    from nexel_agent.rl.actions import person
    from nexel_agent.rl.goals import Goal
    g = Goal("ask", "wood", "Mira")
    me = {"x": 10, "y": 10}
    assert person({"self": me, "entities": [{"kind": "agent", "name": "Mira", "dx": 3, "dy": -2, "hp": 20}]}, g)["seen"] == 1
    p = person({"self": {"x": 12, "y": 10}, "entities": []}, g)
    assert (p["dx"], p["dy"], p["seen"]) == (1, -2, 0) and g.seen == (13, 8, 20)
    assert person({"self": me, "entities": []}, Goal("ask", "wood", "Bo")) is None


def test_every_dig_swings_the_right_tool_from_the_pack_and_it_is_faster():
    """rl/actions.py tool_for: a dig takes the pack's tool the dug thing wants (the game's block table), dug down too;
    with no such tool, bare hands. In the sim a pickaxe takes the ground down sooner."""
    from nexel_agent.rl.actions import to_command
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    times = {}
    for tool in (None, "pickaxe"):
        env.reset(3)
        if tool:
            env.a.inventory[tool] = 1
        obs = env.look()
        cmd = to_command(idx("dig_down"), obs, "S")
        assert cmd == ("dig_down", {"with": "pickaxe"} if tool else {})
        act, t0 = env.sim.submit(env.a, *cmd), env.sim.tick
        finish(env.sim, act)
        assert act.result["ok"]
        times[tool] = env.sim.tick - t0
    assert times["pickaxe"] < times[None]


def test_the_body_reads_the_game_with_the_vocabulary_it_learned():
    """A creature, an item or a recipe new in the game shifts no id the body learned (rl/vocab.py): the learned
    actions keep their rows, what is new comes after them, a char the body never learned reads as unknown."""
    from nexel_agent.rl import vocab
    from nexel_agent.rl.encode import CHAR_ID, ITEMS, KINDS
    assert ACTIONS[:len(vocab.ACTIONS)] == vocab.ACTIONS
    assert ITEMS == vocab.ITEMS and KINDS == vocab.KINDS and len(vocab.CHARS) + 1 == N_CHARS
    assert CHAR_ID["@"] == vocab.CHARS.index("@") + 1


def test_the_ores_and_tool_tiers_have_their_own_block_at_the_end():
    """(#24) What r57 learned keeps its place: its 200 actions (the game at 31963d92) and its 669 inputs. The pack's
    items that came after ITEMS (ores, ingots, tool tiers, the hob, the Eclipse Core) are a block after them; an action
    the game adds later goes after that, so a checkpoint only ever grows at the end (rl/train.py init_from)."""
    from nexel_agent.rl import vocab
    from nexel_agent.rl.encode import ACTIONS_V4, ITEMS_V2, V4, encode
    from nexel_agent.rl.encode import ACTIONS_V5, ACTIONS_V6, BEGAN, SHUT, V5, V6
    assert len(vocab.ACTIONS) == ACTIONS_V4 == 200 and V4 == 669 and V4 + len(ITEMS_V2) + ACTIONS_V5 - ACTIONS_V4 == V5
    assert V5 + BEGAN + ACTIONS_V6 - ACTIONS_V5 == V6 == 735 and V6 + SHUT + N_ACTIONS - ACTIONS_V6 == VEC   # (r78's 735, then #399 C)
    assert vocab.ACTIONS[-1] == ("build", None, None) and not set(ITEMS_V2) & set(vocab.ITEMS)
    o = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0).reset(5)
    obs = {"tick": 0, "grid": ["." * SIDE] * SIDE, "self": {"hp": 20, "hunger": 20, "inventory": {"iron_ore": 3, "wood": 1}}}
    v = encode(obs, last_action=ACTIONS_V4 - 1)["vec"]
    assert v[V4 + ITEMS_V2.index("iron_ore")] > 0 and np.count_nonzero(v[V4:V4 + len(ITEMS_V2)]) == 1
    assert v[V4 - 1] == 1 and o["vec"].shape == (VEC,)                       # (build, the last action r57 knew: the last slot before the block)


def test_who_began_a_fight_is_a_block_after_every_input_r73_read_and_the_shipped_body_reads_it():
    """#298: the body's input says, per nearest being, that they struck the incident's first blow (a blow back at them
    is defence, not a feud it began). A block after the 728 inputs r73 read, its last actions where they were; the
    shipped body (r77, trained from r73 with it) reads all 731 and has learned weights on the block."""
    from nexel_agent.rl.encode import ACTIONS_V4, ACTIONS_V5, BEGAN, V5, encode
    from nexel_agent.rl.npolicy import NumpyPolicy
    from pathlib import Path
    pol = NumpyPolicy(str(Path(__file__).resolve().parents[1] / "models" / "rook.npz"))
    W = pol.p["features_extractor.vec.0.weight"]
    assert W.shape[1] == V5 + BEGAN and V5 == 728 and BEGAN == 3
    assert (np.abs(W[:, V5:V5 + BEGAN]).sum(axis=0) > 0).all()            # (r77 learned them: r73 had none)
    o = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0).reset(5)
    obs = {"tick": 0, "grid": ["." * SIDE] * SIDE, "self": {"hp": 20, "hunger": 20, "inventory": {"wood": 1}}}
    for last in (ACTIONS_V4, ACTIONS_V5 - 1):
        a, b = encode(obs, last_action=last)["vec"], encode(obs, last_action=last, began=[1.0, 0.0, 1.0])["vec"]
        assert np.array_equal(a[:V5], b[:V5]) and a[{200: 688, 239: 727}[last]] == 1   # (r73's slots, pinned)
        assert list(b[V5:V5 + BEGAN]) == [1.0, 0.0, 1.0] and not a[V5:].any()
    assert np.isfinite(pol.logits({**o, "vec": encode(obs, began=[1.0, 1.0, 1.0])["vec"]})).all()
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)   # (the sim's encoding carries the body's flags)
    env.reset(5)
    env.social.began_flags = lambda obs, n: [0.0, 1.0, 0.0]
    assert list(env.encoded()["vec"][V5:V5 + BEGAN]) == [0.0, 1.0, 0.0]


def test_the_home_is_dug_by_the_builder_only():
    """Live trial 5: between build goals the policy and its gathering dug 463 times on the home's site, its walls taken
    back up and a shaft 9 deep under it. On the home's tiles no dig is legal and no gathering digs; off them, as ever."""
    from nexel_agent.rl.actions import pursued
    from nexel_agent.rl.goals import Goal
    from nexel_agent.rl.social import SocialMemory
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, folk=0)
    env.reset(5)
    a = env.a
    env.sim.set_tile(a.x + 1, a.y, block="tree")
    social, wood = SocialMemory("Rook", ("wood",)), Goal("gather", "wood")
    obs = look(env.sim, a)
    m = legal(obs, "E", social)
    assert m[idx("dig_E")] and m[idx("dig_down")] and pursued(obs, wood, social) == ("dig", {"dir": "E"})
    social.home = (a.x, a.y)                                       # (the hut's tiles, from here)
    m = legal(obs, "E", social)
    assert not m[idx("dig_E")] and not m[idx("dig_down")] and not m[idx("dig_E_axe")]
    assert pursued(obs, wood, social) != ("dig", {"dir": "E"})
    social.home = (a.x - 20, a.y)                                  # (a home elsewhere: here, as ever)
    assert legal(obs, "E", social)[idx("dig_E")]


def test_what_the_aims_are_made_of_is_kept_from_the_bodys_own_crafts():
    """Live trial 6: a bed aimed at for the hour, 13 fiber gathers done of 13, and the pack at 0 fiber and 0 wood
    beside 16 spears, 17 campfires and 7 bandanas the body made of them. Live, the body crafts nothing of its own
    unless a being struck it (project.body_mask: hunger, fire or a fall lift nothing): crafts are the planner's goals,
    its skill spending only what the goal takes. The aims' own mask (held) is gone with #150 item 10."""
    from nexel_agent.rl.project import body_mask
    env = SimEnv(ep_ticks=10 ** 6, roam=0)
    env.reset(5)
    env.a.inventory.update({"wood": 9, "stone": 3, "fiber": 4})
    obs = env.look()
    free = legal(obs)
    crafts = [i for i in range(len(free)) if ACTIONS[i][0] == "craft"]
    assert free[idx("craft_campfire")]                                # (the game allows it: wood a bed takes)
    assert not any(body_mask(free, struck=False)[i] for i in crafts)  # (unhit, starving, burnt or fallen: none)
    assert body_mask(free, struck=True)[idx("craft_campfire")]        # (struck by a being: the body's own, as learned)
    assert body_mask(None, struck=False) is None


def test_a_help_is_done_when_they_come_through_it_alive_and_it_stood_by_them():
    """Help was done only by a blow on the foe: a body paid for that blow learned to strike, one that learned not to
    failed every help (r70: 18 of 63). Now it is done when the person set upon comes through it alive (the visit's
    outcome is not "killed") and the player was with them meanwhile or struck their foe; not if they were killed or
    it stayed away."""
    from types import SimpleNamespace
    from nexel_agent.rl.goals import Goal, judge
    def run(outcome, d, hit=False, target="Neighbour0"):
        g = Goal("help", None, "Neighbour0", 0, 0)
        rival = SimpleNamespace(a=SimpleNamespace(id=77), p=SimpleNamespace(name=target), on=True, outcome=None)
        res = [("attack", {"target": 77}, {"ok": True})] if hit else []
        judge(g, 10, lambda k: 0, res, {}, d, 5, rival)                # (the fight: it is d tiles from them)
        rival.on, rival.outcome = False, outcome
        return judge(g, 20, lambda k: 0, [], {}, d, 5, rival)
    assert run("fled", 2) and run("endured", 3)                        # (by them; they came through)
    assert not run("killed", 2)                                        # (they were killed)
    assert not run("fled", 12)                                         # (it stayed away)
    assert run("won", 12, hit=True)                                    # (it struck their foe from further)
    assert not run("fled", 2, target="Learner") and not run("won", 2, hit=True, target="Neighbour1")   # (not theirs)


def test_a_help_ends_when_their_foe_is_gone_unhelped():
    """A help stayed on for 180 s after a 12 s visit; r70 built in that dead time (59% of its building in person
    goals). When their foe's visit ends and the help is not done, another goal is drawn."""
    from types import SimpleNamespace
    from nexel_agent.rl.core import SimEnv
    from nexel_agent.rl.goals import Goal
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, played=1)
    env.reset(3)
    g = env.goals
    g.goal = Goal("help", None, "Neighbour0", env.sim.tick, 0)
    g.goal.until = env.sim.tick + 10 ** 6
    rival = SimpleNamespace(a=SimpleNamespace(id=77), p=SimpleNamespace(name="Neighbour0"), on=False, outcome="fled")
    help_ = g.goal
    assert g.paid_now([], {}, rival) == 0.0 and g.goal is not help_       # (unpaid; another goal drawn)
    g.goal = help_
    rival.p.name = "Neighbour1"                                         # (another's foe: it stays on)
    assert g.paid_now([], {}, rival) == 0.0 and g.goal is help_


def test_with_played_help_is_set_only_when_a_foe_goes_for_someone():
    """A help drawn at random, nobody set upon, had nothing to help with for its 180 s; with played it is set only
    when the rival goes for a neighbour (core.py, forced_person)."""
    from nexel_agent.rl.core import SimEnv
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0, played=1)
    env.reset(3)
    kinds = set()
    for _ in range(80):
        env.goals.draw()
        kinds.add(env.goals.goal.kind)
    assert "help" not in kinds, kinds
    env.goals.draw(forced_person="Neighbour0")
    assert env.goals.goal.kind == "help"
