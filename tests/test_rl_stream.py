"""The agent's view made from the world's stream is observe()'s (#211, nexel-worlds #624): the same world and tick, the
view built from the hello's rules, a region and a watch's tick (rl/stream.py) against observe(), field by field, then
what the body is given: encode() and legal() equal, cell for cell. Needs a game whose agent socket streams
(nexel-worlds #624) and ships the server's land code for it (stream_land, #635); skipped on one that does not (#372: the
gate was "view" in the rules, which nexel-worlds #651 took out of the hello, and every test here skipped)."""

import asyncio
import json

import numpy as np
import pytest

from nexel_worlds.server import RULES_TABLE

pytest.importorskip("nexel_worlds.stream_land", reason="the game's agent socket does not stream its land (#624, #635)")


AGENT_ONLY = ("view", "lead", "legend", "chars", "height_chars", "ores_seen", "stairs")   # (rules.py FOR_AGENTS)


def drawn(grid):
    """The game's grid as the agent draws the same things (rl/chars.py): each tile by the game's name for it; the rest
    (itself, a person, a body, items lying there, running water) as the game drew them. (No bed in these scenes: the
    game's bed_w was '$', the items' char.)"""
    from nexel_agent.rl import chars
    name = {c: t["name"] for c, t in RULES_TABLE["tiles"].items()}
    keep = {chars.YOU, chars.AGENT, chars.ITEMS, chars.WATER, *chars.BODIES.values()}
    return ["".join(c if c in keep or c not in name else chars.ch(name[c]) for c in row) for row in grid]


def tiles_told(obs):
    """The legend's tiles, by the agent's char: what each char in view shows, as the game names it. ("$": the items lying
    there; the game's legend called it bed_w, its other use. No bed in these scenes.)"""
    from nexel_agent.rl import chars
    return {chars.ch(n): n for c, n in obs["legend"].items() if n in chars.TILES and c != chars.ITEMS}


def test_its_body_is_read_from_the_game_s_me():
    """`me` (nexel-worlds #646): {"me": {"tick", "time", "self", "events"}}; a game without it says unknown_op, and its
    observe's self is read instead (its grid never)."""
    from nexel_agent.rl.stream import StreamGame

    class Fake:
        def __init__(self, me):
            self.me, self.asked = me, []

        async def request(self, op, **kw):
            self.asked.append(op)
            return {"ok": True, "me": {"tick": 7, "time": "day 1", "self": {"id": 3}, "events": [{"type": "say"}]}} if self.me \
                else {"ok": False, "error": "unknown_op"}

        async def observe(self):
            return {"tick": 8, "self": {"id": 3}, "events": [], "grid": ["never read"]}
    g = StreamGame.__new__(StreamGame)
    g.client, g.has_me = Fake(True), True
    assert asyncio.run(g.me()) == ({"id": 3}, 7, [{"type": "say"}])
    g.client, g.has_me = Fake(False), True
    assert asyncio.run(g.me()) == ({"id": 3}, 8, []) and not g.has_me
    assert asyncio.run(g.me()) == ({"id": 3}, 8, []) and g.client.asked == ["me"]     # (not asked again)


def seen(sim, a):
    """What the game shows `a` (observe), and where a step of it lands at or under its height (step_in, #334: the
    agent's view tells it from the land sent, observe does not), by the game's own landing (Bodies.lands) on its world."""
    from nexel_worlds.tiles import DIRS
    obs = sim.observe(a, consume_events=False)
    h = sim.height(a)
    step_in = [d for d, (dx, dy) in DIRS.items()
               if (land := sim.lands(h, a.x, a.y, a.x + dx, a.y + dy, climbs=True, jump=False)) is not None and land <= h]
    return {**obs, "self": {**obs["self"], "step_in": step_in}}


def stream(gs, a, ops):
    """`ops` on an agent socket of `a` (after its hello), a tick sent after them -> every message it got."""
    got = []

    class Ws:
        request = type("R", (), {"path": "/agent", "headers": {}})()
        remote_address = ("127.0.0.1", 0)

        async def send(self, m):
            got.append(json.loads(m))

        async def close(self, *x):
            pass

        def __aiter__(self):
            async def it():
                for i, m in enumerate([{"op": "hello", "name": a.name, "token": "tok"}, *ops]):
                    yield json.dumps({"id": i, **m})
                    await asyncio.sleep(0)
                gs.push_ticks()
                await asyncio.sleep(0.01)
            return it()
    asyncio.run(gs.agent_session(Ws()))
    return got


def world(tmp_path):
    """A world with what the view must tell: a hill, a cave, a plank wall two high, a person on the hill, a
    creature, a pile, a sign."""
    from nexel_worlds.devtools import dev_op
    from nexel_worlds.server import GameServer
    from nexel_worlds.sim.entities import Creature
    gs = GameServer(tmp_path / "w", seed=3, dev=True)
    sim = gs.sim
    a = sim.login("Ash", "tok")
    dev_op(sim, a, "dev_stamp", {"x": a.x + 2, "y": a.y - 4, "rows": ["...."] * 3, "levels": ["3333", "3443", "3333"]})
    dev_op(sim, a, "dev_col", {"tiles": [[a.x - 3, a.y + 2]], "col": [1, 3, 6]})
    lv = sim.height(a)
    for dx in range(-2, 3):
        for h in (1, 2):
            sim.set_block(a.x + dx, a.y - 2, lv + h, "plank")
    sim.set_block(a.x + 1, a.y, lv + 1, "plank")             # (a step up east of it: step_up and jump_up told)
    sim.world.set_meta(a.x - 2, a.y, {"text": "keep out", "by": "Ash"})
    sim.world.set_meta(a.x + 1, a.y - 1, {"text": "well east", "by": "Ash"})     # (a second, nearer: their order told)
    sim.add_items(a.x + 1, a.y + 1, {"wood": 2})
    b = sim.login("Mira", "tok2")
    b.x, b.y = a.x + 3, a.y - 3
    sim.height(b)
    sim.creatures[999] = Creature(999, "chicken", a.x - 4, a.y + 3, 4)
    from nexel_worlds.sim.constants import VIEW_R
    ax, ay = a.x - VIEW_R - 1, a.y                          # (a well whose anchor lies just west of the view: its
    for i in range(2):                                      #  part in view is told as the well, read off the anchor)
        for j in range(2):
            sim.world.set(ax + i, ay - j, block="well" if (i, j) == (0, 0) else "part")
    return gs, sim, a


def test_the_view_from_the_stream_is_observe_s_and_the_body_reads_the_same(tmp_path):
    from nexel_worlds.sim.constants import VIEW_R

    from nexel_agent.rl.actions import legal
    from nexel_agent.rl.encode import encode
    from nexel_agent.rl.stream import View
    gs, sim, a = world(tmp_path)
    R, w = VIEW_R, 2 * VIEW_R + 1
    x0, y0 = a.x - R, a.y - R
    v = View(RULES_TABLE)                                   # (the rules the hello sends: asserted equal below)
    got = stream(gs, a, [{"op": "watch", "x": x0, "y": y0, "w": w, "h": w}, {"op": "region", **v.need(a.x, a.y)}])
    hello = got[0]
    assert json.loads(json.dumps(RULES_TABLE)) == hello["rules"]
    v = View(hello["rules"])
    v.set_region(next(m for m in got if m.get("rows")))
    v.tick = next(m for m in got if m.get("type") == "tick")
    obs = seen(sim, a)
    mine = v.view(a.id, {k: x for k, x in obs["self"].items() if k not in ("step_up", "jump_up", "sheltered")}, obs["events"])
    assert all(obs.get(k) for k in ("heights", "roofs", "built", "items", "signs")) and {e["kind"] for e in obs["entities"]} == {"agent", "chicken"}
    assert any(e["dz"] for e in obs["entities"]), obs["entities"]          # (Mira on the hill: a height apart)
    assert "E" in obs["self"]["jump_up"], obs["self"]       # (the step east: a way up the game tells)
    assert mine["grid"] == drawn(obs["grid"]), (mine["grid"], obs["grid"])
    assert tiles_told(mine) == tiles_told(obs), (mine["legend"], obs["legend"])
    for k in ("heights", "roofs", "built", "items", "ores"):
        assert mine.get(k) == obs.get(k), (k, mine.get(k), obs.get(k))
    assert mine["signs"] == obs["signs"], (mine["signs"], obs["signs"])
    assert [s["text"] for s in obs["signs"]] == ["well east", "keep out"], obs["signs"]
    assert mine["entities"] == obs["entities"], (mine["entities"], obs["entities"])
    assert obs["grid"][R][0] == "Y", obs["grid"][R]           # (the well's part at the view's edge, told as the well)
    from nexel_agent.rl.stream import StreamLand
    for k in ("x", "y", "z", "in_cave", "over_head", *(("step_up", "jump_up", "step_in", "sheltered") if StreamLand else ())):
        assert mine["self"][k] == obs["self"][k], (k, mine["self"][k], obs["self"][k])
    e1, e2 = encode(mine), encode(obs)
    assert e1.keys() == e2.keys() and all(np.array_equal(e1[k], e2[k]) for k in e1), [k for k in e1 if not np.array_equal(e1[k], e2[k])]
    assert np.array_equal(legal(mine), legal(obs))
    bare = View({k: x for k, x in hello["rules"].items() if k not in AGENT_ONLY})     # (the game's agent-only rules gone,
    bare.set_region(v.region)                                                    #  nexel-worlds #643: the same view)
    bare.tick = v.tick
    assert bare.view(a.id, {k: x for k, x in obs["self"].items() if k not in ("step_up", "jump_up", "sheltered")}, obs["events"]) == mine
    gs.sim.close()


def test_the_live_player_s_stream_view_over_a_real_socket(tmp_path):
    """The live body's view (rl/live.py): StreamGame over a real server's socket, its observe() the stream's view, equal to
    the game's own observe of the same body, the encode and the mask with it."""
    import socket

    from nexel_worlds.server import GameServer

    from nexel_agent.rl.stream import StreamGame
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    gs = GameServer(tmp_path / "w", seed=3, dev=True)

    async def go():
        server = asyncio.create_task(gs.run("127.0.0.1", port))
        try:
            return await play()
        finally:
            gs.stopping.set()
            await server

    async def play():
        while True:                                      # (till the server listens: its state, not a time)
            try:
                game = await StreamGame(f"ws://127.0.0.1:{port}/agent").__aenter__()
                break
            except OSError:
                await asyncio.sleep(0)
        try:
            await game.hello("Ash", "tok")
            a = next(x for x in gs.sim.agents.values() if x.name == "Ash")
            first = await game.observe(), seen(gs.sim, a)
            await game.observe()
            assert game.regions == 1                     # (nothing changed, it has not moved: the region kept)
            lv = gs.sim.height(a)
            for h in (1, 2):
                gs.sim.set_block(a.x + 1, a.y, lv + h, "plank")   # (the land changes beside it: told as events)
            tick = gs.sim.tick
            while gs.sim.tick <= tick + 1:               # (the change's events sent: a tick after it, by the world's ticks)
                await asyncio.sleep(0)
            built = await game.observe(), seen(gs.sim, a)
            assert game.regions == 2 and built[0]["built"] == built[1]["built"], (game.regions, built[0].get("built"))
            await game.request("dev_teleport", x=a.x + 200, y=a.y + 200, z=0)   # (a respawn far off: the watch moves)
            moved = await game.observe(), seen(gs.sim, a)
            assert game.late == 0
            return first, built, moved
        finally:
            await game.__aexit__(None, None, None)
    for mine, obs in asyncio.run(go()):
        same(mine, obs)


def same(mine, obs):
    from nexel_agent.rl.actions import legal
    from nexel_agent.rl.encode import encode
    assert mine["grid"] == drawn(obs["grid"]), (mine["grid"], obs["grid"])
    assert tiles_told(mine) == tiles_told(obs), (mine["legend"], obs["legend"])
    for k in ("heights", "roofs", "built", "entities", "items", "signs", "ores"):
        assert mine.get(k) == obs.get(k), (k, mine.get(k), obs.get(k))
    for k in ("x", "y", "z", "in_cave", "over_head", "step_up", "jump_up", "step_in", "sheltered", "hp", "inventory"):
        assert mine["self"][k] == obs["self"][k], (k, mine["self"][k], obs["self"][k])
    assert obs["tick"] >= mine["tick"], (mine["tick"], obs["tick"])     # (a tick as new as its own fields; the reference
    #     is read after, however many ticks a slow machine runs between: nothing in this world moves but the clock)
    obs = {**obs, "tick": mine["tick"], "time": mine["time"]}
    e1, e2 = encode(mine), encode(obs)
    bad = {k: np.flatnonzero(np.asarray(e1[k] != e2[k]).ravel()).tolist()[:10] for k in e1 if not np.array_equal(e1[k], e2[k])}
    assert not bad and np.array_equal(legal(mine), legal(obs)), (bad, mine["tick"], obs["tick"], mine["time"], obs["time"])


def test_the_training_env_sees_what_the_game_would_show_it(tmp_path):
    """SimEnv's view (rl/stream.py SimSight: a page's region and tick made in-process) is the game's own, field for field,
    through random play: digging, placing, walking off its region. (A built cell dug away that the game's floors keep,
    nexel-worlds #647, is told by the region and not by observe: such steps are left out.)"""
    from nexel_worlds.gen import LOW

    from nexel_agent.rl.core import SimEnv
    from nexel_agent.rl.encode import encode, legal
    same_steps = 0
    for seed in (1, 2):
        env = SimEnv()
        env.reset(seed)
        rng = np.random.default_rng(seed)
        for step in range(80):
            env.step(int(rng.choice(np.flatnonzero(env.encoded()["mask"]))))
            s, a = env.sim, env.a
            if any(not (s.world.col(x, y) >> (z - LOW) & 1) for x, y, z, *_ in s.floors.within(a.x - 26, a.y - 26, 53, 53)):
                continue
            mine, obs = env.look(), seen(s, a)
            assert mine["grid"] == drawn(obs["grid"]), (seed, step, mine["grid"], obs["grid"])
            for k in ("heights", "roofs", "built", "entities", "items", "signs", "ores"):
                assert mine.get(k) == obs.get(k), (seed, step, k, mine.get(k), obs.get(k))
            e1, e2 = encode(mine), encode(obs)
            assert all(np.array_equal(e1[k], e2[k]) for k in e1), (seed, step, [k for k in e1 if not np.array_equal(e1[k], e2[k])])
            assert mine["self"]["step_in"] == obs["self"]["step_in"], (seed, step, mine["self"], obs["self"])
            assert np.array_equal(legal(mine), legal(obs)), (seed, step)
            same_steps += 1
    assert same_steps >= 120, same_steps


def test_a_refused_region_is_asked_again_whole_and_a_silent_watch_is_asked_again_then_given_up(monkeypatch):
    """The game's `region` may answer ok:false: the view says so (ConnectionError) and the next view asks its region whole,
    it never crashes in set_region. A watch with no tick is asked again each TICK_S, and the game is given up on after
    STALL_S (#238)."""
    from nexel_agent.rl.stream import RegionRefused, StreamGame, View

    class Fake:
        def __init__(self, region):
            self.asked, self.region = [], region

        async def request(self, op, **kw):
            self.asked.append(op)
            return self.region if op == "region" else {"ok": True}

    me = {"id": 3, "x": 5, "y": 5}
    g = StreamGame.__new__(StreamGame)
    rect = {"x": 0, "y": 0, "w": 9, "h": 9}
    g.client, g.view, g.tick, g.watching, g.late, g.regions, g.observes, g.has_me = Fake({"ok": False, "error": "busy"}), None, None, rect, 0, 0, 0, True
    g.fresh = asyncio.Event()
    g.view = View(RULES_TABLE)                          # (the real view: a refused answer must not reach set_region)
    g.view.stale = False
    g.watching = g.view.watch(me["x"], me["y"])           # (the rect it already watches: its tick is kept)

    async def me_():
        return me, 1, []
    g.me = me_
    g.tick = {"tick": 1, "entities": [{"kind": "agent", **me}]}
    g.TICK_S = 0.01
    with pytest.raises(RegionRefused, match="busy"):
        asyncio.run(g.observe())
    assert g.view.stale is True and "region" in g.client.asked and g.view.region is None

    g2 = StreamGame.__new__(StreamGame)
    g2.client, g2.tick, g2.watching, g2.late, g2.observes, g2.has_me = Fake({}), None, None, 0, 0, True
    g2.fresh = asyncio.Event()
    g2.view = type("V", (), {"watch": lambda s, x, y: {"x": 0, "y": 0, "w": 9, "h": 9}})()
    g2.me = me_
    g2.TICK_S, g2.STALL_S = 0.01, 0.1
    with pytest.raises(ConnectionError, match="stream stopped"):
        asyncio.run(g2.observe())
    assert g2.late >= 2 and g2.client.asked.count("watch") == g2.late     # (asked again each time none came)


def test_a_run_asks_again_after_a_refused_region_and_ends_when_the_game_keeps_refusing(monkeypatch):
    """live.observed: one refused region read is asked again (the view asks it whole); three in a row end the run."""
    from nexel_agent.rl import live
    from nexel_agent.rl.stream import RegionRefused

    class Game:
        def __init__(self, refuse):
            self.refuse, self.calls = refuse, 0

        async def observe(self):
            self.calls += 1
            if self.calls <= self.refuse:
                raise RegionRefused("region: busy")
            return {"ok": True}

    monkeypatch.setattr(live, "POLL_S", 0.001)
    run = live.LiveBody.__new__(live.LiveBody)
    g = Game(1)
    assert asyncio.run(run.observed(g)) == {"ok": True} and g.calls == 2
    g = Game(5)
    with pytest.raises(RegionRefused):
        asyncio.run(run.observed(g))
    assert g.calls == 3


def test_the_chars_the_policy_reads_are_pinned():
    """rl/chars.py is frozen (the policy learned it): a change to its tiles, bodies or specials is deliberate, so it
    changes this hash with it, and the reason goes in the commit (#238)."""
    import hashlib

    from nexel_agent.rl import chars
    snap = json.dumps([sorted(chars.TILES.items()), sorted(chars.BODIES.items()), chars.YOU, chars.ITEMS, chars.WATER, chars.AGENT])
    assert hashlib.sha256(snap.encode()).hexdigest()[:16] == "6c16f11489807826"
    assert len(chars.NAME) == len(chars.TILES)          # (a char is one tile's)
