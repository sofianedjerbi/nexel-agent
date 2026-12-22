"""The watch of a streamed view (rl/stream.py) moves once a new region: the square of the region asked (#238)."""

import asyncio

from nexel_worlds.server import RULES_TABLE


def test_each_new_region_puts_the_watch_on_its_square_once():
    """The watch is the region's square less ROUND: the region asked is the one the watch was set on while it covers the
    view, though the agent took a step between its `me` and the tick (#238: each new region changed the watch twice,
    one more wait for a fresh tick). A region asked again whole (the game's resync) is the one held: the watch stays."""
    from nexel_agent.rl.stream import View

    v = View(RULES_TABLE)
    seen = []
    for (mx, my), (tx, ty) in (((0, 0), (1, 0)), ((40, 0), (41, 1)), ((41, 1), (41, 1))):
        before = v.watch(mx, my)
        v.ask(tx, ty)
        after = v.watch(tx, ty)
        seen.append(f"me {(mx, my)} tick {(tx, ty)}: watch {before} then {after}, held {v.held}")
        assert before == after, "\n".join(seen)
    v.stale = True                                       # (the game's resync: the region asked whole again)
    before = v.watch(41, 1)
    assert v.ask(41, 1) == (v.held, True) and v.watch(41, 1) == before, "\n".join(seen + [f"resync: {before} {v.held}"])


def test_a_walk_asks_one_watch_a_region():
    """observe() over a game that ticks as soon as a watch is answered, the agent a step on by its tick: a walk over two
    regions asks two watches, not one more each time the agent first stands in a new region (#238)."""
    from nexel_agent.rl.stream import StreamGame, View

    walk = [(0, 0), (1, 0), (40, 0), (41, 0)]           # (two regions, a step inside each)
    g = StreamGame.__new__(StreamGame)

    class Fake:
        def __init__(self):
            self.asked = []

        async def request(self, op, **kw):
            self.asked.append((op, kw))
            if op == "watch":                            # (its ticks come after its answer)
                asyncio.get_running_loop().call_soon(tell)
            return {"ok": True}

    def tell():
        x, y = walk[g.observes - 1]
        g.tick = {"tick": 1, "entities": [{"kind": "agent", "id": 3, "x": x + 1, "y": y}]}
        g.fresh.set()

    async def me_():
        if g.tick is not None:                           # (the square it watches ticks on: it is there, a step on)
            tell()
        x, y = walk[g.observes - 1]
        return {"id": 3, "x": x, "y": y}, 1, []

    async def run():
        g.client, g.tick, g.watching, g.late, g.regions, g.observes, g.has_me = Fake(), None, None, 0, 0, 0, True
        g.fresh, g.view, g.TICK_S, g.STALL_S, g.me = asyncio.Event(), View(RULES_TABLE), 0.01, 0.05, me_
        g.view.set_region = g.view.patch = lambda got: None
        g.view.view = lambda *a: {}
        for _ in walk:
            await g.observe()
    asyncio.run(run())
    assert [op for op, _ in g.client.asked].count("watch") == 2, f"two regions, two watches: {g.client.asked}"
