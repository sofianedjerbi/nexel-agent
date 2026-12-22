"""The agent's view of the game, from a stream or from the sim (#211, #236; nexel-worlds #624, #643). The view itself
(the rules, the land of a region, the ticks of a watch, observe()'s dict) is rl/view.py; here is what feeds it: the
live body's client over the socket (StreamGame) and the training env's in-process page (SimSight, look). Split from
one file in #290."""

import asyncio
import json
import time

from .view import ROUND, RegionRefused, StreamLand, View  # noqa: F401   (still read from here: rl/view.py holds them)


class StreamGame:
    """The game's client (nexel_worlds.client.Client) whose observe() is the agent's own view (View), made from what a
    page is told: the hello's rules, a region round it and the newest tick of a watch on it, its own body from the
    game's `me` (observe()'s `self` on a game that has no `me` yet, nexel-worlds #643: its grid is never read).
    Everything else is the client's."""

    TICK_S = 2.0                                    # (the longest it waits for a tick after a watch: ticks come at 5 Hz or more)
    STALL_S = 60.0                                  # (the longest it waits for one at all, the watch asked again each TICK_S:
    #                                                  a save, a flood the socket's queue dropped ticks of, then the game is gone)

    def __init__(self, url: str):
        from nexel_worlds.client import Client
        self.client, self.view, self.tick, self.watching = Client(url), None, None, None
        self.late = 0                                    # (views that waited past TICK_S for a tick: the watch asked again)
        self.regions, self.observes, self.has_me = 0, 0, True
        self.fresh = asyncio.Event()
        self.talking = asyncio.Lock()                    # (a line of its own on its way: act)
        self.client._read = self._read                   # (ticks have no id: the client's reader dropped them)

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def act(self, tool: str, **args) -> dict:
        """The client's act; but none goes out while a line it says is on its way. The game takes a moment to say it
        (0.1 s), and an act of the same body sent meanwhile replaces it: the line is never said (#352, the live session
        of 12-18: the body's next act cut its answer to Mira)."""
        if tool in ("say", "shout"):
            async with self.talking:
                return await self.client.act(tool, **args)
        async with self.talking:
            pass
        return await self.client.act(tool, **args)

    async def __aenter__(self):
        await self.client.connect()
        return self

    async def __aexit__(self, *exc):
        await self.client.close()

    async def _read(self):
        c = self.client
        try:
            async for raw in c.ws:
                msg = json.loads(raw)
                if msg.get("type") == "tick":
                    self.tick = msg
                    self.fresh.set()
                    continue
                if msg.get("type") == "resync":           # (the game says its picture may be behind: the next view
                    self.view.stale = True                #  asks its region again, whole)
                    continue
                if msg.get("type") == "event":
                    self.view.told(msg.get("ev") or {})   # (the land changed round it)
                    continue
                fut = c.pending.pop(msg.get("id"), None)
                if fut and not fut.done():
                    fut.set_result(msg)
        finally:
            for fut in c.pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("connection closed"))
            c.pending.clear()

    async def hello(self, name: str, token: str, persona: str = "") -> dict:
        r = await self.client.hello(name, token, persona)
        self.view = View(r["rules"])
        return r

    async def me(self) -> tuple[dict, int, list]:
        """Its own body as the game tells its player (`me`): (self, the tick it is of, the events it heard since)."""
        if self.has_me:
            r = await self.client.request("me")
            if r.get("ok"):
                me = r["me"]
                return me["self"], me["tick"], me.get("events") or []
            if r.get("error") != "unknown_op":
                raise ConnectionError(f"me: {r.get('error')} {r.get('detail') or ''}")
            self.has_me = False                          # (a game before nexel-worlds #643: observe's self)
        obs = await self.client.observe()
        return obs["self"], obs["tick"], obs["events"]

    async def observe(self) -> dict:
        self.observes += 1
        me, tick, events = await self.me()
        t0, at, again = time.monotonic(), None, False
        while at is None:
            rect = self.view.watch(me["x"], me["y"])
            if self.watching != rect or again:            # (a new square, or no tick came: the watch asked again)
                await self.client.request("watch", **rect)
                self.watching, self.tick = rect, None     # (a tick before the watch's answer is of the old rectangle)

            async def newer(tick=tick):                  # (a tick as new as its body's, of this rectangle)
                while self.tick is None or self.tick["tick"] < tick:
                    self.fresh.clear()
                    await self.fresh.wait()
            try:
                await asyncio.wait_for(newer(), self.TICK_S)
            except TimeoutError:
                self.late += 1
                again = True
            else:
                t, again = self.tick, False
                at = next((e for e in t["entities"] if e.get("kind") == "agent" and e["id"] == me["id"]), None)
                if at is None:                            # (it moved out of the square since: where it is now)
                    me, tick, more = await self.me()
                    events += more
            if at is None and time.monotonic() - t0 > self.STALL_S:
                raise ConnectionError(f"no tick of its own watch for {self.STALL_S:g} s: the game's stream stopped")
        if (ask := self.view.ask(at["x"], at["y"])) is not None:
            got = await self.client.request("region", **ask[0])    # (a change told while it comes: asked again)
            if not got.get("ok", True):                   # (the game refused: the next view asks its region again, whole)
                self.view.stale = True
                raise RegionRefused(f"region: {got.get('error')} {got.get('detail') or ''}")
            self.view.set_region(got) if ask[1] else self.view.patch(got)
            self.regions += 1
        self.view.tick = t                               # (the tick it was found in: a newer one may not have it in view)
        own = {k: v for k, v in me.items() if k not in ("step_up", "jump_up", "sheltered")}
        return self.view.view(me["id"], own, events)


class SimSight:
    """The same view in-process, for the training env: the facts a page of the agent's would be told, made by the
    game's own code for a page (views.py) over the sim, the region kept as StreamGame keeps it. Its body: observe()'s
    `self` until the game has `me` in-process (nexel-worlds #643)."""

    def __init__(self, sim, a, listen=True):
        from nexel_worlds.server import RULES_TABLE
        from nexel_worlds.views import Views
        self.sim, self.a, self.view = sim, a, View(RULES_TABLE)
        self.page = Views()
        self.page.sim, self.page.players = sim, {self: a.id}
        self.regions = 0
        if listen:                                      # (a single look need not hear the land change)
            sim.listeners.append(self.view.told)
        else:
            self.view.SLACK = 0

    def observe(self) -> dict:
        sim, a, page = self.sim, self.a, self.page
        obs = sim.me(a) if hasattr(sim, "me") else sim.observe(a)    # (its body: the game's `me`, nexel-worlds #643)
        me = obs["self"]
        if (ask := self.view.ask(a.x, a.y)) is not None:
            got = page.region(**ask[0])
            self.view.set_region(got) if ask[1] else self.view.patch(got)
            self.regions += 1
        w = self.view.watch(a.x, a.y)
        rect = (w["x"], w["y"], w["w"], w["h"])
        self.view.tick = {"tick": sim.tick, "time": sim.clock(), "night": sim.is_night(), "entities": page.entities_in(*rect),
                          "items": page.items_in(*rect), "signs": page.signs_near(self)}
        own = {k: v for k, v in me.items() if k not in ("step_up", "jump_up", "sheltered")}
        return self.view.view(a.id, own, obs["events"])


def look(sim, a) -> dict:
    """One look of `a` at the sim, as SimSight makes it (a test, a scene: no region kept)."""
    return SimSight(sim, a, listen=False).observe()
