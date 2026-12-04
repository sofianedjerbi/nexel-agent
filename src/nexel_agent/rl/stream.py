"""The agent's view made from the world's stream (#211, nexel-worlds #624), as a screen's player makes theirs: the rules
in the hello, the land in a `region`, the bodies and the items in the ticks of a `watch`. What it builds is observe()'s
dict, field for field, so encode() and legal() read it unchanged; observe() is the reference it is tested against
(tests/test_rl_stream.py). What only the game knows of the body itself (its health, its pack, what it can do now) stays
observe()'s `self`. step_up, jump_up and sheltered are the server's own code over the regions sent (stream_land.py,
nexel-worlds #635), where the game has it; observe()'s on an older one.

The game's own values (the view's reach, the chars, the heights' chars, the lowest height, the stairs' kind, each
structure's footprint) are read from the hello's rules, not the game's code; a column is decoded as the region sends it
(cells.col_runs). The view is a snapshot of the last region and tick: whoever drives it asks a region again (need())
when the agent moves or the land changes (a dig, a placing, water running), and watches the same rectangle."""

import asyncio
import json

from nexel_worlds.sim.hearing import LAND

from nexel_worlds.cells import col_floor, col_solid, col_top, runs_col

try:                                            # (nexel-worlds #635: the server's own step, jump and shelter over a copy)
    from nexel_worlds.stream_land import ROUND, StreamLand
except ImportError:                             # (an older game: observe's own, below)
    ROUND, StreamLand = 0, None

AGENT = "P"                                     # (another player's char, until the rules name it: the legend's)


class View:
    """What the stream has told: the rules (hello), the land (the last region over the view), the bodies and items (the
    last tick). view(self_obs) -> observe()'s dict."""

    def __init__(self, rules: dict):
        self.rules, self.r = rules, rules["view"]
        ch = rules["chars"]
        self.you, self.items_ch, self.water_ch, self.bodies = ch["you"], ch["items"], ch["water"], ch["bodies"]
        self.names = {c: t.get("name") for c, t in rules["tiles"].items()}
        self.ground = {c for c, t in rules["tiles"].items() if t.get("ground")}
        self.region, self.tick = None, None
        self.land = StreamLand() if StreamLand else None
        self.low, self.stairs = rules["low"], rules["stairs"]
        self.hlow, self.hhigh = rules["height_chars"]["low"], rules["height_chars"]["high"]
        self.agent = ch.get("agent", AGENT)
        self.foot = {t["name"]: tuple(t["foot"]) for t in rules["tiles"].values() if t.get("foot")}

    def need(self, x, y) -> dict:
        """The region to ask for, the agent at (x, y): its view, and west and south of it as far as a structure reaches
        (a part in view is told as its structure, whose anchor may lie outside the view)."""
        pw, ph = (max((f[k] for f in self.foot.values()), default=1) - 1 for k in (0, 1))
        pad = ROUND                                      # (a shelter is searched this far round: stream_land.py)
        r, west, south = self.r, max(pw, pad), max(ph, pad)
        return {"x": x - r - west, "y": y - r - pad, "w": 2 * r + 1 + west + pad, "h": 2 * r + 1 + pad + south}

    def height_char(self, lv: int) -> str:
        """The heights' char (observe.py height_char, with the rules' ends)."""
        return str(lv) if 0 <= lv <= 9 else chr(55 + min(lv, self.hhigh)) if lv > 9 else chr(96 - max(lv, self.hlow))

    def structure_at(self, x, y):
        """The anchor of the structure a part tile belongs to (tiles.structure_at, with the rules' footprints)."""
        for name, (w, h) in self.foot.items():
            for i in range(w):
                for j in range(h):
                    if self.block(x - i, y + j) == name:
                        return x - i, y + j, name
        return None

    # ------------------------------------------------------------ the land, by tile
    def _i(self, x, y):
        g = self.region
        i, j = x - g["x"], y - g["y"]
        if not (0 <= i < g["w"] and 0 <= j < g["h"]):
            raise KeyError(f"({x}, {y}) is outside the region")
        return j * g["w"] + i, i, j

    def char(self, x, y) -> str:
        k, i, j = self._i(x, y)
        return self.region["rows"][j][i]

    def block(self, x, y) -> str:
        c = self.char(x, y)
        return "none" if c in self.ground else self.names.get(c, c)

    def land_col(self, x, y) -> int:
        k, i, j = self._i(x, y)
        runs = self.cols.get(k)
        return runs_col(runs) if runs is not None else col_solid(ord(self.region["levels"][j][i]) - self.region["sea"])

    def col(self, x, y) -> int:
        """The land and what is built in it (the world's column: storeys.py land_col is it less the floors)."""
        c = self.land_col(x, y)
        for z in self.floors.get(self._i(x, y)[0], {}):
            c |= 1 << (z - self.low)
        return c

    def built_low(self, x, y, inside):
        """observe's built_low: how far down from the column's top its built cells go (not stairs), or None."""
        col = self.floors.get(self._i(x, y)[0])
        if not col:
            return None
        lv = col_floor(self.col(x, y))
        if not inside and max(lv, col_top(self.land_col(x, y))) != lv:
            return None
        z = lv
        while (cell := col.get(z)) is not None and cell[0] != self.stairs:
            z -= 1
        return z + 1 if z < lv else None

    def set_region(self, g: dict):
        self.region = g
        self.cols = {int(k): v for k, v in (g.get("cols") or {}).items()}
        self.floors = {}
        for k, z, kind, thing in g.get("floors") or []:
            self.floors.setdefault(k, {})[z] = (kind, thing)
        self.water = {k for k, *_ in g.get("water") or []}
        if self.land is not None:
            self.land.add(g)

    def climbs(self, x, y, z) -> dict:
        """step_up, jump_up and sheltered from the land sent (the server's code: stream_land.py), or none (observe's stand)."""
        if self.land is None:
            return {}
        me = StreamLand.body(x, y, z)
        return {"step_up": self.land.ways_up(me, False), "jump_up": self.land.ways_up(me, True), "sheltered": self.land.sheltered(x, y)}

    # ------------------------------------------------------------ the view
    def view(self, me_id, self_obs: dict, events=()) -> dict:
        t, R = self.tick, self.r
        me = next((e for e in t["entities"] if e.get("kind") == "agent" and e["id"] == me_id), None)
        if me is None:
            raise ValueError(f"agent {me_id} is not in the tick: out of the watched rectangle, or offline")
        mx, my, mz = me["x"], me["y"], me["z"]
        near = lambda e: abs(e["x"] - mx) <= R and abs(e["y"] - my) <= R and e is not me   # noqa: E731
        people = [e for e in t["entities"] if e.get("kind") == "agent" and near(e)]
        beasts = [e for e in t["entities"] if e.get("kind") != "agent" and near(e)]
        at = {}
        for e in people:
            at[(e["x"], e["y"])] = self.agent
        for e in beasts:
            at.setdefault((e["x"], e["y"]), self.bodies.get(e["kind"], "?"))
        ents = [{"id": e["id"], "kind": "agent", "name": e.get("name"), "dx": e["x"] - mx, "dy": e["y"] - my, "dz": e["z"] - mz,
                 "hp": e.get("hp"), "holding": e.get("weapon") or "nothing", "doing": e.get("doing") or "idle"} for e in people]
        ents += [{"id": e["id"], "kind": e["kind"], "dx": e["x"] - mx, "dy": e["y"] - my, "dz": e["z"] - mz, "hp": e.get("hp"),
                  **({"name": e["name"]} if e.get("name") else {})} for e in beasts]
        ents.sort(key=lambda e: abs(e["dx"]) + abs(e["dy"]))
        piles = {(x, y): pile for x, y, pile in t.get("items") or [] if pile}
        xs, ys = range(mx - R, mx + R + 1), range(my - R, my + R + 1)
        grid, used = [], set()
        for y in ys:
            row = []
            for x in xs:
                if (x, y) == (mx, my):
                    c = self.you
                elif (x, y) in at:
                    c = at[(x, y)]
                else:
                    c = self.char(x, y)
                    if c in "Zz":                           # (the rest of a structure shows as the structure)
                        hit = self.structure_at(x, y)
                        c = self.char(*hit[:2]) if hit else c
                    if self.block(x, y) == "none" and (x, y) in piles:
                        c = self.items_ch
                    elif self.block(x, y) == "none" and self._i(x, y)[0] in self.water:
                        c = self.water_ch
                used.add(c)
                row.append(c)
            grid.append("".join(row))
        inside = bool(self.land_col(mx, my) >> (mz - self.low + 1))
        heights = ["".join(self.height_char(col_floor(self.col(x, y)) if inside else max(col_floor(self.col(x, y)), col_top(self.land_col(x, y))))
                           for x in xs) for y in ys]
        roofs = ["".join("1" if col_top(c := self.col(x, y)) - col_floor(c) else "0" for x in xs) for y in ys]
        built = ["".join("-" if (lo := self.built_low(x, y, inside)) is None else self.height_char(lo) for x in xs) for y in ys]
        items = sorted(({"dx": x - mx, "dy": y - my, "items": p} for (x, y), p in piles.items() if abs(x - mx) <= R and abs(y - my) <= R),
                       key=lambda e: abs(e["dx"]) + abs(e["dy"]))
        signs = [{"dx": x - mx, "dy": y - my, "kind": self.block(x, y), "text": text}     # (in the watch's ticks, its own
                 for x, y, text in t.get("signs") or [] if abs(x - mx) <= R and abs(y - my) <= R]   #  view only: #633)
        signs.sort(key=lambda e: (abs(e["dx"]) + abs(e["dy"]), e["dy"], e["dx"]))   # (observe's order before its cap, #624)
        o = self.rules["ores_seen"]
        ores = []
        for k, zs in (self.region.get("ores") or {}).items():
            x, y = self.region["x"] + int(k) % self.region["w"], self.region["y"] + int(k) // self.region["w"]
            if abs(x - mx) <= o["r"] and abs(y - my) <= o["r"]:
                ores += [{"dx": x - mx, "dy": y - my, "z": int(z), "ore": ore} for z, ore in zs.items() if mz - o["below"] <= int(z) <= mz + o["above"]]
        ores.sort(key=lambda e: (abs(e["dx"]) + abs(e["dy"]) + abs(e["z"] - mz)))
        legend = self.rules["legend"]
        return {
            "tick": t["tick"], "time": t["time"],
            "self": {**self_obs, "x": mx, "y": my, "z": mz, "in_cave": inside, **self.climbs(mx, my, mz),
                     "over_head": bool(self.col(mx, my) >> (mz + 2 - self.low) & 1)},
            "grid": grid,
            **({"heights": heights} if any(set(h) - {"0"} for h in heights) else {}),
            **({"roofs": roofs} if any(set(r) - {"0"} for r in roofs) else {}),
            **({"built": built} if any(set(b) - {"-"} for b in built) else {}),
            "legend": {c: legend[c] for c in sorted(used) if c in legend},
            "entities": ents[:20], "items": items[:15], "signs": signs[:10],
            **({"ores": ores[:10]} if ores else {}),
            "events": list(events),
        }


class StreamGame:
    """The game's client (nexel_worlds.client.Client), whose observe() is the view made from the stream (--view stream,
    #211): its own body's fields from the game's observe (#624: what only the game knows of it), the rest from the
    hello's rules, a region round it and the newest tick of a watch on it. Everything else is the client's."""

    TICK_S = 2.0                                    # (the longest it waits for a tick after a watch: ticks come at 5 Hz or more)
    SLACK = 8                                       # (a region is asked this much wider than need(), and kept while it covers
    #                                                  need() and no change of the land in it was told: one region a walk of 8)

    def __init__(self, url: str):
        from nexel_worlds.client import Client
        self.client, self.view, self.tick, self.watching = Client(url), None, None, None
        self.fallbacks = 0                               # (observes answered by the game's own view: no tick in time)
        self.held, self.stale, self.regions, self.observes = None, True, 0, 0   # (the region kept; a land change told
        #                                                                          since; regions asked; observes made)
        self.fresh = asyncio.Event()
        self.client._read = self._read                   # (ticks have no id: the client's reader dropped them)

    def __getattr__(self, name):
        return getattr(self.client, name)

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
                if msg.get("type") == "resync" or (msg.get("type") == "event" and (msg.get("ev") or {}).get("type") in LAND):
                    self.stale = True                    # (the land changed round it, or the game says its picture may be
                    continue                             #  behind: the next observe asks its region again)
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

    async def observe(self) -> dict:
        self.observes += 1
        obs = await self.client.observe()
        me = obs["self"]
        r = self.view.r
        rect = {"x": me["x"] - r, "y": me["y"] - r, "w": 2 * r + 1, "h": 2 * r + 1}   # (its view only: a watch is a screen
        if self.watching != rect:                        #  the game spawns out of sight of)
            await self.client.request("watch", **rect)
            self.watching, self.tick = rect, None         # (a tick before the watch's answer is of the old rectangle)

        async def newer():                               # (a tick as new as its own fields, of this rectangle)
            while self.tick is None or self.tick["tick"] < obs["tick"]:
                self.fresh.clear()
                await self.fresh.wait()
        try:
            await asyncio.wait_for(newer(), self.TICK_S)
        except TimeoutError:                             # (no tick in time: the game's own view, counted)
            self.fallbacks += 1
            return obs
        t = self.tick
        at = next((e for e in t["entities"] if e.get("kind") == "agent" and e["id"] == me["id"]), None)
        if at is None:                                   # (not in its own watch's tick: the same)
            self.fallbacks += 1
            return obs
        need = self.view.need(at["x"], at["y"])
        h = self.held
        if self.stale or h is None or not (h["x"] <= need["x"] and h["y"] <= need["y"] and need["x"] + need["w"] <= h["x"] + h["w"]
                                            and need["y"] + need["h"] <= h["y"] + h["h"]):
            k = self.SLACK
            self.held, self.stale = {"x": need["x"] - k, "y": need["y"] - k, "w": need["w"] + 2 * k, "h": need["h"] + 2 * k}, False
            self.view.set_region(await self.client.request("region", **self.held))   # (a change told while it comes: asked again)
            self.regions += 1
        self.view.tick = t
        own = {k: v for k, v in me.items() if k not in ("step_up", "jump_up", "sheltered")}
        return self.view.view(me["id"], own, obs["events"])
