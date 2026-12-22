"""The agent's view, made by the agent from what a player's page is told (#211, #236; nexel-worlds #624, #643): the
rules in the hello, the land in a `region`, the bodies and the items in the ticks of a `watch`, its own body from the
game's answer about it. The game draws nothing for it: how each thing is drawn is the agent's own (rl/chars.py), the
same 21 x 21 grid and fields the policy learned (rl/encode.py), so a body trained before reads it unchanged.

The live body makes it from the stream (StreamGame); the training env from the same facts made in-process by the
game's own code for a page (SimSight: views.py region, entities_in, items_in, signs_near). step_up, jump_up and
sheltered are the server's own code over the regions sent (stream_land.py, nexel-worlds #635), where the game has it.

What the agent reads of the game: the tiles' names, which are ground, and each structure's footprint (rules
`tiles`), the lowest height (`low`). A column is decoded as the region sends it (cells.col_runs). The view is a
snapshot of the last region and tick: a region is kept while it covers what the view needs and no change of the land
in it was told (ask()), and the watch is the view's own square."""

import asyncio
import json
import time

from nexel_worlds.sim.hearing import LAND

from nexel_worlds.cells import col_floor, col_solid, col_top, runs_col
from nexel_worlds.sim.bodies import reach_of
from nexel_worlds.sim.entities import ActionError
from nexel_worlds.tiles import DIRS

from . import chars

try:                                            # (nexel-worlds #635: the server's own step, jump and shelter over a copy)
    from nexel_worlds.stream_land import ROUND, StreamLand
except ImportError:                             # (an older game: observe's own, below)
    ROUND, StreamLand = 0, None

PARTS = ("part", "flat_part")
ROWS, BY_TILE, LISTED = ("rows", "ground", "stones", "levels"), ("cols", "mats", "ores", "stood"), ("floors", "water")   # (a
#  region's land, by how it is sent: views.py region)                   # (a structure's tiles but its anchor: drawn as the structure)


class RegionRefused(ConnectionError):
    """The game refused a region read: the view is marked stale, the next observe asks it whole again."""


class View:
    """What the stream has told: the rules (hello), the land (the last region over the view), the bodies and items (the
    last tick). view(self_obs) -> observe()'s dict."""

    def __init__(self, rules: dict):
        self.rules, self.r = rules, chars.VIEW_R
        self.names = {c: t.get("name") for c, t in rules["tiles"].items()}
        self.ground = {c for c, t in rules["tiles"].items() if t.get("ground")}
        self.region, self.tick = None, None
        self.land = None
        self.low = rules["low"]
        self.foot = {t["name"]: tuple(t["foot"]) for t in rules["tiles"].values() if t.get("foot")}
        self.held, self.stale, self.dirty = None, True, set()   # (the region held; it must be asked whole again; the
        #                                                            tiles of it the land changed on since)
        self.next = None                                # (the region the watch is on, before it is held: watch())
        self.abed = {}                                  # (who lies in which bed: the game's "sleep" events, as a page hears them)
        self.last_beds = []                             # (the beds its sleep lay in at the last view, x, y, z: answered)

    SLACK = 8                                           # (a region is asked this much wider than need(): one region a walk of 8)

    def ask(self, x, y) -> tuple[dict, bool] | None:
        """What to ask the game for, the agent at (x, y): (rect, True) a whole region (the one held does not cover its
        view, or the game said its picture may be behind); (rect, False) the tiles of it the land changed on, to
        patch() in, as a page keeps its land true; None: the one held is true. A whole region is the one watch() set the
        watch on while it covers the view (the agent a step on since): the watch stays on its square (#238)."""
        need = self.need(x, y)
        if not self.stale and self.covers(x, y):
            if not self.dirty:
                return None
            xs, ys = [c[0] for c in self.dirty], [c[1] for c in self.dirty]
            self.dirty = set()
            return {"x": min(xs), "y": min(ys), "w": max(xs) - min(xs) + 1, "h": max(ys) - min(ys) + 1}, False
        held = next((h for h in (self.held, self.next) if self.fits(h, need)), None) or self.around(need)
        self.held, self.next, self.stale, self.dirty = held, None, False, set()
        return held, True

    def around(self, need) -> dict:
        """The region asked for a view's need: SLACK wider each way."""
        k = self.SLACK
        return {"x": need["x"] - k, "y": need["y"] - k, "w": need["w"] + 2 * k, "h": need["h"] + 2 * k}

    @staticmethod
    def fits(h, need) -> bool:
        return h is not None and h["x"] <= need["x"] and h["y"] <= need["y"] \
            and need["x"] + need["w"] <= h["x"] + h["w"] and need["y"] + need["h"] <= h["y"] + h["h"]

    def covers(self, x, y) -> bool:
        """Does the region held cover what the view needs, the agent at (x, y)?"""
        return self.fits(self.held, self.need(x, y))

    def told(self, ev: dict):
        """An event: a change of the land in the region held marks its tiles, and those beside them (an ore shows
        where a side of it is open), to be asked again (ask())."""
        if ev.get("type") == "sleep":                   # (told to every page, x and y the bed's: sim/sleeping.py; the
            if ev.get("what") == "down":                 #  browser's own line of it, sleeping.js. Up, or the night passed:
                self.abed[ev.get("name")] = (ev["x"], ev["y"], ev.get("z"), ev.get("tick", 0))   # out of its bed, #278;
                #                                  z: which bed of its tile, a land bed or one upstairs, nexel-worlds#676)
            elif ev.get("what") == "up":
                self.abed.pop(ev.get("name"), None)
            elif ev.get("what") == "passed":
                self.abed.clear()
        h = self.held
        if ev.get("type") not in LAND or h is None:
            return
        cells = (ev.get("cells") or ()) if ev["type"] == "water" else [(ev.get("x"), ev.get("y"))]
        for c in cells:
            if c[0] is None:
                continue
            for x in (c[0] - 1, c[0], c[0] + 1):
                for y in (c[1] - 1, c[1], c[1] + 1):
                    if h["x"] <= x < h["x"] + h["w"] and h["y"] <= y < h["y"] + h["h"]:
                        self.dirty.add((x, y))

    def answered(self, tool: str, args: dict, r: dict, tick: int):
        """The game's answer to its own act: a sleep refused, someone in that bed (bed_taken: their name, as it is told
        you) is a body lying there, though no "down" was heard (it lay down before this view was made, #278)."""
        if tool == "sleep" and r.get("error") == "bed_taken" and "x" in args and (r.get("data") or {}).get("name"):
            z = next((bz for bx, by, bz in self.last_beds if (bx, by) == (args["x"], args["y"])), None)
            self.abed[r["data"]["name"]] = (args["x"], args["y"], z, tick)   # (the bed its sleep aimed at, as the view
            #                                  last saw it: else no height known, either bed of its tile)

    def patch(self, sub: dict):
        """A region of some of the held one's tiles (ask()), put in place of what it said of them."""
        g, w = self.region, self.region["w"]
        ox, oy, sw = sub["x"] - g["x"], sub["y"] - g["y"], sub["w"]
        at = lambda k: (oy + int(k) // sw) * w + ox + int(k) % sw        # noqa: E731  (its tile's index in the held one)
        inside = {(oy + j) * w + ox + i for j in range(sub["h"]) for i in range(sw)}
        for f in ROWS:                                   # (a char per tile, a string per row)
            for j, part in enumerate(sub[f]):
                row = g[f][oy + j]
                g[f][oy + j] = row[:ox] + part + row[ox + sw:]
        for f in BY_TILE:                                # ({tile's index: what is so of it})
            g[f] = {**{k: v for k, v in (g.get(f) or {}).items() if int(k) not in inside},
                    **{str(at(k)): v for k, v in (sub.get(f) or {}).items()}}
        for f in LISTED:                                 # ([tile's index, ...])
            g[f] = [e for e in g.get(f) or [] if e[0] not in inside] + [[at(e[0]), *e[1:]] for e in sub.get(f) or []]
        self.set_region(g)

    def watch(self, x, y) -> dict:
        """The rectangle it watches, the agent at (x, y): the region held less ROUND round it (the game tells an agent's
        socket the land's changes as far as ROUND round what it watches, server.py: so every change in the region held
        is told), or, before a region covers it, the region it is about to ask (kept as `next`: ask() asks it while it
        covers the view) less ROUND."""
        h = self.held if self.covers(x, y) else None
        if h is None:
            h = self.next if self.fits(self.next, self.need(x, y)) else self.around(self.need(x, y))
            self.next = h
        return {"x": h["x"] + ROUND, "y": h["y"] + ROUND, "w": h["w"] - 2 * ROUND, "h": h["h"] - 2 * ROUND}

    def need(self, x, y) -> dict:
        """The region to ask for, the agent at (x, y): its view, and west and south of it as far as a structure reaches
        (a part in view is told as its structure, whose anchor may lie outside the view)."""
        pw, ph = (max((f[k] for f in self.foot.values()), default=1) - 1 for k in (0, 1))
        pad = ROUND                                      # (a shelter is searched this far round: stream_land.py)
        r, west, south = self.r, max(pw, pad), max(ph, pad)
        return {"x": x - r - west, "y": y - r - pad, "w": 2 * r + 1 + west + pad, "h": 2 * r + 1 + pad + south}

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

    def name(self, x, y) -> str:
        """What the region says stands on the tile, or its ground: the game's name for it."""
        k, i, j = self._i(x, y)
        c = self.region["rows"][j][i]
        return self.names.get(c, c)

    def block(self, x, y) -> str:
        k, i, j = self._i(x, y)
        c = self.region["rows"][j][i]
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
        while (cell := col.get(z)) is not None and cell[0] != chars.STAIRS:
            z -= 1
        return z + 1 if z < lv else None

    def set_region(self, g: dict):
        self.region = g
        self.cols = {int(k): v for k, v in (g.get("cols") or {}).items()}
        self.floors = {}
        for k, z, kind, thing in g.get("floors") or []:
            self.floors.setdefault(k, {})[z] = (kind, thing)
        self.water = {k for k, *_ in g.get("water") or []}
        if StreamLand is not None:                      # (a copy of this region alone: it covers all the view asks of it, and
            self.land = StreamLand()                    #  StreamLand.add keeps an older region's built cells a newer one has
            self.land.add(g)                            #  not, nexel-worlds #648)

    def climbs(self, x, y, z) -> dict:
        """step_up, jump_up and sheltered from the land sent (the server's code: stream_land.py), or none (observe's stand)."""
        if self.land is None:
            return {}
        me = StreamLand.body(x, y, z)
        h = self.land.height(me)                    # (step_in: where a step lands at or under its height, as the game lands
        step_in = [d for d, (dx, dy) in DIRS.items()  # it - under an overhang the heights show the top, a wall three up: #331)
                   if (land := self.land.lands(h, x, y, x + dx, y + dy, climbs=True, jump=False)) is not None and land <= h]
        return {"step_up": self.land.ways_up(me, False), "jump_up": self.land.ways_up(me, True), "step_in": step_in,
                "sheltered": self.land.sheltered(x, y)}

    def reached(self, x, y, z, xs, ys) -> tuple[list | None, list]:
        """Where each tile's block stands (world.stands: up where it stood over a tunnel dug under it, else the tile's
        lowest ground) and the tiles in use reach whose block is behind the land from (x, y, z) (bodies.land_between):
        the server's code over the land sent (stream_land.py), the two things the game asks of a reach (bodies.target,
        #250). (None, []) on a game without it."""
        if self.land is None:
            return None, []
        w, me, n = self.land.world, StreamLand.body(x, y, z), int(reach_of("use") + .5)
        stands = ["".join(chars.height_char(w.stands(i, j)) for i in xs) for j in ys]
        behind = [[i - x, j - y] for j in range(y - n, y + n + 1) for i in range(x - n, x + n + 1)
                  if self.block(i, j) != "none" and self.land.land_between(me, i, j, w.stands(i, j))]
        return stands, behind

    def beds(self, x, y, z, spawn=None) -> list:
        """The beds a sleep from (x, y, z) lies in, [[dx, dy, dz, wakes]]: each tile in use reach asked of the game's own
        choice (sleeping.py bed_at: in reach, not behind the land, a bed upstairs at its floor's height, the land's where
        it stands) over the land sent (stream_land.py). A bed upstairs is no char of the grid, the land's: #278. `wakes`:
        1 when a sleep there leaves where it wakes as it is, the spawn the game's sleep sets being `spawn` already
        ([x, y, z] on a built floor, else [x, y]: _tool_sleep), so a land bed and one upstairs on a tile are told apart.
        [] on a game without bed_at (before nexel-worlds#674)."""
        if self.land is None or not hasattr(self.land, "bed_at"):
            return []
        me, n, out = StreamLand.body(x, y, z), int(reach_of("use") + .5), []
        me.flying = z                                   # (the tick's z is the game's own height(a), in the air too: the
        #                                                  height it leapt from, which height() reads as is from flying)
        for j in range(y - n, y + n + 1):
            for i in range(x - n, x + n + 1):
                try:
                    bx, by, bz = self.land.bed_at(me, {"x": i, "y": j})
                except ActionError:
                    continue
                at = [bx, by, bz] if self.land.floors.get(bx, by, bz) else [bx, by]
                out.append([bx - x, by - y, bz - z, int(list(spawn or ()) == at)])
        return out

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
            at[(e["x"], e["y"])] = chars.AGENT
        for e in beasts:
            at.setdefault((e["x"], e["y"]), chars.BODIES.get(e["kind"], chars.UNKNOWN))
        ents = [{"id": e["id"], "kind": "agent", "name": e.get("name"), "dx": e["x"] - mx, "dy": e["y"] - my, "dz": e["z"] - mz,
                 "hp": e.get("hp"), "holding": e.get("weapon") or "nothing", "doing": e.get("doing") or "idle"} for e in people]
        # (a wild one's "act": what it does, as the game draws it - asleep or not, rl/bed.py prowled)
        ents += [{"id": e["id"], "kind": e["kind"], "dx": e["x"] - mx, "dy": e["y"] - my, "dz": e["z"] - mz, "hp": e.get("hp"),
                  **({"name": e["name"]} if e.get("name") else {}), **({"act": e["act"]} if e.get("act") else {})} for e in beasts]
        ents.sort(key=lambda e: abs(e["dx"]) + abs(e["dy"]))
        piles = {(x, y): pile for x, y, pile in t.get("items") or [] if pile}
        xs, ys = range(mx - R, mx + R + 1), range(my - R, my + R + 1)
        grid, used = [], set()
        for y in ys:
            row = []
            for x in xs:
                if (x, y) == (mx, my):
                    c = chars.YOU
                elif (x, y) in at:
                    c = at[(x, y)]
                else:
                    n = self.name(x, y)
                    if n in PARTS:                          # (the rest of a structure shows as the structure)
                        hit = self.structure_at(x, y)
                        n = self.name(*hit[:2]) if hit else n
                    c = chars.ch(n)
                    if self.block(x, y) == "none" and (x, y) in piles:
                        c = chars.ITEMS
                    elif self.block(x, y) == "none" and self._i(x, y)[0] in self.water:
                        c = chars.WATER
                used.add(c)
                row.append(c)
            grid.append("".join(row))
        inside = bool(self.land_col(mx, my) >> (mz - self.low + 1))
        heights = ["".join(chars.height_char(col_floor(self.col(x, y)) if inside else max(col_floor(self.col(x, y)), col_top(self.land_col(x, y))))
                           for x in xs) for y in ys]
        roofs = ["".join("1" if col_top(c := self.col(x, y)) - col_floor(c) else "0" for x in xs) for y in ys]
        built = ["".join("-" if (lo := self.built_low(x, y, inside)) is None else chars.height_char(lo) for x in xs) for y in ys]
        stands, behind = self.reached(mx, my, mz, xs, ys)
        beds = self.beds(mx, my, mz, self_obs.get("spawn"))
        self.last_beds = [(mx + b[0], my + b[1], mz + b[2]) for b in beds]
        if not t.get("night", True):                     # (a body lies in a bed while the night lasts, and gets up at its end
            self.abed = {k: v for k, v in self.abed.items() if v[3] > t["tick"]}   # with no word: sim/sleeping.py. Not one told
        #                                                  after this tick: the night's first "down" may come before its tick)
        taken = [[x - mx, y - my, None if z is None else z - mz] for who, (x, y, z, _) in self.abed.items()
                 if who != self_obs.get("name") and abs(x - mx) <= R and abs(y - my) <= R]
        items = sorted(({"dx": x - mx, "dy": y - my, "items": p} for (x, y), p in piles.items() if abs(x - mx) <= R and abs(y - my) <= R),
                       key=lambda e: abs(e["dx"]) + abs(e["dy"]))
        signs = [{"dx": x - mx, "dy": y - my, "kind": self.block(x, y), "text": text}     # (in the watch's ticks, its own
                 for x, y, text in t.get("signs") or [] if abs(x - mx) <= R and abs(y - my) <= R]   #  view only: #633)
        signs.sort(key=lambda e: (abs(e["dx"]) + abs(e["dy"]), e["dy"], e["dx"]))   # (observe's order before its cap, #624)
        o = chars.ORES_SEEN
        ores = []
        for k, zs in (self.region.get("ores") or {}).items():
            x, y = self.region["x"] + int(k) % self.region["w"], self.region["y"] + int(k) // self.region["w"]
            if abs(x - mx) <= o["r"] and abs(y - my) <= o["r"]:
                ores += [{"dx": x - mx, "dy": y - my, "z": int(z), "ore": ore} for z, ore in zs.items() if mz - o["below"] <= int(z) <= mz + o["above"]]
        ores.sort(key=lambda e: (abs(e["dx"]) + abs(e["dy"]) + abs(e["z"] - mz)))
        return {
            "tick": t["tick"], "time": t["time"], **({"night": t["night"]} if "night" in t else {}),   # (the game's is_night)
            "self": {**self_obs, "x": mx, "y": my, "z": mz, "in_cave": inside, **self.climbs(mx, my, mz),
                     "over_head": bool(self.col(mx, my) >> (mz + 2 - self.low) & 1)},
            "grid": grid,
            **({"heights": heights} if any(set(h) - {"0"} for h in heights) else {}),
            **({"roofs": roofs} if any(set(r) - {"0"} for r in roofs) else {}),
            **({"built": built} if any(set(b) - {"-"} for b in built) else {}),
            **({"stands": stands} if stands and stands != heights else {}),     # (read where they differ: dz_of)
            **({"behind": behind} if behind else {}),
            **({"beds": beds} if beds else {}),                  # (where its sleep lies, the game's choice: bed_at)
            **({"beds_taken": taken} if taken else {}),      # (someone else lies in it: the game's sleep is refused, bed_taken)
            "legend": {c: chars.LEGEND[c] for c in sorted(used) if c in chars.LEGEND},
            "entities": ents[:20], "items": items[:15], "signs": signs[:10],
            **({"ores": ores[:10]} if ores else {}),
            "events": list(events),
        }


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
