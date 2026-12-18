"""Who spoke to the player, what they asked for, who gave it what: read from the observation's events, the same in
the sim and on the live server. The policy sees three flags of it (rl/encode.py); the social achievements (+1 once
each per episode, a few in two hundred: never per message, nothing for talking more or following people) are told
from it here."""

from nexel_worlds.landblocks import LAND_BLOCKS
from nexel_worlds.sim.constants import SAY_R, sec
from . import pile, pursue, works
from .actions import STEP
from .chars import DRAWN_OVER, UNKNOWN, VIEW_R
from .facts import Attack, Death, Drop, Give, Say, Took, events, handed, named

CELL_ITEMS = ("plank", "roof", "stone_block", "dirt", "wall")     # (what fills a cell; anything else stands in one: rl/plan.py BLOCKS)


def laid_as(item) -> str:
    """How a piece laid up a storey is kept in mind: as the cell's block or as a thing standing in it. Kept by its
    place alone, a plank laid read as the wall on it laid too: the tower's wall never went up, its flight ran short."""
    return "block" if item in CELL_ITEMS else "thing"

BODY_CH = DRAWN_OVER - {UNKNOWN}   # (a body drawn on a tile: itself, a person, a creature - not an unnamed tile)
ADDRESSED_S = sec(6)          # "answered someone": said something this soon after being spoken to
TALK_GAP = sec(30)            # a chat cooldown, the same for every speaker: a line once spoken to, or 30 s after the last
REFUSED = 3                   # a cell refused this often since the build last grew or the planner last chose it:
#                               the build verb lays the others (a loop bound: what to do about it is the planner's)
HIT_S = sec(15)               # "hit me lately", "I hit them lately"
ASKED_S = sec(30)             # an ask stays open this long
SOCIAL = ("greeted_someone", "answered_someone", "gave_item", "traded", "helped", "worked_near_player")
NEAR_WORK = 6


class SocialMemory:
    def __init__(self, me: str, items):
        self.me, self.items = me, tuple(items)
        self.said_to_me = -10 ** 9
        self.asked, self.asked_by, self.asked_at = None, None, -10 ** 9
        self.got_from: set[str] = set()       # who gave me something
        self.gave_to: set[str] = set()        # who I gave something to
        self.got_now: dict = {}               # what was given to me since the last look (not "collected")
        self.got_by: dict = {}                # the same, by giver
        self.hit_me: dict = {}                # who hit me, when
        self.i_hit: dict = {}                 # whom I hit, when
        self.my_last = -10 ** 9               # when I last said something
        self.last_hit = (None, None, -10 ** 9)   # who hit me last: (name, id, tick)
        self.home = None                      # (x, y) of the home's inside, once chosen (rl/build.py)
        self.pile = None                      # (x, y) where it fell, its things on the ground there (rl/pile.py)
        self.up_laid = set()                  # (x, y, z) laid up a storey, (x, y, "stairs"): the view shows the land only
        self.built = set()                    # (x, y, z) of a plank or roof it laid: a built cell (earth, stone: land)
        self.not_ready = {}                   # (tool, target id): the tick the game said it is ready again (not_ready's ready_at)
        self.stored = False                   # its chest at home holds what it stored there (rl/chest.py)
        self.rest, self.store, self.put, self.fetch = False, None, 0, False   # the planner's: home, store, stored, fetch
        self.pile_items, self.pile_end, self.carried = None, None, {}   # its things where it fell; how that ended (rl/pile.py)
        self.site, self.site_options, self.site_wait, self.site_told = "nearest", None, None, False   # (rl/siting.py; live with a planner: its choice)
        self.began: dict = {}                 # name: who struck the first blow of the incident with them
        self.drops: dict = {}                 # name: [(tick, items)] they let fall lately (facts.handed)
        self.where: dict = {}                 # each person: where I last saw them, (x, y, hp)
        self.words_tell = False               # live with a words model: it tells which lines are asks (rl/acts.py), not a name in them

    def see(self, obs: dict):
        tick, me = obs["tick"], obs.get("self") or {}
        if "x" in me:
            pile.seen(self, obs)                  # (where it fell, its deaths gone up: its things lie there - rl/pile.py)
            works.heard(self, obs)                # (what a furnace or a campfire near it holds: rl/works.py)
            pursue.saw(self, obs)                 # (where what gives something stands: rl/pursue.py)
            for ev in obs.get("events") or []:     # (a block taken away, heard: no longer laid - a wall of its own knocked
                if ev.get("type") == "floor" and ev.get("kind") is None and "dx" in ev:      # down under its roof, #141)
                    fx, fy = self.__dict__.get("seen_at") or (me["x"], me["y"]) if ev.get("by") == me.get("name") else (me["x"], me["y"])
                    x, y = fx + ev["dx"], fy + ev["dy"]     # (its own dig: from where it stood when it sent it - a climb digs,
                    #   then jumps - at its last look; another's: from here, where it heard it)
                    self.up_laid -= {(x, y, ev.get("z"), "block"), (x, y, ev.get("z"), "thing")}
                    self.built.discard((x, y, ev.get("z")))
            if self.__dict__.get("seen_at") not in (None, (me["x"], me["y"])):
                self.came_from = self.seen_at          # (the tile it stood on before this one)
            self.seen_at = (me["x"], me["y"])
            self.seen_z = me.get("z")                # (the height it stood at: a step shut here is not shut at another)
            if not me.get("in_cave") and not me.get("swimming"):
                self.sky_at = (me["x"], me["y"], me.get("z", 0))    # (the last spot it stood on dry land under the sky: the way out of a cave
                #   it fell into, a lake's bottom, a hole - mine.out walks back to it, seed 2013 sank to -16 and had none)
            grid, rf = obs.get("grid") or [], self.__dict__.get("refused") or {}
            for k, e in rf.items():               # (refused "occupied": held while its tile shows someone on it, as
                i, j = k[0] - me["x"] + VIEW_R, k[1] - me["y"] + VIEW_R           # last seen out of view; a thing in the
                if e.get("code") == "occupied" and 0 <= j < len(grid) and 0 <= i < len(grid[j]):   # way, no one drawn
                    e["held"] = grid[j][i] in BODY_CH                             # there: counted as any refusal)
        self.got_now, self.got_by = {}, {}
        for b in obs.get("entities", []):
            if b.get("kind") == "agent" and b.get("name"):
                self.where[b["name"]] = (me.get("x", 0) + b["dx"], me.get("y", 0) + b["dy"], b.get("hp", 0))
        for ev in events(obs):
            t = tick if ev.tick is None else ev.tick
            match ev:
                case Say(src=who) if who == self.me:
                    self.my_last = t
                case Say(src=who) if who:
                    self.said_to_me = t
                    if not self.words_tell and (it := next(iter(named(ev.text, self.items)), None)):
                        self.asked, self.asked_by, self.asked_at = it, who, t     # (the sim's neighbours: their lines are asks)
                case Attack(by=by, target=tgt) if tgt == self.me and by:
                    if not self.lately(by, t) or by not in self.began:   # (a new incident: they began it; in one tick,
                    #   the game's order of the blows - the order it ran the two acts)
                        self.began[by] = by
                    self.hit_me[by] = t
                    self.last_hit = (by, ev.id, t)                  # (a creature's blow says its id)
                case Attack(by=by, target=tgt) if by == self.me and tgt:
                    if not self.lately(tgt, t) or tgt not in self.began:   # (a new incident: it began it)
                        self.began[tgt] = self.me
                    self.i_hit[tgt] = t
                case Death(name=who) if who and who != self.me:      # (a hitter who fell is dealt with: no blow back
                    self.hit_me.pop(who, None)                       # at them when they come back - live trial 8: Rook
                    self.began.pop(who, None)                        # (a blow on them come back: a new incident, #298)
                    if self.last_hit[0] == who:                      # killed Mira 5 times, each time she respawned)
                        self.last_hit = (None, None, -10 ** 9)
                case Death(name=who) if who == self.me:              # (it fell: back, every blow begins a new
                    self.began.clear()                               #   incident - who began the last one is over)
                case Drop(name=who) if who and who != self.me:
                    self.drops.setdefault(who, []).append((t, dict(ev.items)))
                case Took(name=who) if who == self.me:               # (dropped by them, picked up: a gift, as a give)
                    for giver, k, n in handed(self.drops, ev.items, t, sec(30)):
                        self.got_from.add(giver)
                        self.got_now[k] = self.got_now.get(k, 0) + n
                        self.got_by.setdefault(giver, {})[k] = self.got_by.get(giver, {}).get(k, 0) + n
                case Give(src=who, to=to) if to == self.me and who:
                    self.got_from.add(who)
                    for k, n in ev.items.items():
                        self.got_now[k] = self.got_now.get(k, 0) + n
                        self.got_by.setdefault(who, {})[k] = self.got_by.get(who, {}).get(k, 0) + n

    def heard_ask(self, who, item, tick):
        """The words model told this line an ask (rl/acts.py): it opens, as a neighbour's does in the sim."""
        self.asked, self.asked_by, self.asked_at = item, who, tick

    def can_talk(self, tick) -> bool:
        """The chat cooldown (an interface limit, the same for anyone who talks): spoken to since my last line, or my
        last line TALK_GAP ago."""
        return self.said_to_me > self.my_last or tick - self.my_last >= TALK_GAP

    def people_flags(self, obs: dict, n: int) -> list:
        """For the n nearest beings: (hit me lately, I hit them lately); people only (a creature's kind says enough)."""
        tick, out = obs["tick"], []
        for e in obs.get("entities", [])[:n]:
            name = e.get("name") if e.get("kind") == "agent" else None
            out += [float(bool(name) and tick - self.hit_me.get(name, -10 ** 9) <= HIT_S),
                    float(bool(name) and tick - self.i_hit.get(name, -10 ** 9) <= HIT_S)]
        return out + [0.0] * (2 * n - len(out))

    def began_flags(self, obs: dict, n: int) -> list:
        """For the n nearest beings: they struck the first blow of the incident still on with me (a person; a blow back
        at them is defence, not a feud it began - #298)."""
        tick = obs["tick"]
        out = [float(e.get("kind") == "agent" and bool(e.get("name")) and self.they_began(e["name"], tick))
               for e in obs.get("entities", [])[:n]]
        return out + [0.0] * (n - len(out))

    def lately(self, name, tick) -> bool:
        """A blow between it and `name`, either way, HIT_S ago at most: an incident still on."""
        return tick - max(self.hit_me.get(name, -10 ** 9), self.i_hit.get(name, -10 ** 9)) <= HIT_S

    def they_began(self, name, tick) -> bool:
        """`name` struck first in the incident still on (a fight back at them is defence, not a feud it began)."""
        return self.lately(name, tick) and self.began.get(name) == name

    def hit_me_lately(self, name, tick) -> bool:
        return bool(name) and tick - self.hit_me.get(name, -10 ** 9) <= HIT_S

    def hitter(self, obs: dict):
        """The being that hit me last (HIT_S ago at most), if it is in view."""
        name, cid, t = self.last_hit
        if obs["tick"] - t > HIT_S:
            return None
        return next((e for e in obs.get("entities", []) if (cid is not None and e.get("id") == cid)
                     or (e.get("kind") == "agent" and e.get("name") == name)), None)

    def ask_open(self, tick) -> str | None:
        return self.asked if self.asked and tick - self.asked_at <= ASKED_S else None

    def capped(self, x, y, z) -> bool:
        """A built cell it laid at z with a block it laid over it: the game digs no cell under another (storeys.py).
        Or a block it laid in its home's own walls, stone too (land, so not in `built`): a climb's dig at head height
        took two of them out of a closed hut in the w world, and the home read open."""
        from .build import own
        return (x, y, z) in self.built and ((x, y, z + 1) in self.built or (x, y, z + 1, "block") in self.up_laid) or (
            (x, y, z, "block") in self.up_laid and (x, y) in own(self))

    def flags(self, obs: dict) -> tuple:
        """(spoken to just now, an ask open for something I carry, given something by someone this episode)"""
        tick, inv = obs["tick"], obs["self"].get("inventory", {})
        ask = self.ask_open(tick)
        return (float(tick - self.said_to_me <= ADDRESSED_S), float(bool(ask and inv.get(ask))), float(bool(self.got_from)))

    def gift(self, obs: dict) -> str | None:
        """What `give` hands over: what was asked for, if I carry it; else the thing I carry most of."""
        inv = obs["self"].get("inventory", {})
        ask = self.ask_open(obs["tick"])
        if ask and inv.get(ask):
            return ask
        return max(inv, key=inv.get) if inv else None

    def achieved(self, tool: str, args: dict, ok: bool, tick: int, near: float, to: str | None = None, cell=None,
                 why: str | None = None, held=None, code: str | None = None, stand=None, data=None) -> list:
        works.told(self, args, held)               # (a furnace's or a campfire's state, as a store or a take answered)
        if code == "not_ready" and "target" in args:    # (a cow milked lately: held to the game's tick, none: held, ready();
            self.not_ready[(tool, args["target"])] = (data or {}).get("ready_at")   # 31 milks of one cow in a row, #298)
        if tool == "dig" and ok and cell:          # (a cell dug, as the game says: a dig asked of a land cell digs a rock
            self.up_laid.add((*cell, "dug"))      # on its tile first - seed 7's tunnel took the rock for the cell under it)
        if tool in ("store", "take") and ok:                # (its chest: something in it once stored, none once all is taken)
            self.stored = tool == "store" or bool(args.get("item"))
            self.put += int(args.get("n") or 0) if tool == "store" else 0     # (what the game took, for the planner's store)
        if tool == "place" and ok and "x" in args:          # (what it laid where the view does not show: rl/build.py)
            if args.get("item") == "stairs":
                self.up_laid.add((args["x"], args["y"], "stairs"))
            elif "z" in args:                   # (a block in the cell or a thing standing there: a plank and the
                self.up_laid.add((args["x"], args["y"], args["z"], laid_as(args.get("item"))))   # wall on it, both)
                if laid_as(args.get("item")) == "block" and args.get("item") not in LAND_BLOCKS:
                    self.built.add((args["x"], args["y"], args["z"]))
        up = tool == "dig" and args.get("dir") == "up" and stand and why and code != "interrupted"           # (a dig up under a block over its head: the tile it stands on)
        reach = (tuple(stand) if up else (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1]) if tool == "dig" and args.get("dir") in STEP and "x" not in args and stand
                 else (args["x"], args["y"]) if tool in ("take", "store") and "x" in args else None)
        if reach and not ok and (code == "out_of_range" or up) and stand:   # (a dig, a take or a store the game says is out of reach - a tree
            k, rf = (*reach, "reach"), self.__dict__.setdefault("refused", {})   # or a furnace 'behind the land', seen from a cave
            old = rf.get(k, {})                                                  # or a ledge: counted per stand, as a place is, for
            stands = {**old.get("stands", {}), tuple(stand): old.get("stands", {}).get(tuple(stand), 0) + 1}   # site.let_go (TRIES)
            rf[k] = {"item": "dig up" if up else tool, "with": args.get("with"), "n": old.get("n", 0) + 1, "why": str(why)[:80], "at": tick, "stands": stands}   # and told by
            #   site.reach_told - seed 2000 asked a dig 3400 times, seed 2005 a take 3800)
        dug = (args["x"], args["y"], args["z"]) if {"x", "y", "z"} <= args.keys() else (          # (a dig by a direction at a
            (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1], args["z"]) if stand and "z" in args and args.get("dir") in STEP else None)   # height: that cell)
        if tool == "dig" and not ok and why and code in ("cannot_dig", "out_of_range", "need_tool", "occupied") and dug and (stand or code == "cannot_dig"):   # (a cell the game will not
            k, rf = dug, self.__dict__.setdefault("refused", {})            # dig - an ore under the
            was = rf.get(k, {})                                             # water's bottom, seed 2003:
            far = code == "out_of_range"                                    # 3390 digs) mine.py goes on to another
            sb = {i: v for i, v in stand_by(was).items() if i != "dig"} | ({"dig": tuple(stand)} if far else {})   # (out of range is of
            n = tries_by(was).get("dig", 0) * (not far or stand_by(was).get("dig", tuple(stand)) == tuple(stand)) + 1   # the stand it was dug
            #   from, as a place's is, #281: a cell five layers over the stand was asked 450 times from it, #297)
            if was and was.get("item") != "dig":                            # (a place refused there: its
                was["tries_by"], was["stand_by"] = {**tries_by(was), "dig": n}, sb   # words, count and hold stay, the planner's; the
            else:                                                           #  dig's tries beside them - each bounded, #281)
                rf[k] = {"item": "dig", "with": args.get("with"), "n": was.get("n", 0) + 1, "tries": n,
                         "tries_by": {"dig": n}, "why": str(why)[:80], "at": tick, **({"code": code} if code == "occupied" else {}),
                         **({"stand_by": sb} if sb else {})}      # (someone on it: held while its tile shows them, see(), as a place's)
        at = (args["x"], args["y"]) if "x" in args else (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1]) \
            if tool == "place" and stand and args.get("dir") in STEP else None    # (a bench put by a direction: the cell beside it)
        if tool == "jump" and stand and args.get("dir") in STEP and code == "hopped":   # (a jump that only hopped: no step ahead - level
            k, rf = (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1], "hop"), self.__dict__.setdefault("refused", {})
            rf[k] = {"item": "jump", "n": rf.get(k, {}).get("n", 0) + 1, "tries": rf.get(k, {}).get("tries", 0) + 1,   # ground, water
                     "why": "a hop on the spot", "at": tick, "z": self.__dict__.get("seen_z")}                          # or air: read by mine.out
        elif tool in ("step", "jump") and stand and args.get("dir") in STEP and code == "blocked":   # (a step or jump the game says a
            k, rf = (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1], "blocked"), self.__dict__.setdefault("refused", {})
            rf[k] = {"item": tool, "n": rf.get(k, {}).get("n", 0) + 1, "tries": rf.get(k, {}).get("tries", 0) + 1,   # tree or rock
                     "why": str(why)[:80], "at": tick, "code": code, "z": self.__dict__.get("seen_z")}   # is in the way: 3159 jumps at one tree, seed 2008; a way
            #   shut at one height is not at another (a bench on the land, a tunnel nine layers down)
        elif tool in ("step", "jump") and ok and stand and args.get("dir") in STEP:     # (it went: the way is open)
            for w in ("blocked", "hop"):
                self.__dict__.setdefault("refused", {}).pop((stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1], w), None)
        elif tool == "dig" and ok and cell:                                             # (a cell dug: the way through it is open)
            rf = self.__dict__.setdefault("refused", {})
            rf.pop((cell[0], cell[1], "blocked"), None)
            if len(cell) >= 3 and "dig" in tries_by(e := rf.get(k := tuple(cell[:3]), {})):   # (a cell the game would not dig, 'enclosed',
                by = {i: n for i, n in tries_by(e).items() if i != "dig"}             #  can open once one beside it is dug, #263: the
                if not by:                                                            #  dig's tries go, a place's refused there stay, #281)
                    del rf[k]
                else:
                    e["tries_by"] = by
                    if e.get("item") == "dig":
                        e["item"] = next(iter(by))
                        e["tries"] = by[e["item"]]
        if tool == "move_to" and "x" in args and code == "no_path":    # (a walk the game finds no way for, from wherever the body
            tx, ty = args["x"], args["y"]                              # stood: counted by where it goes, not by the tile it was
            np = self.__dict__.setdefault("no_path", {})               # sent from - each try of a build moved it a tile and the
            np[(tx, ty)] = np.get((tx, ty), 0) + 1                     # per-stand count never filled: 25 walks to (-6,23), #299)
            if np[(tx, ty)] >= REFUSED:
                self.__dict__.setdefault("no_way", set()).add((tx, ty))   # (held as a way found shut: site.no_way, the builder looks past)
        elif tool == "move_to" and ok and "x" in args:
            self.__dict__.setdefault("no_path", {}).pop((args["x"], args["y"]), None)    # (it went: the way is open)
        if tool == "place" and at:                          # (what the game refused where, and why, in its words: the
            k, rf = (*at, args.get("z")), self.__dict__.setdefault("refused", {})   # planner is told;
            if ok:                                          # laid since: no longer refused
                rf.pop(k, None)
            elif why:                                       # (an interrupted place is no refusal: no reason passed)
                was = rf.get(k, {})
                old = was if was.get("item") == args.get("item") else {}   # (another item's: counted anew, #268...
                by, sb, item = tries_by(was), stand_by(was), args.get("item")   #  ...but each item's tries stay, #275: two refused in turn
                same = code != "out_of_range" or sb.get(item) == stand    # reach REFUSED) (out of range is of the stand: counted from
                by[item] = by.get(item, 0) * same + 1                     #  it, each item from its own, #281)
                sb = {i: v for i, v in sb.items() if i != item} | ({item: stand} if code == "out_of_range" else {})
                rf[k] = {"item": item, "n": old.get("n", 0) + 1, "tries": by[item], "tries_by": by,
                         "why": str(why)[:80], "at": tick, **({"code": code} if code else {}), **({"held": old["held"]} if "held" in old and code == "occupied" else {}),
                         **({"stand": stand} if code == "out_of_range" else {}), **({"stand_by": sb} if sb else {})}
        """The social achievements an action that came back earned (the Ledger unlocks each once). near: how far the
        nearest other person is (tiles)."""
        if not ok:
            return []
        out = []
        if tool in ("say", "shout") and near <= SAY_R:
            out.append("answered_someone" if tick - self.said_to_me <= ADDRESSED_S else "greeted_someone")
        elif tool == "give" and to:
            out.append("gave_item")
            if args.get("item") == self.ask_open(tick) and to == self.asked_by:
                out.append("helped")
                self.asked = None
            if to in self.got_from:
                out.append("traded")
            self.gave_to.add(to)
        elif tool in ("dig", "craft", "place") and near <= NEAR_WORK:
            out.append("worked_near_player")
        return out

    def traded_back(self) -> bool:
        """Given something by someone I had given to (the other half of a trade)."""
        return bool(self.got_now) and bool(self.got_from & self.gave_to)


def refused(social, X, Y, z, dz, stand=None, items=None) -> bool:
    """Has the game refused a piece in this cell REFUSED times (a height-less one: the floor's)? The build verb lays
    the others; what to do about it is the planner's, told by home.refusals. A refusal for being out of range is of the
    stand it was laid from, not of the cell (#218): from another stand (x, y) it is tried again, and with no stand
    given (its stand not yet chosen) it does not count. With items, only a refusal of one of them counts (a bench the
    game will not put on water: a block it may; a bench put by a direction, kept as the floor's, is no refusal of the
    home's floor there, #268)."""
    rf = getattr(social, "refused", {})                 # (someone standing there: held till its tile shows them gone,
    #                                                     see() - sent again and again while they stood, live 12-05, #197)
    for k in ((X, Y, z), *[(X, Y, None)] * (dz <= 0)):
        e = rf.get(k, {})
        sb = stand_by(e)                                # (each item's own count, #275, and its own stand, #281: a bench out of
        if any(n >= REFUSED and sb.get(i, stand) == stand for i, n in tries_by(e).items() if items is None or i in items) \
                or (e.get("held") and (items is None or e.get("item") in items) and sb.get(e.get("item"), stand) == stand):   # range is no
            return True                                 #  stand of the bed refused there)
    return False


def tries_by(e: dict) -> dict:
    """A refusal's tries, item by item (#275): one count per item at a cell, so a bench and a bed refused there in turn
    each reach REFUSED, where one count for the cell started anew at each. (An entry kept from before: its one item's.)"""
    return dict(e["tries_by"]) if "tries_by" in e else {e.get("item"): e.get("tries", 0)} if e else {}


def stand_by(e: dict) -> dict:
    """The stand each item was refused out of range from (#281): its refusal counts from that stand only. (An entry kept
    from before: its one item's stand.)"""
    return dict(e["stand_by"]) if "stand_by" in e else {e.get("item"): e["stand"]} if "stand" in e else {}


def shut(social, X, Y, z=None) -> bool:
    """Has the game said REFUSED times that a step or jump onto this tile is blocked (a tree on it), at this height?
    Cleared once it went there, or dug it."""
    e = getattr(social, "refused", {}).get((X, Y, "blocked"), {})
    return e.get("tries", 0) >= REFUSED and (z is None or e.get("z") in (None, z))


def hopped(social, X, Y, z=None) -> bool:
    """Has a jump toward this tile only hopped REFUSED times (no step there to climb), at this height? Cleared once a
    jump or step went there."""
    e = getattr(social, "refused", {}).get((X, Y, "hop"), {})
    return e.get("tries", 0) >= REFUSED and (z is None or e.get("z") in (None, z))


def reach_again(social):
    """What the game refused as out of reach (a dig, a take, a store) is asked again from every stand (what was told stays):
    wherever the ways found shut are tried anew."""
    for k, v in getattr(social, "refused", {}).items():
        if k[2] == "reach":
            v["stands"] = {}
            v.pop("gave_up", None)


def try_again(social, near=None):
    """Refused cells are tried again (the count told the planner stays): all of them when the planner chose to build
    again knowing what was refused; with `near` (cells just laid), only those under or beside one of them."""
    reach_again(social)
    for k, v in getattr(social, "refused", {}).items():
        if not isinstance(k[2], str) and (near is None or _beside(k, near)):     # (a reach or a blocked step is no build refusal)
            v["tries"] = 0
            if "tries_by" in v:
                v["tries_by"] = dict.fromkeys(v["tries_by"], 0)


def _beside(k, near) -> bool:
    """Is refused cell k = (x, y, z or None) under-or-beside-laid: a cell laid under it, or beside it at its height."""
    x, y, z = k
    return any((nx, ny) == (x, y) and (z is None or nz == z - 1) or abs(nx - x) + abs(ny - y) == 1 and (z is None or nz == z)
               for nx, ny, nz in near)


def building_again(social, wants: bool, fresh: bool = True) -> bool:
    """The planner's build decision; choosing it anew (after another goal, or a new home) is its retry of what the
    game refused. Keeping the build it has, in whatever words, is not (live: it kept build each thought, rewording it,
    and each reset the refused counts - #212)."""
    if wants and fresh and social is not None:
        try_again(social)
    return wants
