"""Who spoke to the player, what they asked for, who gave it what: read from the observation's events, the same in
the sim and on the live server. The policy sees three flags of it (rl/encode.py); the social achievements (+1 once
each per episode, a few in two hundred: never per message, nothing for talking more or following people) are told
from it here."""

from nexel_worlds.landblocks import LAND_BLOCKS
from nexel_worlds.sim.constants import SAY_R, sec
from . import pile, pursue, works
from .chars import DRAWN_OVER, UNKNOWN, VIEW_R
from .facts import Attack, Death, Drop, Give, Say, Took, events, handed, named
from .refusals import REFUSED, _beside, building_again, hopped, note, reach_again, refused, shut, stand_by, tries_by, try_again  # noqa: F401
#   (the refusals' readers are still read from here: rl/refusals.py holds them, #290)

CELL_ITEMS = ("plank", "roof", "stone_block", "dirt", "wall")     # (what fills a cell; anything else stands in one: rl/plan.py BLOCKS)


def laid_as(item) -> str:
    """How a piece laid up a storey is kept in mind: as the cell's block or as a thing standing in it. Kept by its
    place alone, a plank laid read as the wall on it laid too: the tower's wall never went up, its flight ran short."""
    return "block" if item in CELL_ITEMS else "thing"

BODY_CH = DRAWN_OVER - {UNKNOWN}   # (a body drawn on a tile: itself, a person, a creature - not an unnamed tile)
ADDRESSED_S = sec(6)          # "answered someone": said something this soon after being spoken to
TALK_GAP = sec(30)            # a chat cooldown, the same for every speaker: a line once spoken to, or 30 s after the last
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
        self.chest = None                     # what its chest holds, as the game's last store or take answered (rl/home.py told)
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
            self._looked(obs, me)
        self.got_now, self.got_by = {}, {}
        for b in obs.get("entities", []):
            if b.get("kind") == "agent" and b.get("name"):
                self.where[b["name"]] = (me.get("x", 0) + b["dx"], me.get("y", 0) + b["dy"], b.get("hp", 0))
        self._heard(obs, tick)

    def _looked(self, obs: dict, me: dict):
        """Where it stands and what it laid or dug there, as a look shows it."""
        pile.seen(self, obs)                  # (where it fell, its deaths gone up: its things lie there - rl/pile.py)
        works.heard(self, obs)                # (what a furnace or a campfire near it holds: rl/works.py)
        pursue.saw(self, obs)                 # (where what gives something stands: rl/pursue.py)
        for ev in obs.get("events") or []:     # (a block taken away, heard: not laid any more - a wall of its own knocked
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

    def _heard(self, obs: dict, tick: int):
        """What the events of a look say: who spoke, who struck whom, who gave or let fall what."""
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
                 why: str | None = None, held=None, code: str | None = None, stand=None, data=None, chest=None) -> list:
        """The social achievements an action that came back earned (the Ledger unlocks each once). near: how far the
        nearest other person is (tiles). What it came back with is kept first: what it laid, what the game refused."""
        self._kept(tool, args, ok, cell, code, held, data, chest, tick)
        note(self, tool, args, ok, tick, why, code, stand, cell)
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

    def _kept(self, tool: str, args: dict, ok: bool, cell, code, held, data, chest=None, tick=None):
        """What an action came back with and is kept of it: a furnace's state, a cow not ready, a cell dug, its chest, what it laid."""
        works.told(self, args, held, tick)         # (a furnace's or a campfire's state, as a store or a take answered)
        if code == "not_ready" and "target" in args:    # (a cow milked lately: held to the game's tick, none: held, ready();
            self.not_ready[(tool, args["target"])] = (data or {}).get("ready_at")   # 31 milks of one cow in a row, #298)
        if tool == "dig" and ok and cell:          # (a cell dug, as the game says: a dig asked of a land cell digs a rock
            self.up_laid.add((*cell, "dug"))      # on its tile first - seed 7's tunnel took the rock for the cell under it)
        if tool in ("store", "take") and ok:                # (its chest: something in it once stored, none once all is taken)
            self.stored = tool == "store" or bool(args.get("item"))
            self.put += int(args.get("n") or 0) if tool == "store" else 0     # (what the game took, for the planner's store)
            if chest is not None:                           # (the chest's contents, as the game answered: #159)
                self.chest = {k: n for k, n in chest.items() if n}
        if tool == "place" and ok and "x" in args:          # (what it laid where the view does not show: rl/build.py)
            if args.get("item") == "stairs":
                self.up_laid.add((args["x"], args["y"], "stairs"))
            elif "z" in args:                   # (a block in the cell or a thing standing there: a plank and the
                self.up_laid.add((args["x"], args["y"], args["z"], laid_as(args.get("item"))))   # wall on it, both)
                if laid_as(args.get("item")) == "block" and args.get("item") not in LAND_BLOCKS:
                    self.built.add((args["x"], args["y"], args["z"]))

    def traded_back(self) -> bool:
        """Given something by someone I had given to (the other half of a trade)."""
        return bool(self.got_now) and bool(self.got_from & self.gave_to)
