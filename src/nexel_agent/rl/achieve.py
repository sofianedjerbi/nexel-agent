"""Crafter-style achievements: +1 the first time each happens in an episode, over the whole game (a fixed list, so
a score can be told). Each one names something that happened, read from the game: an item came into the pack, an
action went through, the world around says you are in a shelter or a cave, a night was lived through. None says how.
The ones that need a look at the world each step are in rl/milestones.py."""

import math

from nexel_worlds.sim.entities import CREATURES
from nexel_worlds.tiles import ARMOR, BLOCKS, FOOD, RECIPES
from .actions import PLACE
from .judge import ENCLOSE
from .facts import HOSTILE  # noqa: F401  (core.py, milestones.py take it from here)
from .progress import left
from .works import MAKES, WORKED
from .social import SOCIAL

_MADE = {k for r in MAKES.values() for k in r.output} - {"stone", "hay"}        # (stone, hay also come from the land;
#   an ingot or a dish is made, not collected: #194)
COLLECT = tuple(sorted(({"dirt", "stone_block"} | set(FOOD) | {k for b in BLOCKS for k in b.drops}
                        | {d[0] for c in CREATURES.values() for d in c["drops"]}) - _MADE))
CRAFTS = tuple(MAKES)           # (the game's recipes and its works: an ingot, bread, cooked meat are made too, #194)
EATS = tuple(FOOD)
DEFEATS = tuple(k for k, c in CREATURES.items() if not c.get("untouchable"))
MILESTONES = ("till", "plant", "water_crop", "feed_animal", "milk_cow", "sleep_bed", "wear_any", "wear_armor",
              "place_5_kinds", "place_10_kinds", "shelter", "light_shelter", "house", "toolkit",
              "survive_night", "survive_2_nights", "survive_3_nights", "hale_day", "swim_across",
              "chunks_4", "chunks_9", "chunks_16", "enter_cave", "depth_5", "depth_10",
              "win_hurt", "evade_foe", "defeat_player", "survive_attack", "escape_attack", "fought_armed",
              "room_built", "roofed_room", "room_with_door", "bed_in_room")
ACHIEVEMENTS = tuple([f"collect_{x}" for x in COLLECT] + [f"craft_{x}" for x in CRAFTS] + [f"place_{x}" for x in PLACE]
                     + [f"eat_{x}" for x in EATS] + [f"defeat_{x}" for x in DEFEATS] + list(MILESTONES) + list(SOCIAL))


# What the player itself can know it has done, from its own acts and what came back (the sim and the live body alike):
# everything but what takes a look at the world (rl/milestones.py) or at other people (rl/social.py). The observation
# shows these (rl/encode.py), so a first time that pays can be told from a repeat that does not.
BY_ACT = ("till", "plant", "water_crop", "feed_animal", "milk_cow", "sleep_bed", "wear_any", "wear_armor",
          "place_5_kinds", "place_10_kinds", "fought_armed", "win_hurt")
# A first craft pays as deep as it is: its steps from bare hands (rl/progress.py left) over 4, at least 1. All paid
# 1, a plank and an axe were worth the same, and the wood of one axe bought several first crafts: r37-r47 made no tool
# (the policy gave a tool craft 0.2% when it was one action away). An axe or a spear is now worth about 3.
DEEP = {k: min(4.0, max(1.0, left(k, {}, lambda s: False) / 4)) for k in MAKES}     # (4 at most: no one craft outweighs a life)
# Another one made while one sits unused in the pack (a mailbox, a chair, a trough, a bench) costs a little: it burned
# the wood a tool needed, and r47 made 3 in 4 of its crafts again. Free to make again: what recipes take (stone, plank,
# rope...) and the pieces of a room (the game's ENCLOSE), which are needed by the dozen.
KEEP = {k for r in RECIPES.values() for k in r.inputs} | set(ENCLOSE)
WASTE = 0.05
KNOWN = tuple(a for a in ACHIEVEMENTS if a.startswith(("collect_", "craft_", "place_", "eat_", "defeat_")) or a in BY_ACT)


def from_wire(r: dict) -> dict:
    """The agent API's reply to an action, as the sim's own result (what Ledger.result reads)."""
    return {**(r.get("result") or {}), "ok": bool(r.get("ok")), "status": "interrupted" if r.get("error") == "interrupted" else None}


class Ledger:
    """What happened this episode, and the reward for it."""

    def __init__(self):
        self.done: set[str] = set()
        self.counts = {"crafts": 0, "places": 0, "fails": 0, "acts": 0, "idle": 0, "hits": 0, "won": 0, "lost": 0, "fled": 0}
        self.crafted: set[str] = set()
        self.placed: set[str] = set()
        self.foes: dict[int, str] = {}          # who hit me (id -> kind), till the fight is told
        self.killed: set[int] = set()

    def unlock(self, name: str) -> float:
        if name in ACHIEVEMENTS and name not in self.done:
            self.done.add(name)
            return 1.0
        return 0.0

    def result(self, tool: str, args: dict, res: dict, kind: str = "", hp: float = 20, have=lambda k: 0) -> float:
        """An action came back. have(item): what the pack holds now."""
        if res.get("status") == "interrupted":
            return 0.0
        self.counts["acts"] += 1
        if not res.get("ok", False):
            self.counts["fails"] += 1
            return 0.0
        r = 0.0
        if tool == "craft":
            self.counts["crafts"] += 1
            self.crafted.add(args.get("recipe"))
            rec = args.get("recipe")
            first = self.unlock(f"craft_{rec}")
            spare = rec in RECIPES and have(rec) > RECIPES[rec].output.get(rec, 1)      # (one was in the pack already)
            r += first * DEEP.get(rec, 1.0) - (WASTE if spare and res.get("ok", True) and rec not in KEEP else 0.0)
        elif tool == "place":
            self.counts["places"] += 1
            item = args.get("item")
            self.placed.add(item)
            r += self.unlock(f"place_{item}") + (self.unlock("plant") if item == "seed" else 0)
            r += self.unlock("place_5_kinds") if len(self.placed) >= 5 else 0
            r += self.unlock("place_10_kinds") if len(self.placed) >= 10 else 0
        elif tool == "take" and "works" in res:                  # (what a worker made, taken out: made as a craft is, #194)
            for item in (res.get("took") or {}):
                if item in WORKED:
                    self.counts["crafts"] += 1
                    self.crafted.add(item)
                    r += self.unlock(f"craft_{item}") * DEEP.get(item, 1.0)
        elif tool == "eat":
            r += self.unlock(f"eat_{args.get('item')}")
        elif tool == "attack":
            armed = bool(args.get("with"))                       # (a blow struck with a weapon in hand)
            self.counts["blows"] = self.counts.get("blows", 0) + 1
            self.counts["armed_blows"] = self.counts.get("armed_blows", 0) + armed
            r += self.unlock("fought_armed") if armed else 0
            if res.get("killed"):
                self.killed.add(int(args.get("target", -1)))
                r += self.unlock(f"defeat_{kind}") + (self.unlock("win_hurt") if kind in HOSTILE and hp <= 10 else 0)
        elif tool == "dig" and args.get("with") == "hoe":
            r += self.unlock("till")
        elif tool == "water" and any(t.get("ground") == "wet_tilled" for t in (res.get("changed") or {}).get("tiles", [])):
            r += self.unlock("water_crop")
        elif tool in ("feed", "milk", "sleep"):
            r += self.unlock({"feed": "feed_animal", "milk": "milk_cow", "sleep": "sleep_bed"}[tool])
        elif tool == "wear":
            r += self.unlock("wear_any") + (self.unlock("wear_armor") if args.get("item") in ARMOR else 0)
        return r

    def gained(self, before: dict, after: dict, made: dict) -> float:
        r = 0.0
        for k, n in after.items():
            if n > before.get(k, 0) + made.get(k, 0):
                r += self.unlock(f"collect_{k}")
        return r

    def close_fights(self, died: bool):
        for fid in list(self.foes):
            self.counts["won" if fid in self.killed else "lost" if died else "fled"] += 1
        self.foes.clear()


def crafter_score(rates: dict) -> float:
    """Crafter's score: the geometric mean of the success rates (in %), each plus one."""
    xs = [rates.get(a, 0.0) * 100 for a in ACHIEVEMENTS]
    return math.exp(sum(math.log(1 + x) for x in xs) / len(xs)) - 1
