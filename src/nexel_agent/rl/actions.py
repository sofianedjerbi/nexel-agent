"""What a learning player can do: the action table (primitive game tools), what each means as a tool call, and which
ones the game would refuse outright, from what the observation shows (the legal mask: the game's rules, never a
preference among the legal ones). Nothing here decides anything: `with` is a tool you carry or bare hands, attack
swings the strongest weapon you carry at the nearest being, feed gives the first food you carry that animals eat,
wear puts on the first piece you carry (armor first), give hands over what the goal or that person's ask names, ask
names what the goal needs - the "how" of one action. Only numpy (it runs in the game's Python)."""

import numpy as np

from nexel_worlds.sim.bodies import in_reach, reach_of
from nexel_worlds.sim.constants import FOOD_MAX
from .chars import VIEW_R
from nexel_worlds.sim.entities import CREATURES
from .chars import HIGH, ITEMS, LOW, WATER, YOU, height_char
from . import bed, held, ring, vocab, works
from .facts import short
from .verbs import held_tool
from nexel_worlds.tiles import ARMOR, BLOCKS, FEED, FILLERS, FOOD, GROUNDS, PLACEABLE, RECIPES, REACH, WEAPONS, WEAR
from . import chars
USE_R = REACH["use"]   # (the game's one reach table: tiles.py REACH; USE_R was its old name)

DIRS = ("N", "E", "S", "W")
STEP = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
PLACE = tuple(sorted(set(PLACEABLE) | set(FILLERS) | {"roof", "stairs", "ladder"}))
CRAFT = tuple(RECIPES)
EAT = tuple(FOOD)
FARM = ("chicken", "cow", "chick", "calf")
WEAR_ORDER = tuple(sorted(WEAR, key=lambda w: (-ARMOR.get(w, 0), w)))
GROUND_CH = {chars.ch(g.name) for g in GROUNDS} | {WATER, ITEMS, YOU}       # (a tile with nothing standing on it)
SOLID_CH = {chars.ch(b.name) for b in BLOCKS if b.solid and b.name != "none"}
BLOCK_NAME = {chars.ch(b.name): b.name for b in BLOCKS}


def _actions():
    acts = [("noop", None, None)]
    acts += [("step", d, None) for d in DIRS]
    acts += [("jump", d, None) for d in DIRS]
    acts += [("dig", d, w) for w in (None, "axe", "pickaxe", "hoe") for d in DIRS]
    acts += [("dig_at", d, h) for h in (1, 2) for d in DIRS]          # the land in front, a layer or two over your feet
    acts += [("climb", d, None) for d in DIRS]      # a step up a wall: the land in front at head height dug, then a jump
    acts += [("dig_down", None, None), ("pick_up", None, None), ("attack", None, None)]
    acts += [("water", None, None), ("sleep", None, None), ("feed", None, None), ("milk", None, None), ("wear", None, None)]
    acts += [("place", None, it) for it in PLACE]
    acts += [("craft", None, r) for r in CRAFT]
    acts += [("eat", None, f) for f in EAT]
    acts += [("say", None, None), ("give", None, None)]     # (appended: a policy trained before them keeps its indices)
    acts += [("ask", None, None), ("approach", None, None)]
    acts += [("attack", None, k) for k in (1, 2)]     # attack the 2nd, 3rd nearest being (the obs's slots); plain attack: the 1st
    acts += [("attack", None, "back")]                # attack whoever hit me last (rl/social.py)
    acts += [("ring", None, None)]                    # walls round me from the pack (rl/ring.py)
    acts += [("pursue", None, None)]                  # the goal's next step (rl/pursue.py)
    acts += [("build", None, None)]                   # the home's next step (rl/build.py)
    return tuple(acts)


ACTIONS = vocab.ACTIONS + tuple(a for a in _actions() if a not in vocab.ACTIONS)     # (the learned ones in their rows,
#  what the game has added since after them: rl/vocab.py)
N_ACTIONS = len(ACTIONS)
RING_I = next(i for i, a in enumerate(ACTIONS) if a[0] == "ring")


def action_name(i: int) -> str:
    kind, d, arg = ACTIONS[i]
    return "_".join(str(p) for p in (kind, d, arg) if p)


def _near(obs, kinds, r=USE_R):
    return [e for e in obs.get("entities", []) if e.get("kind") in kinds and max(abs(e["dx"]), abs(e["dy"])) <= r]


def _people(obs, r):
    return [e for e in obs.get("entities", []) if e.get("kind") == "agent" and max(abs(e["dx"]), abs(e["dy"])) <= r]


def person(obs, goal):
    """The goal's person: in view, as the game shows them ("seen" 1; where they are is kept on the goal), or where
    they were last seen, from here ("seen" 0). None: no person, or never seen."""
    if goal is None or not goal.person:
        return None
    me = obs["self"]
    p = next((e for e in obs.get("entities", []) if e.get("kind") == "agent" and e.get("name") == goal.person), None)
    if p is not None:
        goal.seen = (me["x"] + p["dx"], me["y"] + p["dy"], p.get("hp", 0))
        return {**p, "seen": 1}
    if goal.seen is None:
        return None
    x, y, hp = goal.seen
    return {"dx": x - me["x"], "dy": y - me["y"], "hp": hp, "seen": 0}


def wanted(obs, goal) -> str | None:
    """The item an ask names: the goal's (gather, ask), or the first input a craft goal still lacks."""
    if goal is None or not goal.item:
        return None
    if goal.kind in ("gather", "ask"):
        return goal.item
    if goal.kind == "craft" and goal.item in works.MAKES:      # (made by a recipe or a work)
        return next(iter(short(works.MAKES[goal.item], obs["self"].get("inventory", {}))), None)
    return None


def handed(obs, goal, social, to) -> str | None:
    """What give hands to that person: the goal's item (give goal, that person), else what they asked me for."""
    inv = obs["self"].get("inventory", {})
    if goal is not None and goal.kind == "give" and goal.person == to and goal.item and inv.get(goal.item):
        return goal.item
    ask = social.ask_open(obs["tick"]) if social else None
    return ask if ask and social.asked_by == to and inv.get(ask) else None


def to_command(i: int, obs: dict, facing: str, social=None, goal=None):
    """The game tool and args for action i (None: keep doing what you do). Words are placeholders: on the live
    server the LLM writes them."""
    kind, d, arg = ACTIONS[i]
    me = obs["self"]
    inv = me.get("inventory", {})
    if kind == "noop":
        return None
    if kind in ("step", "jump", "pick_up"):
        return kind, {"dir": d} if kind != "pick_up" else {}
    if kind in ("dig", "dig_at", "climb", "dig_down"):
        w = held_tool(inv, arg) if kind == "dig" and arg else tool_for(obs, d if kind == "dig" else None)
        z = {"dig_at": arg, "climb": 2}.get(kind)
        up = me["over_head"] if me.get("over_head") is not None else bool(me.get("in_cave"))   # (the game says it,
        shut = {"up": up, "ahead": bool(me.get("in_cave") or _front(obs, d)[1] >= 2) and not _dug_in_vain(obs, d, social, w)} \
            if kind == "climb" else {}                                                                    # nexel-worlds#629)
        return ("dig" if kind == "dig_at" else kind), {**({"dir": d} if d else {}), **({"z": int(me.get("z", 0)) + z} if z else {}),
                                                       **({"with": w} if w else {}), **shut}   # (climb: what it must dig)
    if kind == "attack":                                  # (the being in that slot of the obs: nearest first)
        ents = obs.get("entities", [])
        if arg == "back":
            e = social.hitter(obs) if social else None
        else:
            e = ents[arg or 0] if len(ents) > (arg or 0) else None
        w = max((w for w in WEAPONS if inv.get(w)), key=lambda w: WEAPONS[w], default=None)
        return "attack", {"target": e["id"] if e else -1, **({"with": w} if w else {})}   # (one swing: each next one,
        #   or a flight, is the body's own choice at its next decision - no fight to the end decided here, #150)
    if kind == "water":
        return "water", {"dir": facing, "with": "watering_can"}
    if kind == "sleep":                                     # (the bed in reach the mask saw, by where it is: rl/bed.py)
        return "sleep", bed.in_reach(obs) or {"dir": facing}
    if kind in ("feed", "milk"):
        near = _near(obs, FARM) if kind == "feed" else held.cows(obs, social)
        food = next((f for f in FEED if inv.get(f)), None)
        return kind, {"target": near[0]["id"] if near else -1, **({"item": food} if kind == "feed" and food else {})}
    if kind == "wear":
        worn = set((me.get("wearing") or {}).values())
        return "wear", {"item": next((w for w in WEAR_ORDER if inv.get(w) and w not in worn), "")}
    if kind == "place":
        return "place", {"dir": facing, "item": arg}
    if kind == "ring":
        p = ring.plan(obs, GROUND_CH) or []
        return "ring", {"pieces": [(me["x"] + dx, me["y"] + dy, it) for dx, dy, it in p]}
    if kind == "say":
        return "say", {"text": "hi"}
    if kind == "ask":
        return "say", {"text": f"could you spare some {wanted(obs, goal) or 'help'}?", "ask": wanted(obs, goal)}
    if kind == "give":
        p = next((e for e in _people(obs, VIEW_R) if handed(obs, goal, social, e.get("name")) and within(obs, e, "give")), None)
        return "give", {"target": p["id"] if p else -1, "item": (handed(obs, goal, social, p.get("name")) if p else "") or "", "n": 1}
    if kind == "approach":
        p = person(obs, goal)
        return "move_to", to_person(obs, p) if p else {"x": me["x"], "y": me["y"]}
    if kind == "craft":
        return "craft", {"recipe": vocab.now(arg)}      # (a learned row, as the game names its recipe now: rl/vocab.py)
    if kind == "pursue":
        from .site import walked_nowhere
        step = pursued(obs, goal, social)
        if step and step[0] == "move_to" and social is not None and walked_nowhere(social, step[1], obs["self"]):
            step = shut_in(obs, social) or pursued(obs, goal, social)   # (that way shut: out of a pocket it is shut in,
        return step                                  # else the next way - craft axe, seed 12: 586 walks in place)
    if kind == "build":
        from .site import walked_nowhere
        step = built(obs, social)
        walk = step and (step[1] if step[0] == "move_to" else step[1].get("go") if step[0] == "ring" else None)
        if walk and walked_nowhere(social, walk, obs["self"]):   # (a ring's walk to its stand too - the T on seed 100:
            step = built(obs, social)                 # 2585 times) - that way shut: the next step without it (rl/site.py)
        return step
    return "eat", {"item": arg}


def pursued(obs, goal, social):
    """The goal's next step as a tool call, or None (rl/pursue.py, with this module's own readings of a goal)."""
    from .pursue import next_step                         # (it reads the goal with the helpers here)
    return next_step(obs, goal, social, person=person, wanted=wanted, handed=handed, tool_for=tool_for,
                     ground_ch=GROUND_CH, dirs=STEP)


def shut_in(obs, social):
    """The way out of a pocket of open ground it is shut in (rl/site.py way_out), the home's own pieces kept; None
    when the ground goes on (live trial 12: walks to trees outside a pen of its own fence and an old hut's walls)."""
    from .build import CLEARABLE, DOOR_CH, own
    from .site import noted, way_out
    keep = own(social) if getattr(social, "home", None) else set()
    return noted(social, way_out(obs, GROUND_CH - {WATER, ITEMS}, keep, STEP, tool_for, CLEARABLE, DOOR_CH, social))


def built(obs, social):
    """The home's next step as a tool call, or None (rl/build.py), on bare ground (no water, no pile)."""
    from .build import next_step
    return next_step(obs, social, ground_ch=GROUND_CH - {WATER, ITEMS}, tool_for=tool_for, dirs=STEP)


LEVEL = {height_char(lv): lv for lv in range(LOW, HIGH + 1)}     # (a height char of the grid: the game's height_char, read back)


def dz_of(obs, e) -> int:
    """How far above me `e` stands, in layers: the game says it (nexel-worlds#619); else where its tile's block stands
    (the view's `stands`: world.stands over the land sent, where it differs from the heights: a block left up over a
    tunnel, #250); else the heights' char at its tile less my own height. Once `stands` is sent it is read for every
    tile: right for a block (a bed), where the game reaches it; not for an empty tile, which the game reaches at its
    ground nearest you (bodies.ground_near), so a tile with nothing on it is no question for it (#278)."""
    if e.get("dz") is not None:
        return e["dz"]
    hs = obs.get("stands") or obs.get("heights")
    dx, dy = round(e["dx"]), round(e["dy"])
    if not hs or abs(dx) > VIEW_R or abs(dy) > VIEW_R:
        return 0
    me = obs.get("self", {}).get("z")
    return LEVEL.get(hs[VIEW_R + dy][VIEW_R + dx], 0) - (LEVEL.get(hs[VIEW_R][VIEW_R], 0) if me is None else me)


def reached(obs, e, kind, *how) -> bool:
    """The block on `e`'s tile reached as the game reaches it (bodies.target): within my `kind` reach with the height,
    and not behind the land from here (the view's `behind`: bodies.land_between, #250)."""
    return within(obs, e, kind, *how) and [round(e["dx"]), round(e["dy"])] not in obs.get("behind", ())


def to_person(obs, p) -> dict:
    """move_to where the person stands: their tile, and their height when the game says it (a level apart, beside
    them on the map, a walk to the tile alone goes nowhere: the path finder takes any height there)."""
    me = obs["self"]
    out = {"x": me["x"] + p["dx"], "y": me["y"] + p["dy"]}
    if p.get("dz") and me.get("z") is not None:
        out["z"] = me["z"] + p["dz"]
    return out


def within(obs, e, kind, *how) -> bool:
    """`e` within my `kind` reach as the game counts it: the crow's distance with the height (bodies.in_reach)."""
    return in_reach(e["dx"], e["dy"], dz_of(obs, e), reach_of(kind, *how))


_TOOL_OF = {chars.ch(b.name): b.tool or b.needs_tool for b in BLOCKS if b.tool or b.needs_tool}
_NEEDS = {chars.ch(b.name): b.needs_tool for b in BLOCKS if b.needs_tool}


def tool_for(obs, d=None) -> str | None:
    """The tool from the pack a dig wants, as a player swings the right one: the block in front's own (the game's
    block table: an axe for wood, a pickaxe for stone); the land itself (dug down, or in front at a height), a pickaxe."""
    want = _TOOL_OF.get(_front(obs, d)[0]) if d else "pickaxe"
    return held_tool(obs["self"].get("inventory", {}), want)


def _dug_in_vain(obs, d, social, w) -> bool:
    """Was a climb's dig ahead (beside it at head height) refused there REFUSED times with the tool it would take now?
    In a cave it is sent blind: into air, the game reads it as tilling (need_tool) while the jump alone climbs, #312."""
    me = obs["self"]
    if social is None or me.get("x") is None:
        return False
    from .social import refused
    fx, fy, fz = me["x"] + STEP[d][0], me["y"] + STEP[d][1], int(me.get("z", 0)) + 2
    e = getattr(social, "refused", {}).get((fx, fy, fz), {})
    return refused(social, fx, fy, fz, 1, stand=(me["x"], me["y"]), items=("dig",)) and e.get("with") == w


def _under_built(obs, d, h) -> bool:
    """The game digs no built cell under another (storeys.py "take the block on top of it first"): is the cell at
    height h in front one, as the game shows it - its ground column built from `built` up (observe's built layer,
    nexel-worlds#622) and solid over h (its top, heights)."""
    b, hs = obs.get("built"), obs.get("heights")
    if not b or not hs:
        return False
    dx, dy = STEP[d]
    lo = b[VIEW_R + dy][VIEW_R + dx]
    return lo != "-" and lo in LEVEL and LEVEL[lo] <= h < LEVEL.get(hs[VIEW_R + dy][VIEW_R + dx], h)


def _front(obs, d):
    """(the char in front, its height over mine, on a hill's rim: a lower tile beside it)"""
    dx, dy = STEP[d]
    ch = obs["grid"][VIEW_R + dy][VIEW_R + dx]
    hs = obs.get("heights")
    if not hs:
        return ch, 0, False
    lv = lambda x, y: LEVEL.get(hs[y][x], 0)          # noqa: E731
    fx, fy = VIEW_R + dx, VIEW_R + dy
    rim = any(lv(fx + i, fy + j) < lv(fx, fy) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)
    return ch, lv(fx, fy) - lv(VIEW_R, VIEW_R), rim


def legal(obs: dict, facing: str = "S", social=None, goal=None) -> np.ndarray:
    """Which actions the game would not refuse outright, from what the observation shows: what you carry, a station
    or a bed within reach, a being in reach (height counted), what is in front (a block to dig, bare ground only a
    hoe tills and only a pickaxe cuts into, a hill's rim where nothing is built, a tile already taken), a full belly."""
    me = obs["self"]
    inv = me.get("inventory", {})
    m = np.ones(N_ACTIONS, bool)
    worn = set((me.get("wearing") or {}).values())
    fronts = {d: _front(obs, d) for d in DIRS}
    fch, frel, frim = fronts.get(facing, fronts["S"])
    weapon = max((w for w in WEAPONS if inv.get(w)), key=lambda w: WEAPONS[w], default=None)
    from .build import own
    from .social import refused
    mine, at = own(social) if social is not None else set(), (me.get("x"), me.get("y"))
    for i, (kind, d, arg) in enumerate(ACTIONS):
        if kind in ("dig", "dig_at", "dig_down") and mine:     # (an unconditional guard on its own laid home, sim and live:
            dx, dy = STEP[d or facing] if kind != "dig_down" else (0, 0)      # trial 5 dug its site 463 times; to be an
            if at[0] is not None and (at[0] + dx, at[1] + dy) in mine:     # observation and a reward when retrained)
                m[i] = False
                continue
        ch, rel, rim = fronts[d] if d else (fch, frel, frim)
        if kind in ("step", "jump"):      # (on the level or down; up where the game's own landing says, nexel-worlds#630:
            ups = me.get(f"{kind}_up")    #  a stair, a ladder, a step with room, a notch cut - the heights show the top)
            if ups is None:               # (an older server: the heights' reading, #208)
                ups = [d] if kind == "jump" and rel == 1 and not me.get("over_head") else []
            m[i] = (rel <= 0 and ch not in SOLID_CH) or d in ups or (kind == "step" and d in (me.get("step_in") or ()) and ch not in SOLID_CH)
            #   (step_in: in at its height, as the game lands it - an overhang's top shows, #331)
        elif kind == "dig_at":            # (on the level, the game reads it as tilling and refuses)
            m[i] = rel >= arg and not _under_built(obs, d, me.get("z", 0) + arg)
        elif kind == "climb":             # (a wall one layer or more over its feet; its dig at head height: refused under a block it put)
            m[i] = rel >= 1 and ch not in SOLID_CH and d not in (me.get("step_in") or ()) and not _under_built(obs, d, me.get("z", 0) + 2) and not (
                at[0] is not None and getattr(social, "capped", lambda *c: False)(at[0] + STEP[d][0], at[1] + STEP[d][1], me.get("z", 0) + 2))
            #   (what is seen, nexel-worlds#622, and what it laid itself: a wall of an earlier session was climbed 416 times)
            over = (at[0], at[1], me.get("z", 0) + 2)
            m[i] = m[i] and not (me.get("over_head") and social is not None and (      # (its dig up would take a block of
                over in getattr(social, "built", ()) or (*over, "block") in getattr(social, "up_laid", ())))   # its own roof:
            #   what it laid, as the home guard above - #198 review)
            if m[i] and me.get("over_head") and social is not None and at[0] is not None:     # (its dig up the game refused
                from .site import let_go                                                      # TRIES times from here: no climb
                m[i] = (at[0], at[1]) not in let_go(social, me)                                # starts with it - #257)
            if m[i] and social is not None and at[0] is not None:    # (its jump there only hopped REFUSED times from this
                from .social import hopped, shut                      # height: the climb goes nowhere - under an overhang the
                ahead = (at[0] + STEP[d][0], at[1] + STEP[d][1], me.get("z"))     # heights show its top, #330; or blocked, #299)
                m[i] = not (hopped(social, *ahead) or shut(social, *ahead))
        elif kind == "dig":
            bare = ch in GROUND_CH
            if (arg and not held_tool(inv, arg)) or ch == "P":         # (someone on it, "P": tilling under them, refused)
                m[i] = False
            elif bare:                    # (no block there: a hoe tills it on the level, a pickaxe cuts into land)
                m[i] = (arg == "hoe" and rel == 0) or (arg == "pickaxe" and rel != 0
                                                        and not _under_built(obs, d or facing, me.get("z", 0) + 2))
                #   (the game's dig takes the cell at head height first: under a built one, refused - #207 review)
            else:
                m[i] = arg != "hoe" and _NEEDS.get(ch, arg) == arg      # (ore: a pickaxe in hand, the game's needs_tool)
        elif kind == "attack":
            ents = obs.get("entities", [])
            e = (social.hitter(obs) if social else None) if arg == "back" else (ents[arg or 0] if len(ents) > (arg or 0) else None)
            if e is not None and not CREATURES.get(e.get("kind"), {}).get("untouchable"):
                m[i] = within(obs, e, "melee", weapon, e.get("kind"))   # (the server's own rule)
            else:
                m[i] = False
        elif kind == "pick_up":
            m[i] = any(it["dx"] == 0 and it["dy"] == 0 for it in obs.get("items", []))
        elif kind == "ring":                  # (retired: build lays a room one can live in; ring's 8 walls round the
            m[i] = False                      # player closed a 1-tile box, the cheap room r64 kept building instead)
        elif kind == "place":
            m[i] = bool(inv.get(arg)) and not frim and (fch in GROUND_CH or BLOCK_NAME.get(fch) == "flower")
            if m[i] and social is not None and at[0] is not None:        # (not where the game refused this very thing, REFUSED
                m[i] = not refused(social, at[0] + STEP[facing][0], at[1] + STEP[facing][1], None, 0, items=(arg,))   # times: a
                #   bench on water, 284 times - seed 2004)
            if arg in ("stairs", "ladder"):
                m[i] = bool(inv.get(arg)) and frel >= 2
        elif kind == "eat":
            m[i] = bool(inv.get(arg)) and me.get("hunger", 0) < FOOD_MAX
        elif kind == "craft":
            r = RECIPES.get(vocab.now(arg))       # (a learned action the game no longer has: never legal, rl/vocab.py)
            m[i] = r is not None and not short(r, inv) and (not r.station or r.station in (me.get("stations") or ()))
        elif kind == "water":                                   # (filled at water, or poured on a crop: its two uses)
            m[i] = bool(inv.get("watering_can")) and (fch == WATER or BLOCK_NAME.get(fch) in ("sprout", "crop"))
        elif kind == "sleep":
            m[i] = bed.does(obs)          # (a bed in reach, and a sleep there does something)
        elif kind == "feed":
            m[i] = bool(_near(obs, FARM)) and any(inv.get(f) for f in FEED)
        elif kind == "milk":
            m[i] = bool(held.cows(obs, social))
        elif kind == "wear":
            m[i] = any(inv.get(w) and w not in worn for w in WEAR)
        elif kind == "say":
            m[i] = bool(_people(obs, VIEW_R)) and (social is None or social.can_talk(obs["tick"]))
        elif kind == "ask":
            m[i] = bool(_people(obs, VIEW_R)) and wanted(obs, goal) is not None and (social is None or social.can_talk(obs["tick"]))
        elif kind == "give":
            m[i] = any(handed(obs, goal, social, e.get("name")) and within(obs, e, "give") for e in _people(obs, VIEW_R))
        elif kind == "approach":
            p = person(obs, goal)
            m[i] = p is not None and (max(abs(p["dx"]), abs(p["dy"])) > 1 or not within(obs, p, "use"))   # (a level apart: not beside)
        elif kind == "pursue":
            m[i] = pursued(obs, goal, social) is not None
        elif kind == "build":
            m[i] = built(obs, social) is not None
    return m
