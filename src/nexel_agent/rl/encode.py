"""What a learning player sees: the agent API's observation dict made into arrays (the actions: rl/actions.py).

Both the training env (sim in-process) and the live body (its own view from the stream: rl/stream.py) go through here, so the policy
sees the same thing in both. Only numpy (it runs in the game's Python, which has no torch or gymnasium)."""

import math

import numpy as np

from nexel_worlds.sim.constants import DAY_TICKS
from .chars import VIEW_R
from nexel_worlds.sim.entities import CREATURES
from nexel_worlds.tiles import BLOCKS, FOOD, RECIPES
from .actions import ACTIONS, DIRS, LEVEL, N_ACTIONS, action_name, legal, person, to_command  # noqa: F401 (one place to import from)
from . import vocab
from .bed import BED, BED_CH
from .goals import KINDS as GOAL_KINDS
from . import chars

SIDE = 2 * VIEW_R + 1
CHARS = vocab.CHARS                                             # (the body's own, frozen: rl/vocab.py)
CHAR_ID = {ch: i + 1 for i, ch in enumerate(CHARS)}           # 0: a character the legend does not know
N_CHARS = len(CHARS) + 1


def _items():
    items = {"dirt", "stone_block"} | set(FOOD)
    for r in RECIPES.values():
        items |= set(r.inputs) | set(r.output)
    for b in BLOCKS:
        items |= set(b.drops)
    for c in CREATURES.values():
        items |= {d[0] for d in c["drops"]}
    return tuple(sorted(items))


PACK = _items()                      # every thing a pack can hold, in the game now: what is made, dug, picked, dropped
ITEMS = vocab.ITEMS                  # those the body has a slot for (rl/vocab.py)
ITEM_ID = {name: i for i, k in enumerate(ITEMS) for name in {k, vocab.now(k)}}     # (a goal names it as the game does now)
KINDS = vocab.KINDS                  # (tuple(CREATURES) + ("agent",) when it was learned: rl/vocab.py)
N_NEAR = 3
BODY = 16
SOCIAL_FLAGS = 3                     # spoken to just now, asked for something I carry, given something (rl/social.py)
ACTIONS_V1 = 179                     # the actions an r12 policy knew: their last-action slots stay where they were
GOAL = len(GOAL_KINDS) + len(ITEMS) + 4      # the goal: kind, item, the person (dx, dy, hp, in view) (rl/goals.py)
# (each part that came later is appended, so an older policy grows into a newer one: rl/train.py init_from)
PEOPLE = 2 * N_NEAR                  # per nearest being: hit me lately, I hit it lately (rl/social.py)
ACTIONS_V2 = 181                     # the actions an r13-r15 policy knew (their slots before the goal)
ACTIONS_V3 = 185                     # the actions an r28-r36 policy knew (their slots before the done bits)
V3 = (BODY + len(ITEMS) + N_NEAR * (3 + len(KINDS)) + ACTIONS_V1 + SOCIAL_FLAGS + (ACTIONS_V2 - ACTIONS_V1) + GOAL + PEOPLE
      + (ACTIONS_V3 - ACTIONS_V2))
DONE_ID = {vocab.now(a): i for i, a in enumerate(vocab.KNOWN)}        # done already, this life: what its own acts tell it (rl/achieve.py)
ACTIONS_V4 = 200                     # the actions an r57 policy knew (their slots before the pack's second block)
V4 = V3 + len(vocab.KNOWN) + (ACTIONS_V4 - ACTIONS_V3)
ITEMS_V2 = vocab.ITEMS_V2            # the pack's items that came after ITEMS (rl/vocab.py): their own block, at V4
ACTIONS_V5 = 240                     # the actions the r73 policy knew (models/rook.npz: their slots before the who-began block)
V5 = V4 + len(ITEMS_V2) + (ACTIONS_V5 - ACTIONS_V4)
BEGAN = N_NEAR                       # per nearest being: they struck the first blow of the incident on (rl/social.py, #298)
ACTIONS_V6 = 244                     # the actions r78 knew (the looks, #362: their slots before the shut ways)
V6 = V5 + BEGAN + (ACTIONS_V6 - ACTIONS_V5)
SHUT = 4                             # per look's way (N, E, S, W): shut for the search asking one (rl/project.py shut_ways)
VEC = V6 + SHUT + (N_ACTIONS - ACTIONS_V6)

_GRID_LUT = np.zeros(128, np.uint8)
for _ch, _i in CHAR_ID.items():
    _GRID_LUT[ord(_ch)] = _i
for _ch in BED_CH - set(CHARS):          # (a bed set down another way, its own char: the bed it learned, "B")
    _GRID_LUT[ord(_ch)] = CHAR_ID[next(chars.ch(b.name) for b in BLOCKS if b.name == BED)]
_LEVEL_LUT = np.zeros(128, np.float32)
for _ch, _v in LEVEL.items():
    _LEVEL_LUT[ord(_ch)] = _v


def encode(obs: dict, facing: str = "S", last_action: int = 0, last_ok: float = 0.0, hurt: float = 0.0, social=(0, 0, 0),
           goal=None, people=None, done=(), began=None, shut=None) -> dict:
    """grid: (21, 21) char ids; height: (21, 21) the land's height minus yours, in layers / 4, clipped to [-1, 1];
    vec: body, clock, last action and how it went, pack counts (log), the three nearest beings."""
    rows = obs["grid"]
    raw = np.frombuffer("".join(rows).encode("ascii", "replace"), np.uint8).reshape(SIDE, SIDE) & 127
    grid = _GRID_LUT[raw]
    me = obs["self"]
    if obs.get("heights"):
        hr = np.frombuffer("".join(obs["heights"]).encode("ascii", "replace"), np.uint8).reshape(SIDE, SIDE) & 127
        lv = _LEVEL_LUT[hr]
        height = np.clip((lv - lv[VIEW_R, VIEW_R]) / 4.0, -1, 1).astype(np.float32)
    else:
        height = np.zeros((SIDE, SIDE), np.float32)
    v = np.zeros(VEC, np.float32)
    tod = (obs["tick"] % DAY_TICKS) / DAY_TICKS
    inv = me.get("inventory", {})
    v[:BODY] = (me["hp"] / 20, me["hunger"] / 20, me.get("saturation", 0) / 20, math.sin(2 * math.pi * tod),
                math.cos(2 * math.pi * tod), float(tod >= 0.75), float(bool(me.get("swimming"))), float(bool(me.get("in_cave"))),
                float(bool(me.get("sheltered"))), float(me.get("action") is not None), last_ok, min(hurt / 4, 2.0),
                *(float(facing == d) for d in DIRS))
    o = BODY
    for j, it in enumerate(ITEMS):
        v[o + j] = math.log1p(inv.get(vocab.now(it), 0)) / 3     # (a slot reads its thing as the game names it now)
    o += len(ITEMS)
    for e in obs.get("entities", [])[:N_NEAR]:
        v[o:o + 3] = (e["dx"] / VIEW_R, e["dy"] / VIEW_R, e.get("hp", 0) / 12)
        k = e.get("kind")
        if k in KINDS:
            v[o + 3 + KINDS.index(k)] = 1
        o += 3 + len(KINDS)
    o = BODY + len(ITEMS) + N_NEAR * (3 + len(KINDS))
    late = ACTIONS_V3 - ACTIONS_V2
    v[o + last_action if last_action < ACTIONS_V1 else o + SOCIAL_FLAGS + last_action if last_action < ACTIONS_V2
      else V3 - late + last_action - ACTIONS_V2 if last_action < ACTIONS_V3
      else V3 + len(vocab.KNOWN) + last_action - ACTIONS_V3 if last_action < ACTIONS_V4
      else V4 + len(ITEMS_V2) + last_action - ACTIONS_V4 if last_action < ACTIONS_V5
      else V5 + BEGAN + last_action - ACTIONS_V5 if last_action < ACTIONS_V6 else V6 + SHUT + last_action - ACTIONS_V6] = 1
    for j, it in enumerate(ITEMS_V2):
        v[V4 + j] = math.log1p(inv.get(it, 0)) / 3
    v[o + ACTIONS_V1:o + ACTIONS_V1 + SOCIAL_FLAGS] = social
    if people is not None:
        v[V3 - late - PEOPLE:V3 - late] = people
    v[[V3 + DONE_ID[a] for a in done if a in DONE_ID]] = 1
    if began is not None:                 # (after every slot an r73 policy reads: it sees none of it, npolicy.py)
        v[V5:V5 + BEGAN] = began
    if shut is not None:                  # (after every slot r78 reads: it sees none of it)
        v[V6:V6 + SHUT] = shut
    g = V3 - late - PEOPLE - GOAL
    if goal is not None and goal.kind != "free":
        v[g + GOAL_KINDS.index(goal.kind)] = 1
        if goal.item in ITEM_ID:
            v[g + len(GOAL_KINDS) + ITEM_ID[goal.item]] = 1
        p = person(obs, goal)             # (in view, or where last seen: "seen" says which)
        if p is not None:
            v[g + GOAL - 4:g + GOAL] = (np.clip(p["dx"] / VIEW_R, -4, 4), np.clip(p["dy"] / VIEW_R, -4, 4), p.get("hp", 0) / 20, p["seen"])
    return {"grid": grid, "height": height, "vec": v}


def seen(obs: dict, body, goal) -> dict:
    """encode() as a body sees it: the training env's and the live one's (rl/core.py, rl/live.py: the same fields)."""
    from .project import shut_ways
    s = body.social
    return encode(obs, body.facing, body.last, body.last_ok, body.hurt, s.flags(obs), goal, s.people_flags(obs, N_NEAR),
                  body.ledger.done, s.began_flags(obs, N_NEAR), shut_ways(obs, s, goal))
