"""What the game refused, kept as the planner is told it (`social.refused`, `social.no_path`): a place, a dig, a step or
a jump it answered with an error, counted per cell, per item and per stand, so the body stops asking what is refused
REFUSED times (#144, #218, #263, #268, #275, #281, #299). Split from rl/social.py (#290): the bodies of SocialMemory
(`achieved` calls `note` with what a tool call came back with), and the readers of what is kept (`refused`, `shut`,
`hopped`, `reach_again`, `try_again`)."""

from .actions import STEP

REFUSED = 3                   # a cell refused this often since the build last grew or the planner last chose it:
#                               the build verb lays the others (a loop bound: what to do about it is the planner's)


def note(social, tool: str, args: dict, ok: bool, tick: int, why, code, stand, cell):
    """Keep what an action came back with, where the game refused it or went there: each in its own place, in the order
    the game's answers are read."""
    _out_of_reach(social, tool, args, ok, tick, why, code, stand)
    _dig_refused(social, tool, args, ok, tick, why, code, stand)
    _step_or_hop(social, tool, args, ok, tick, why, code, stand, cell)
    _no_way(social, tool, args, ok, code)
    _place_refused(social, tool, args, ok, tick, why, code, stand)


def _out_of_reach(social, tool, args, ok, tick, why, code, stand):
    up = tool == "dig" and args.get("dir") == "up" and stand and why and code != "interrupted"           # (a dig up under a block over its head: the tile it stands on)
    reach = (tuple(stand) if up else (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1]) if tool == "dig" and args.get("dir") in STEP and "x" not in args and stand
             else (args["x"], args["y"]) if tool in ("take", "store") and "x" in args else None)
    if reach and not ok and (code == "out_of_range" or up) and stand:   # (a dig, a take or a store the game says is out of reach - a tree
        k, rf = (*reach, "reach"), social.__dict__.setdefault("refused", {})   # or a furnace 'behind the land', seen from a cave
        old = rf.get(k, {})                                                  # or a ledge: counted per stand, as a place is, for
        stands = {**old.get("stands", {}), tuple(stand): old.get("stands", {}).get(tuple(stand), 0) + 1}   # site.let_go (TRIES)
        rf[k] = {"item": "dig up" if up else tool, "with": args.get("with"), "n": old.get("n", 0) + 1, "why": str(why)[:80], "at": tick, "stands": stands}   # and told by
        #   site.reach_told - seed 2000 asked a dig 3400 times, seed 2005 a take 3800)


def _dig_refused(social, tool, args, ok, tick, why, code, stand):
    dug = (args["x"], args["y"], args["z"]) if {"x", "y", "z"} <= args.keys() else (          # (a dig by a direction at a
        (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1], args["z"]) if stand and "z" in args and args.get("dir") in STEP else None)   # height: that cell)
    if tool == "dig" and not ok and why and code in ("cannot_dig", "out_of_range", "need_tool", "occupied") and dug and (stand or code == "cannot_dig"):   # (a cell the game will not
        k, rf = dug, social.__dict__.setdefault("refused", {})            # dig - an ore under the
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


def _step_or_hop(social, tool, args, ok, tick, why, code, stand, cell):
    if tool == "jump" and stand and args.get("dir") in STEP and code == "hopped":   # (a jump that only hopped: no step ahead - level
        k, rf = (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1], "hop"), social.__dict__.setdefault("refused", {})
        rf[k] = {"item": "jump", "n": rf.get(k, {}).get("n", 0) + 1, "tries": rf.get(k, {}).get("tries", 0) + 1,   # ground, water
                 "why": "a hop on the spot", "at": tick, "z": social.__dict__.get("seen_z")}                          # or air: read by mine.out
    elif tool in ("step", "jump") and stand and args.get("dir") in STEP and code == "blocked":   # (a step or jump the game says a
        k, rf = (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1], "blocked"), social.__dict__.setdefault("refused", {})
        rf[k] = {"item": tool, "n": rf.get(k, {}).get("n", 0) + 1, "tries": rf.get(k, {}).get("tries", 0) + 1,   # tree or rock
                 "why": str(why)[:80], "at": tick, "code": code, "z": social.__dict__.get("seen_z")}   # is in the way: 3159 jumps at one tree, seed 2008; a way
        #   shut at one height is not at another (a bench on the land, a tunnel nine layers down)
    elif tool in ("step", "jump") and ok and stand and args.get("dir") in STEP:     # (it went: the way is open)
        for w in ("blocked", "hop"):
            social.__dict__.setdefault("refused", {}).pop((stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1], w), None)
    elif tool == "dig" and ok and cell:                                             # (a cell dug: the way through it is open)
        rf = social.__dict__.setdefault("refused", {})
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


def _no_way(social, tool, args, ok, code):
    if tool == "move_to" and "x" in args and code == "no_path":    # (a walk the game finds no way for, from wherever the body
        tx, ty = args["x"], args["y"]                              # stood: counted by where it goes, not by the tile it was
        np = social.__dict__.setdefault("no_path", {})               # sent from - each try of a build moved it a tile and the
        np[(tx, ty)] = np.get((tx, ty), 0) + 1                     # per-stand count never filled: 25 walks to (-6,23), #299)
        if np[(tx, ty)] >= REFUSED:
            social.__dict__.setdefault("no_way", set()).add((tx, ty))   # (held as a way found shut: site.no_way, the builder looks past)
    elif tool == "move_to" and ok and "x" in args:
        social.__dict__.setdefault("no_path", {}).pop((args["x"], args["y"]), None)    # (it went: the way is open)


def _place_refused(social, tool, args, ok, tick, why, code, stand):
    at = (args["x"], args["y"]) if "x" in args else (stand[0] + STEP[args["dir"]][0], stand[1] + STEP[args["dir"]][1]) \
        if tool == "place" and stand and args.get("dir") in STEP else None    # (a bench put by a direction: the cell beside it)
    if tool == "place" and at:                          # (what the game refused where, and why, in its words: the
        k, rf = (*at, args.get("z")), social.__dict__.setdefault("refused", {})   # planner is told;
        if ok:                                          # laid since: refused no more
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
