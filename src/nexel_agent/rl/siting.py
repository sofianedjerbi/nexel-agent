"""Where to live is the planner's (#150 item 5): the places in view a build stands on (rl/site.py site: flat, open,
dry) are told to it, nearest first, with what is to clear there; it chooses one with "site" in its build or home goal.
A home far off, or its site dug into before anything was laid, is told to it too: go home, or build anew ("new_home").
Without a planner (the sim's training and its tests), social.site is "nearest": the harness's stand-in for the choice,
as its scenarios stand in for home or store."""

import time
from .facts import compass, people
from .site import site


def plan_of(social):
    from .build import plan_of as p                         # (build imports this module)
    return p(social)


SHOWN = 4                     # places told, the nearest: enough to choose from, few enough to read


def choose(obs, social, ground_ch, plan, clearable):
    """The home's spot (x, y): the place the planner chose, or the nearest with no planner; None when it is to choose
    (the places kept and told) or when none stands in view (the caller looks further)."""
    pick = getattr(social, "site", "nearest")
    if pick == "nearest":                                    # (no planner: the nearest, as site() always chose)
        return site(obs, ground_ch, plan, clearable)
    valid = {p for _, p, _ in site(obs, ground_ch, plan, clearable, every=True)}
    told = getattr(social, "site_options", None) or []
    ok = [(x, y, n) for x, y, n in told if (x, y) in valid or not seen(obs, plan, x, y)]   # (still free, or unseen)
    if isinstance(pick, int) and told and getattr(social, "site_told", False):   # (a list it was shown, only)
        social.site = None                                   # (a number counts once, against the list it was told)
        if 1 <= pick <= len(told) and told[pick - 1] in ok:
            social.site_options, social.site_wait = None, None
            return tuple(told[pick - 1][:2])
        social.site_wait = f"no place {pick} free: choose 1 to {len(told)}" if pick > len(told) else "that place is no longer free"
    if not told or len(ok) < len(told):                      # (told once, kept while it thinks: a place gone, told anew)
        social.site_options, social.site_told = distinct(site(obs, ground_ch, plan, clearable, every=True), plan) or None, False
    social.site = None                                       # (a pick counts only against a list it was told)
    if not social.site_options or not str(getattr(social, "site_wait", "") or "").startswith(("no place", "that place")):
        social.site_wait = "choose" if social.site_options else None     # (none left: it looks further, untold)
    return None


def seen(obs, plan, x, y) -> bool:
    """Is the place where site() judges places: its box from VIEW_R - 1 west and north of it to VIEW_R - 2 east and
    south (rl/site.py site's window, its rim's tiles in view); a build wider than the view, its first floor tile in
    view (judged on what of it is in view)?"""
    from .chars import VIEW_R
    me, (x0, y0, x1, y1) = obs["self"], plan.box()
    if plan.wide():
        sx, sy = plan.ground[0]
        return abs(x + sx - me["x"]) <= VIEW_R - 1 and abs(y + sy - me["y"]) <= VIEW_R - 1
    return -VIEW_R + 1 <= x + x0 - me["x"] <= x + x1 - me["x"] <= VIEW_R - 2 \
        and -VIEW_R + 1 <= y + y0 - me["y"] <= y + y1 - me["y"] <= VIEW_R - 2


def distinct(places, plan) -> list:
    """Up to SHOWN places whose footprints do not overlap, nearest first: (x, y, to clear) - places to choose
    between, not four steps of one."""
    out, taken = [], set()
    for _, (x, y), n in places:
        foot = {(x + dx, y + dy) for dx, dy in plan.clear}
        if not foot & taken:
            out.append((x, y, n))
            taken |= foot
        if len(out) == SHOWN:
            break
    return out


def left(social, why: str, again):
    """A home far off or dug into before anything was laid: given up and sited anew with no planner; else kept, the
    planner told (it goes home, or builds anew)."""
    if getattr(social, "site", "nearest") == "nearest":
        social.home = None
        return again()
    social.site_wait = why
    return None


def why(social) -> str | None:
    """How a build waiting on the planner ends, told: where to build, or its home far off or dug into."""
    w = getattr(social, "site_wait", None)
    return {"choose": "choose where to build: the places are in your facts", "far": "your home is far off",
            "dug": "your home's site was dug into before anything was laid"}.get(w, w)


def told(obs, social) -> str | None:
    """The facts line while it is to choose, or what it is told of its home far off or dug into."""
    why = getattr(social, "site_wait", None)
    if why and why not in ("far", "dug") and getattr(social, "site_options", None):
        me, (sx, sy) = obs["self"], plan_of(social).ground[0]      # (measured to its first floor tile, as ranked)
        places = "; ".join(f"place {k} ({compass(x + sx - me['x'], y + sy - me['y'])}" + (f", {n} to clear" if n else "")
                           + f"; {near(obs, x + sx, y + sy, social)})"
                           for k, (x, y, n) in enumerate(social.site_options, 1))   # (not '1. 9 tiles E': the planner
        #                                                       took the distance for the number, site 9 of 1, seven times: #222)
        head = "" if why == "choose" else why[0].upper() + why[1:] + ". "
        social.site_told = True                              # (shown: a number now counts against it)
        return (f"{head}Places to build: {places}; to build, your goal build (or home) with \"site\": the place's number, "
                f"1 to {len(social.site_options)}.")
    if why in ("far", "dug"):
        return ("Your home is far off" if why == "far" else "Your home's site was dug into before anything was laid") \
            + ": go home (goal home), or build a new home here (goal build with \"new_home\": true)."
    return None


def near(obs, X, Y, social=None) -> str:
    """What a place has near it, in view: the nearest that gives wood, stone, and water (the game's own drops:
    pursue.DROPS; water as the grid draws it), the nearest person, and the nearest door or bed laid that is not its own
    home's (someone's home) - each as far from (X, Y) as it lies: #166, facts to choose a place by."""
    from .bed import BED_CH
    from .build import DOOR_CH, own
    from .chars import VIEW_R
    from .pursue import DROPS
    from .site import LIQUID_CH
    me, rows, mine = obs["self"], obs.get("grid") or [], own(social) if social is not None else set()
    found = {}

    def seen(what, dx, dy):
        if what not in found or dx * dx + dy * dy < found[what][0] ** 2 + found[what][1] ** 2:
            found[what] = (dx, dy)
    for gy, row in enumerate(rows):
        for gx, ch in enumerate(row):
            dx, dy = me["x"] + gx - VIEW_R - X, me["y"] + gy - VIEW_R - Y
            for what, chs in (("wood", DROPS["wood"]), ("stone", DROPS["stone"]), ("water", LIQUID_CH),
                              ("a door or bed", DOOR_CH | BED_CH)):
                if ch in chs and not (what == "a door or bed" and (X + dx, Y + dy) in mine):
                    seen(what, dx, dy)
    who = min(people(obs), key=lambda b: (me["x"] + b["dx"] - X) ** 2 + (me["y"] + b["dy"] - Y) ** 2, default=None)
    person = f"{who.get('name') or 'someone'} {compass(me['x'] + who['dx'] - X, me['y'] + who['dy'] - Y)}" if who else "no one in view"
    return ", ".join([f"{what} {compass(*found[what])}" if what in found else f"no {what} in view"
                      for what in ("wood", "stone", "water")] + [person]
                     + [f"a door or bed {compass(*found['a door or bed'])}" if "a door or bed" in found else "no door or bed in view"])


def silent_home(mind, social):
    """A session with no model (--home, #339): the goal a model would set, through the mind's own apply, and again each
    time the build ended and the mind is due to think (the planner's turn: it chooses build once more, #299)."""
    mind.salient, mind.last = False, time.monotonic()
    mind.apply({"goal": "build"})
    social.site = "nearest"                      # (the place no planner chose: the harness's stand-in)
