"""Where to live is the planner's (#150 item 5): the places in view a build stands on (rl/site.py site: flat, open,
dry) are told to it, nearest first, with what is to clear there; it chooses one with "site" in its build or home goal.
A home far off, or its site dug into before anything was laid, is told to it too: go home, or build anew ("new_home").
Without a planner (the sim's training and its tests), social.site is "nearest": the harness's stand-in for the choice,
as its scenarios stand in for home or store."""

from .facts import compass
from .site import site

SHOWN = 4                     # places told, the nearest: enough to choose from, few enough to read


def choose(obs, social, ground_ch, plan, clearable):
    """The home's spot (x, y): the place the planner chose, or the nearest with no planner; None when it is to choose
    (the places kept and told) or when none stands in view (the caller looks further)."""
    places = site(obs, ground_ch, plan, clearable, every=True)[:SHOWN]
    pick, told = getattr(social, "site", "nearest"), getattr(social, "site_options", None) or []
    if pick == "nearest":
        return places[0][1] if places else None
    if isinstance(pick, int) and 1 <= pick <= len(told):
        social.site_options, social.site_wait = None, None
        return tuple(told[pick - 1][:2])
    me = obs["self"]
    social.site_options = [(x, y, n) for _, (x, y), n in places] or None
    social.site_wait = "choose" if places else None
    social.site_where = (me["x"], me["y"])
    return None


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
    return {"choose": "choose where to build: the places are in your facts", "far": "your home is far off",
            "dug": "your home's site was dug into before anything was laid"}.get(getattr(social, "site_wait", None))


def told(obs, social) -> str | None:
    """The facts line while it is to choose, or what it is told of its home far off or dug into."""
    why = getattr(social, "site_wait", None)
    if why == "choose" and getattr(social, "site_options", None):
        me = obs["self"]
        places = "; ".join(f"{k}. {compass(x - me['x'], y - me['y'])}" + (f", {n} to clear" if n else "")
                           for k, (x, y, n) in enumerate(social.site_options, 1))
        return f"Places to build in view: {places}; choose one: your goal build (or home) with \"site\": its number."
    if why in ("far", "dug"):
        return ("Your home is far off" if why == "far" else "Your home's site was dug into before anything was laid") \
            + ": go home (goal home), or build a new home here (goal build with \"new_home\": true)."
    return None
