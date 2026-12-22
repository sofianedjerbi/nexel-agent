"""Its things, gone back for (#135, wave 1): killed, a player drops all it carried where it fell, and goes back for
it (the game keeps a pile on the ground for good). Where it fell is where it stood before its deaths went up (the
game's death event is told relative to that spot, so it reads 0, 0 once it wakes elsewhere): kept in social.pile,
till the pile is taken up or seen gone. The planner is told where it lies, how far and what it held, and goes back for
it with its goal "fetch" (the build verb walks there and picks it up, nothing else: rl/build.py) - or not: its call."""

import math

from .facts import Death, events
from .site import _at

WALK = 60                     # a pile this near is walked to at once (the game's move_to finds a way up to 64)
SHOWN = 15                    # the game's observation lists this many piles, the nearest (sim/observe.py)


def seen(social, obs):
    """Each look: where it stands, and, its deaths gone up since the last, the pile where it stood."""
    me = obs["self"]
    deaths, at = me.get("deaths", 0), (me["x"], me["y"])
    inv = {k: n for k, n in (me.get("inventory") or {}).items() if n}
    fell = next((ev.dropped for ev in events(obs) if isinstance(ev, Death) and ev.name == getattr(social, "me", None)
                 and ev.dropped), None)   # (what fell, as the game says it: worn armour, what it took up since its last look)
    if getattr(social, "deaths", None) is not None and deaths > social.deaths and getattr(social, "at", None) \
            and (fell or getattr(social, "carried", None)):  # (a death that dropped nothing leaves the old pile be)
        social.pile, social.pile_items, social.pile_end = social.at, dict(fell or social.carried), None
    elif getattr(social, "pile", None) is not None and gone(obs, social.pile):   # (each look: taken, by it or another)
        social.pile, social.pile_end = None, ended(social, inv)
    social.deaths, social.at, social.carried = deaths, at, inv


def gone(obs, pile) -> bool:
    """Its pile's tile in view and nothing lying there (the game's piles)."""
    me, listed = obs["self"], obs.get("items") or []
    dx, dy = pile[0] - me["x"], pile[1] - me["y"]
    if len(listed) >= SHOWN and math.hypot(dx, dy) >= max(math.hypot(p["dx"], p["dy"]) for p in listed):
        return False                                 # (the game lists the nearest SHOWN piles: past them, unknown)
    return _at(obs, "grid", *pile) is not None and not any(
        p["dx"] == dx and p["dy"] == dy and p.get("items") for p in listed)


def ended(social, inv) -> str:
    """How the pile went: back in its pack (all it dropped there again), or gone."""
    items = getattr(social, "pile_items", None) or {}
    return "you took your things back up" if items and all(inv.get(k, 0) >= n for k, n in items.items()) \
        else "your things are no longer where you fell"


def to_pile(obs, social, toward, ground_ch, blocked=()):
    """The next tool call to take its pile back up: walk there, then pick it up; None with no pile, or once it is
    taken up or seen gone."""
    pile = getattr(social, "pile", None)
    if pile is None:
        return None
    me = obs["self"]
    dx, dy = pile[0] - me["x"], pile[1] - me["y"]
    if tuple(pile) in blocked:                       # (no way to it from here - a hollow, seed 704: told; kept)
        return None
    if _at(obs, "grid", *pile) is not None:          # (in view: the game's piles there read)
        if gone(obs, pile):
            social.pile, social.pile_end = None, ended(social, obs["self"].get("inventory") or {})
            return None
        if (dx, dy) == (0, 0):
            return "pick_up", {}
    if math.hypot(dx, dy) <= WALK:
        return "move_to", {"x": pile[0], "y": pile[1]}
    return toward(obs, dx, dy, ground_ch, blocked)



def told(obs, social) -> str | None:
    """The facts line: where its things lie, while they do (the planner's call to go back: its goal fetch)."""
    pile = getattr(social, "pile", None)
    if pile is None:
        return None
    from .facts import compass
    from .facts import counted
    me, items = obs["self"], getattr(social, "pile_items", None)
    return (f"Your things lie where you fell, {compass(pile[0] - me['x'], pile[1] - me['y'])}"
            + (f": {counted(items)}" if items else "") + "; the goal fetch goes back for them.")
