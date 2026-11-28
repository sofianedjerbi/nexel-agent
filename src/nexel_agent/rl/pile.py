"""Its things, gone back for (#135, wave 1): killed, a player drops all it carried where it fell, and goes back for
it (the game keeps a pile on the ground for good). Where it fell is where it stood before its deaths went up (the
game's death event is told relative to that spot, so it reads 0, 0 once it wakes elsewhere): kept in social.pile,
till the pile is taken up or seen gone. The build verb goes for it first (rl/build.py): what it lost is mostly what
its home takes, and the planner sends the body there with "home" (told where its things lie: rl/mind.py facts)."""

import math

from .site import _at

WALK = 60                     # a pile this near is walked to at once (the game's move_to finds a way up to 64)
LOST = 240                    # one further off is let go (rl/build.py FAR: a home given up as far)


def seen(social, obs):
    """Each look: where it stands, and, its deaths gone up since the last, the pile where it stood."""
    me = obs["self"]
    deaths, at = me.get("deaths", 0), (me["x"], me["y"])
    if getattr(social, "deaths", None) is not None and deaths > social.deaths and getattr(social, "at", None):
        social.pile = social.at
    social.deaths, social.at = deaths, at


def to_pile(obs, social, toward, ground_ch, blocked=()):
    """The next tool call to take its pile back up: walk there, then pick it up; None with no pile, or once it is
    taken up or seen gone."""
    pile = getattr(social, "pile", None)
    if pile is None:
        return None
    me = obs["self"]
    dx, dy = pile[0] - me["x"], pile[1] - me["y"]
    if tuple(pile) in blocked or math.hypot(dx, dy) > LOST:
        social.pile = None                           # (no way to it - fallen into a hollow, seed 704 - or too far: let go)
        return None
    if _at(obs, "grid", *pile) is not None:          # (in view: the game's piles there read)
        if not any(p["dx"] == dx and p["dy"] == dy and p.get("items") for p in obs.get("items") or []):
            social.pile = None                       # (taken up: by it, by the magnet, or by someone else)
            return None
        if (dx, dy) == (0, 0):
            return "pick_up", {}
    if math.hypot(dx, dy) <= WALK:
        return "move_to", {"x": pile[0], "y": pile[1]}
    return toward(obs, dx, dy, ground_ch, blocked)



def told(obs, social) -> str | None:
    """The facts line: where its things lie, while they do (the planner's call to go back: "home" or "build")."""
    pile = getattr(social, "pile", None)
    if pile is None:
        return None
    from .facts import compass
    me = obs["self"]
    return (f"Your things lie where you fell, {compass(pile[0] - me['x'], pile[1] - me['y'])}: "
            "the body takes them back up first when it goes home or builds.")
