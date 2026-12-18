"""What the game said is not ready yet, per target (a cow milked lately: not_ready), until the tick it gave (the
refusal's ready_at): social.not_ready, filled by SocialMemory.achieved, read by the mask (rl/actions.py)."""

from nexel_worlds.tiles import REACH


def ready(social, tool: str, target, tick: int) -> bool:
    """Is `tool` on this target not held by a not_ready refusal: none, or the tick it gave has come? A game that gave
    no tick: held, never a guessed time."""
    if social is None or (tool, target) not in getattr(social, "not_ready", {}):
        return True
    at = social.not_ready[(tool, target)]
    return at is not None and tick >= at


def cows(obs: dict, social) -> list:
    """The cows in reach (the game's use reach) that no refused milk holds: the ones a milk is offered for."""
    return [e for e in obs.get("entities", []) if e.get("kind") == "cow" and max(abs(e["dx"]), abs(e["dy"])) <= REACH["use"]
            and ready(social, "milk", e.get("id"), obs.get("tick", 0))]
