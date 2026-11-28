"""Its chest at home (#135, wave 1): a player keeps what it gathered there, not all on its back (the showcase: killed,
Rook lost the 383 stone blocks it carried). Its home laid and its bed lain in, the build verb's last steps store what
the pack holds past a working stack (food kept); a build that lacks something takes it all back out first, before
going off to gather (rl/project.py)."""

from nexel_worlds.tiles import FOOD

KEEP = 16                     # of each thing, kept in the pack: a working stack (food all kept)


def surplus(inv: dict) -> list:
    """[(item, n)] the pack holds past a working stack: what goes in the chest."""
    return [(k, n - KEEP) for k, n in sorted(inv.items()) if n > KEEP and k not in FOOD]


def _chest(obs, hx, hy, land, plan, is_laid, open_):
    """((X, Y), the tool call to walk to where the chest is reached from, or None when it is there); None, no chest laid."""
    me = obs["self"]
    for cell in plan.cells:
        if cell[3] != "chest" or not is_laid(cell) or (stand := plan.stand_for(cell, open_, is_laid)) is None:
            continue
        sx, sy, sz = hx + stand[0], hy + stand[1], land + stand[2]
        here = (me["x"], me["y"]) == (sx, sy) and (not stand[2] or me.get("z") == sz)
        return (hx + cell[0], hy + cell[1]), None if here else ("move_to", {"x": sx, "y": sy, **({"z": sz} if stand[2] else {})})
    return None


def to_chest(obs, hx, hy, land, plan, is_laid, open_):
    """The next tool call to store the pack's surplus in its chest; None when there is none, or no chest."""
    extra = surplus(obs["self"].get("inventory", {}))
    at = extra and _chest(obs, hx, hy, land, plan, is_laid, open_)
    if not at:
        return None
    (X, Y), walk = at
    item, n = extra[0]
    return walk or ("store", {"x": X, "y": Y, "item": item, "n": n})


def from_chest(obs, social, hx, hy, land, plan, is_laid, open_):
    """The next tool call to take back all its chest holds (a build lacks something); None when it stored nothing."""
    at = getattr(social, "stored", False) and _chest(obs, hx, hy, land, plan, is_laid, open_)
    if not at:
        return None
    (X, Y), walk = at
    return walk or ("take", {"x": X, "y": Y})
