"""Its chest at home (#135, wave 1): a player keeps what it gathered there, not all on its back (the showcase: killed,
Rook lost the 383 stone blocks it carried). What goes in, and how much, is the planner's: its goal "store" (an item,
how many) - social.store, (item, how many to keep on its back) - is carried out by the build verb; a build that lacks
something takes it all back out first, before going off to gather (rl/project.py)."""


def _chest(obs, hx, hy, land, plan, is_laid, open_, rise=lambda s: 0):
    """((X, Y), the tool call to walk to where the chest is reached from, or None when it is there); None, no chest laid."""
    me = obs["self"]
    for cell in plan.cells:
        if cell[3] != "chest" or not is_laid(cell) or (stand := plan.stand_for(cell, open_, is_laid, rise=rise)) is None:
            continue
        sx, sy, sz = hx + stand[0], hy + stand[1], land + stand[2] + rise(stand)
        here = (me["x"], me["y"], me.get("z", 0)) == (sx, sy, sz)     # (at its height too: rl/bed.py)
        return (hx + cell[0], hy + cell[1]), None if here else ("move_to", {"x": sx, "y": sy, "z": sz})
    return None


def to_chest(obs, hx, hy, land, plan, is_laid, open_, spec, rise=lambda s: 0):
    """The next tool call to store what the planner said (spec: item, how many to keep on its back) in its chest; None
    when that is done, or it has no chest laid."""
    item, keep = spec
    n = obs["self"].get("inventory", {}).get(item, 0) - keep
    at = n > 0 and _chest(obs, hx, hy, land, plan, is_laid, open_, rise)
    if not at:
        return None
    (X, Y), walk = at
    return walk or ("store", {"x": X, "y": Y, "item": item, "n": n})


def from_chest(obs, social, hx, hy, land, plan, is_laid, open_, rise=lambda s: 0):
    """The next tool call to take back all its chest holds (a build lacks something); None when it stored nothing."""
    at = getattr(social, "stored", False) and _chest(obs, hx, hy, land, plan, is_laid, open_, rise)
    if not at:
        return None
    (X, Y), walk = at
    return walk or ("take", {"x": X, "y": Y})
