"""How one action becomes the game's tool calls (the env and the live body alike)."""

from nexel_worlds.ores import best_tool

# A bed takes the one tile its plan gives it: its head to the north, on its own tile (the game's "bed"). Said with no
# face, the game turns it away from who lays it, and east or west it lies on two tiles (nexel-worlds #542, #705): its
# head on the plan's next cell, a wall or a chest, and refused (#355).
ONE_TILE = {"bed": {"face": "N"}}


def split(cmd) -> list:
    """The tool calls of one action: itself; or, climb, the game's own way up a step: the block over your head dug
    (if any), the land in front at head height (if any), then a jump that way; or, ring, one place after another
    (rl/ring.py). An attack is one swing: swinging on, or fleeing, is the body's choice at each decision (#150)."""
    tool, args = cmd
    if tool == "climb":
        w = {"with": args["with"]} if args.get("with") else {}        # (the tool for the land: rl/actions.py tool_for)
        return [("dig", {"dir": "up", **w})] * bool(args.get("up", True)) + [("dig", {"dir": args["dir"], "z": args["z"], **w})] * bool(
            args.get("ahead", True)) + [("jump", {"dir": args["dir"]})]   # (under the sky nothing over its head; one layer
        #   up, only the jump: the two digs were refused, 300 times in 3 episodes - "nothing overhead", "tilling")
    if tool == "ring":                   # (build's: a walk to where it lays them first, `go`)
        go = [("move_to", args["go"])] if args.get("go") else []
        stand = {"_stand": (args["go"]["x"], args["go"]["y"])} if args.get("go") else {}   # (where it plans to lay them from:
        #   a walk that stops short does not make the stand the refusal is kept by, #218)
        return go + [("dig", {"dir": p[4], "z": p[3], "x": p[0], "y": p[1], **stand, **({"with": p[5]} if p[5] else {})})
                     if p[2] == "dig" else ("dig", {"x": p[0], "y": p[1], "with": p[3]}) if p[2] == "till" else ("place", {"x": p[0], "y": p[1], "item": p[2], **stand, **({"z": p[3]} if len(p) > 3 and p[3] is not None else {}), **(p[4] if len(p) > 4 else {}), **ONE_TILE.get(p[2], {})})
                     for p in args["pieces"]] or [("noop", {})]
    if tool == "place" and args.get("item") in ONE_TILE:      # (the policy's place in front: the same bed)
        return [(tool, {**args, **ONE_TILE[args["item"]]})]
    return [cmd]


def cell_of(step) -> tuple:
    """Where a place step lays its piece: (x, y, z), z None on the ground (as the batch's `_on` names it)."""
    return step[1].get("x"), step[1].get("y"), step[1].get("z")


def on_refused(step, refused) -> bool:
    """A piece of one build pick that rests on a piece the game refused in the same pick (`_on`: the pieces of the
    pick it is held by, rl/build.py _run): not sent - a plank over a wall block refused "someone is standing there"
    was then refused "too low over the floor" (live 12-05, #197)."""
    return step[0] == "place" and any(tuple(c) in refused for c in step[1].get("_on", ()))


def sent(args) -> dict:
    """The args the game gets: ours (_stand, _on) left out."""
    return {k: v for k, v in args.items() if not k.startswith("_")}


def held_tool(inv: dict, kind: str | None) -> str | None:
    """The pack's best tool of a kind, any tier (the game's ores.best_tool: a wood_pickaxe digs as a pickaxe), or the
    item itself for an untiered one (a hoe); None if it has none (#332: a wood_pickaxe was never sent)."""
    return (best_tool(inv, kind) or (kind if inv.get(kind) else None)) if kind else None
