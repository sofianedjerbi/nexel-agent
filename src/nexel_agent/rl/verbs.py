"""How one action becomes the game's tool calls (the env and the live body alike)."""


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
        return go + [("dig", {"dir": p[4], "z": p[3], "x": p[0], "y": p[1], **({"with": p[5]} if p[5] else {})})
                     if p[2] == "dig" else ("dig", {"x": p[0], "y": p[1], "with": p[3]}) if p[2] == "till" else ("place", {"x": p[0], "y": p[1], "item": p[2], **stand, **({"z": p[3]} if len(p) > 3 and p[3] is not None else {}), **(p[4] if len(p) > 4 else {})})
                     for p in args["pieces"]] or [("noop", {})]
    return [cmd]
