"""The live body's loop detector, #339: each refusal counted by what was asked and why (a stand it was sent from is no
part of what was asked), so a body asking the game the same thing again and again shows. Measurement only:
tools/loop_hunt.py reads the report's `loops`, `--stop-loop` ends a session on one."""
import json

LOOP = 10                                    # (a refusal that came back this often is a loop, #339)


def counted(loops: dict, tool: str, args: dict, error, tick):
    """One refusal more in `loops` (what was asked and why: [count, first tick, last tick])."""
    n = loops.setdefault(json.dumps([tool, {k: v for k, v in args.items() if not k.startswith("_")}, error],
                                    sort_keys=True, default=str), [0, tick, tick])
    n[0], n[2] = n[0] + 1, tick


def over(loops: dict, n: int = LOOP) -> list:
    """The refusals that came back at least n times (`loop`: what was asked, `error`, `n`, the game's `first` and `last`
    tick), most repeated first: a body asking the game the same thing again and again, #339."""
    out = [{"loop": json.loads(k)[:2], "error": json.loads(k)[2], "n": c[0], "first": c[1], "last": c[2]}
           for k, c in loops.items() if c[0] >= n]
    return sorted(out, key=lambda x: -x["n"])
