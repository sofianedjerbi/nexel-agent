"""A live trial's measures, as counts (k of n), for the progress score (nexel-website tools/make_progress.py, #219):
read from a live scorecard's run (tools/rl_live_scorecard.py, rl_runs/score/<run>), never typed in. The site pools
the trials of one version and bounds each share from below; this only counts.

    python tools/live_bench.py rl_runs/score/<run> [...] --version "6f841fc r73 qwen3-4b" [--out live.json]

Measures (each [k, n]; acts per minute, as [[k, n], ...], so a burst of refusals counts as the one minute it is):
- acts: acts the game accepted, of the acts it made (report.json's minute totals)
- replies_whole: the planner's replies that ended (finish "stop"), not cut off at the token cap (mind.jsonl)
- asks_met: the visitor's asks it met, of those it had the thing for (visitor.json)
- answered: lines said to it in earshot that it answered within REPLY_S (tools/scorecard.py's reply, events.jsonl)
- peace: its active minutes with no first strike on a person (tools/scorecard.py's first strike)
- goals_<kind>, goals: the goals the planner set that ended done, by kind and all (brain.jsonl's last tally)
- home: its home's checks passed, of the judge's six (tools/judge_builds.py its_home: the save, at its level)"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_builds as J  # noqa: E402
import scorecard as S  # noqa: E402


def lines(path: Path) -> list:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def acts(logs: Path) -> list:
    """[[accepted, made]] a minute: the differences of rl.jsonl's minute totals, the last to report.json's."""
    tot = [r for r in lines(logs / "rl.jsonl") if "decisions" in r]
    rep = logs / "report.json"
    if rep.exists():
        tot.append(json.loads(rep.read_text()))
    out, a0, f0 = [], 0, 0
    for r in tot:
        a, f = r.get("acts", 0), r.get("fails", 0)
        if a > a0:
            out.append([(a - a0) - max(0, f - f0), a - a0])
        a0, f0 = max(a0, a), max(f0, f)
    return out


def answered(events: list, who: str) -> list:
    """[answered, said]: lines by others whose speaker it could hear, answered by a line of its own within REPLY_S."""
    says = [e for e in events if e.get("type") in ("say", "shout") and e.get("from")]
    k = n = 0
    for i, e in enumerate(says):
        if e["from"] == who:
            continue
        n += 1
        k += any(s["from"] == who and 0 < s["tick"] - e["tick"] <= S.REPLY_S * S.TPS
                 and max(abs(s.get("x", 0) - e.get("x", 0)), abs(s.get("y", 0) - e.get("y", 0))) <= S.SAY_R
                 for s in says[i + 1:])
    return [k, n]


def measures(run: Path, who: str = "Rook") -> dict:
    logs = run / who
    m = {"acts": acts(logs)}
    mind = [r for r in lines(logs / "mind.jsonl") if "finish" in r]     # (logs before it was kept: not known)
    if mind:
        m["replies_whole"] = [sum(r["finish"] == "stop" for r in mind), len(mind)]
    try:
        asks = json.loads((run / "visitor.json").read_text()).get("asks", [])
        could = [x for x in asks if x.get("it_had")]
        m["asks_met"] = [sum(x.get("got") is not None for x in could), len(could)]
    except (OSError, ValueError):
        pass
    events = S.read(run / "saves" / "qa" / "events.jsonl")
    m["answered"] = answered(events, who)
    p = S.players(events).get(who)
    if p:
        mins = len(p["active"])
        m["peace"] = [max(0, mins - p["first_strikes"]), mins]
    tally = next((r["goals"] for r in reversed(lines(logs / "brain.jsonl")) if r.get("k") == "tally"), {})
    kinds = Counter()
    for goal, (set_, done) in tally.items():
        kind = goal.split()[0]
        kinds[(kind, 0)] += done
        kinds[(kind, 1)] += set_
    for kind in sorted({k for k, _ in kinds}):
        m[f"goals_{kind}"] = [kinds[(kind, 0)], kinds[(kind, 1)]]
    m["goals"] = [sum(d for (_, i), d in kinds.items() if i == 0), sum(d for (_, i), d in kinds.items() if i == 1)]
    h = J.its_home(run, who)
    m["home"] = [h.get("v1", 0) or 0, 6]
    return {"run": run.name, "words": (logs / "latency.jsonl").exists(), "measures": m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--version", required=True, help="what ran: the agent's commit, its body, its planner")
    ap.add_argument("--who", default="Rook")
    ap.add_argument("--out", help="a live.json to add the trials to (its version's list), else printed")
    a = ap.parse_args()
    trials = [measures(Path(r).resolve(), a.who) for r in a.runs]
    if not a.out:
        print(json.dumps({"version": a.version, "trials": trials}, indent=1))
        return
    path = Path(a.out)
    data = json.loads(path.read_text()) if path.exists() else {"versions": []}
    v = next((x for x in data["versions"] if x["version"] == a.version), None)
    if v is None:
        data["versions"].append(v := {"version": a.version, "trials": []})
    v["trials"] = [t for t in v["trials"] if t["run"] not in {x["run"] for x in trials}] + trials
    path.write_text(json.dumps(data, indent=1) + "\n")
    print(path)


if __name__ == "__main__":
    main()
