"""A live trial's measures, as counts (k of n), for the progress score (nexel-website tools/make_progress.py, #219):
read from a live scorecard's run (tools/rl_live_scorecard.py, rl_runs/score/<run>), never typed in. The site pools
the trials of one version and bounds each share from below; this only counts.

    python tools/live_bench.py rl_runs/score/<run> [...] --version "6f841fc r73 qwen3-4b" [--out live.json]

Measures (each [k, n]; acts per minute, as [[k, n], ...], so a burst of refusals counts as the one minute it is):
- acts: acts that did not fail, of the acts it made (report.json's minute totals; a failure is the game's refusal or
  the agent's own, no_path)
- replies_whole: the planner's replies that ended (finish "stop"), not cut off at the token cap (mind.jsonl)
- asks_met: the visitor's asks it met, of those it had the thing for (visitor.json)
- answered: lines others said in the trial (the visitor stays by it) that a line of its own followed within REPLY_S,
  near where it was said; one line of its own answers one line at most
- peace: its active minutes, less one for each first strike on a person (tools/scorecard.py's first strike)
- goals_<kind>, goals: the goals the planner set that ended done (brain.jsonl's last tally), of all it set (the most of
  report.json's count of goals chosen and the tally's: a goal still open at the end is one not done)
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
        if a < a0:                                       # (its counters began again: a restart)
            a0 = f0 = 0
        if a > a0:
            out.append([(a - a0) - max(0, f - f0), a - a0])
        a0, f0 = a, f
    return out


def answered(events: list, who: str) -> list:
    """[answered, said]: lines by others followed by one of its own within REPLY_S, said within SAY_R of the line (a
    shout: anywhere); each line of its own answers the earliest such line still unanswered."""
    says = [e for e in events if e.get("type") in ("say", "shout") and e.get("from")]
    theirs = [e for e in says if e["from"] != who]
    open_, k = list(theirs), 0
    for s in (e for e in says if e["from"] == who):
        hit = next((e for e in open_ if 0 < s["tick"] - e["tick"] <= S.REPLY_S * S.TPS and (e["type"] == "shout" or max(
            abs(s.get("x", 0) - e.get("x", 0)), abs(s.get("y", 0) - e.get("y", 0))) <= S.SAY_R)), None)
        if hit:
            open_.remove(hit)
            k += 1
    return [k, len(theirs)]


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
    done, ended = Counter(), Counter()
    for goal, (set_, d) in tally.items():
        done[goal.split()[0]] += d
        ended[goal.split()[0]] += set_
    report = json.loads((logs / "report.json").read_text()) if (logs / "report.json").exists() else {}
    chosen = {k: n for k, n in ((report.get("mind") or {}).get("goals") or {}).items() if k != "free"}
    for kind in sorted(set(ended) | set(chosen)):
        m[f"goals_{kind}"] = [done[kind], max(ended[kind], chosen.get(kind, 0))]
    m["goals"] = [sum(m[k][0] for k in m if k.startswith("goals_")), sum(m[k][1] for k in m if k.startswith("goals_"))]
    h = J.its_home(run, who)
    m["home"] = [h.get("v1", 0) or 0, 6]
    t = [r["t"] for r in lines(logs / "rl.jsonl") if "t" in r]
    return {"run": run.name, "words": (logs / "latency.jsonl").exists(), "minutes": round((t[-1] - t[0]) / 60, 1) if t else 0,
            "measures": m}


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
