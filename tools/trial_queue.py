"""Live trials of several versions, one at a time (the benchmark, #219): each version in a worktree of its own commit
(~/nexel/worktrees/nexel-agent-gen-<commit>, made if missing), each trial tools/rl_live_scorecard.py on a QA copy of a
world, on today's game. Before each: the machine's load under --load-max, and the model server answering a real
completion (restarted with --serve when it does not). After each: a trial whose planner never thought is INVALID
(a dead model server played a body with no words), the rest exported with tools/live_bench.py when --out is given.

    python tools/trial_queue.py 0e3763a 6f841fc 6f841fc --out ../nexel-website/research/data/live.json \\
        --serve "$HOME/minish-rl/.venv/bin/python -m mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8080"

A version is a commit, or label=commit; label=commit:--view=stream passes extra scorecard arguments. One line of JSON a
trial goes to --log (default rl_runs/trials.jsonl)."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKTREES = Path.home() / "nexel" / "worktrees"


def spec(s: str) -> dict:
    """'0e3763a', 'fixed=0e3763a' or 'stream=0e3763a:--view=stream' -> {label, commit, extra}."""
    head, _, extra = s.partition(":")
    label, _, commit = head.partition("=")
    return {"label": label if commit else head, "commit": commit or head,
            "extra": [x for arg in extra.split(",") if arg for x in arg.split("=", 1)]}


def answers(url: str) -> bool:
    """Does the model server give a completion (not only list its models: a dead generation thread still does)?"""
    body = json.dumps({"messages": [{"role": "user", "content": "say ok"}], "max_tokens": 3}).encode()
    try:
        req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
        return "choices" in json.loads(urllib.request.urlopen(req, timeout=60).read())
    except (OSError, ValueError):
        return False


def serve(cmd: str | None, url: str, log: Path):
    """The model server restarted (its command killed first, then started again), or None when it cannot be."""
    if not cmd:
        return None
    subprocess.run(["pkill", "-f", cmd], check=False)
    time.sleep(3)
    p = subprocess.Popen(["nice", "-n", "10", *shlex.split(cmd)], stdout=open(log, "a"), stderr=subprocess.STDOUT)
    for _ in range(90):
        if answers(url):
            return p
        time.sleep(2)
    p.terminate()
    return None


def worktree(commit: str) -> Path:
    d = WORKTREES / f"nexel-agent-gen-{commit}"
    if not d.exists():
        subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(d), commit], check=True)
    return d


def valid(run: Path, who: str = "Rook") -> bool:
    """A trial whose planner thought at least once (report.json's mind.thoughts); one with no planner asked is valid."""
    try:
        r = json.loads((run / who / "report.json").read_text())
    except (OSError, ValueError):
        return False
    return "mind" not in r or r["mind"].get("thoughts", 0) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="+")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--port", type=int, default=7792)
    ap.add_argument("--world", default=str(Path.home() / "nexel" / "nexel-worlds" / "saves" / "caves"))
    ap.add_argument("--game-src", default=str(Path.home() / "nexel" / "nexel-worlds" / "src"), help="the game every trial runs")
    ap.add_argument("--model-url", default="http://127.0.0.1:8080/v1/chat/completions", help='"" for no planner')
    ap.add_argument("--serve", default="", help="the model server's command, to restart it when it stops answering")
    ap.add_argument("--load-max", type=float, default=8.0)
    ap.add_argument("--out", default="", help="a live.json to export each valid trial into (tools/live_bench.py)")
    ap.add_argument("--log", default=str(ROOT / "rl_runs" / "trials.jsonl"))
    a = ap.parse_args()
    log, started = Path(a.log), None
    log.parent.mkdir(exist_ok=True)
    try:
        for v in map(spec, a.versions):
            d = worktree(v["commit"])
            while os.getloadavg()[1] >= a.load_max:          # (one heavy job at a time: the 5-minute load)
                time.sleep(60)
            if a.model_url and not answers(a.model_url):
                started = serve(a.serve, a.model_url, log.with_suffix(".model.log")) or sys.exit("the model server does not answer")
            runs = d / "rl_runs" / "score"
            before = set(runs.iterdir()) if runs.exists() else set()
            cmd = [sys.executable, "tools/rl_live_scorecard.py", "--minutes", str(a.minutes), "--port", str(a.port),
                   "--world", a.world, "--model-url", a.model_url, *v["extra"]]
            env = {**os.environ, "PYTHONPATH": f"{d / 'src'}{os.pathsep}{a.game_src}"}
            rc = subprocess.run(["nice", "-n", "10", *cmd], cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            new = sorted(set(runs.iterdir()) - before) if runs.exists() else []
            run = new[-1] if new else None
            ok = run is not None and (valid(run) if a.model_url else True)
            row = {"label": v["label"], "commit": v["commit"], "rc": rc, "run": str(run), "valid": ok, "t": round(time.time())}
            if ok and a.out:
                subprocess.run([sys.executable, str(ROOT / "tools" / "live_bench.py"), str(run), "--version", v["label"],
                                "--out", a.out], env=env, check=False, stdout=subprocess.DEVNULL)
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    finally:
        if started:
            started.terminate()


if __name__ == "__main__":
    main()
