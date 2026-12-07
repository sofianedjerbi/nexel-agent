"""The live scorecard's own plumbing (#300): the checkouts found from a worktree, a deaf player killed after its grace,
SIGTERM ending in main's finally, and the visitors' one spectator socket."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from websockets.asyncio.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rl_live_scorecard as L  # noqa: E402
import rl_social_soak as S  # noqa: E402


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})


def test_checkouts_is_the_main_checkouts_folder_from_the_checkout_and_from_a_worktree(tmp_path, monkeypatch):
    for k in [k for k in os.environ if k.startswith("GIT_")]:   # (a pre-push hook's GIT_DIR names the pushing repo:
        monkeypatch.delenv(k)                                   # these gits are on the test's own, never on it)
    main = tmp_path / "nexel" / "nexel-agent"
    main.mkdir(parents=True)
    git("init", "-q", cwd=main)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x", cwd=main)
    wt = tmp_path / "nexel" / "worktrees" / "nexel-agent-x"
    git("worktree", "add", "-q", "-b", "x", str(wt), cwd=main)
    assert L.checkouts(main).resolve() == (tmp_path / "nexel").resolve()
    assert L.checkouts(wt).resolve() == (tmp_path / "nexel").resolve()
    plain = tmp_path / "plain" / "repo"                  # (no git: the folder above, as before #300)
    plain.mkdir(parents=True)
    assert L.checkouts(plain) == plain.parent


def test_stop_kills_a_process_deaf_to_sigterm_after_its_grace():
    p = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                          "print('up', flush=True); time.sleep(60)"], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline() == "up\n"                 # (its handler is in place before the stop)
    t0 = time.monotonic()
    L.stop(p, grace=0.5)
    assert p.returncode == -signal.SIGKILL, p.returncode
    assert time.monotonic() - t0 < 10


def test_stop_leaves_a_process_that_ends_on_sigterm_unkilled():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    L.stop(p, grace=10)
    assert p.returncode == -signal.SIGTERM, p.returncode


def test_sigterm_runs_mains_finally_and_a_second_one_does_not_cut_it_short():
    code = ("import signal, sys, os, time; sys.path.insert(0, sys.argv[1]); import rl_live_scorecard as L; "
            "signal.signal(signal.SIGTERM, L.stopped)\n"
            "try:\n    print('up', flush=True); time.sleep(60)\n"
            "finally:\n    os.kill(os.getpid(), signal.SIGTERM); time.sleep(0.2); print('cleaned', flush=True)\n")
    p = subprocess.Popen([sys.executable, "-c", code, str(Path(L.__file__).parent)], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline() == "up\n"
    p.terminate()
    assert p.stdout.read() == "cleaned\n"
    assert p.wait(10) == 128 + signal.SIGTERM


def test_the_spectator_asks_on_one_socket_and_skips_what_is_not_its_reply():
    async def run():
        sockets = []

        async def handler(ws):
            sockets.append(ws.request.path)
            async for m in ws:
                q = json.loads(m)
                await ws.send(json.dumps({"type": "world", "agents": []}))                       # (not a reply)
                await ws.send(json.dumps({"type": "reply", "id": q["id"] - 1, "agents": []}))   # (a stale reply)
                await ws.send(json.dumps({"type": "reply", "id": q["id"],
                                          "agents": [{"name": "Rook", "x": q["id"]}]}))

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with S.Spectator(port) as agents:
                seen = [await agents() for _ in range(3)]
        return sockets, seen

    sockets, seen = asyncio.run(run())
    assert sockets == ["/spectate"]
    assert [s["Rook"]["x"] for s in seen] == [1, 2, 3]
