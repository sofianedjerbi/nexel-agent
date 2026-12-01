"""A live trial's measures as counts (tools/live_bench.py, #219): acts a minute from the running totals, lines
answered in earshot, planner replies whole only where they were logged."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import live_bench as L  # noqa: E402
import scorecard as S  # noqa: E402


def write(path: Path, rows: list):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_acts_a_minute_are_the_differences_of_the_running_totals(tmp_path):
    write(tmp_path / "rl.jsonl", [{"act": "step_E", "t": 0}, {"t": 60, "decisions": 9, "acts": 10, "fails": 2},
                                  {"t": 120, "decisions": 9, "acts": 10, "fails": 2},          # (an idle minute)
                                  {"t": 180, "decisions": 30, "acts": 40, "fails": 22}])
    (tmp_path / "report.json").write_text(json.dumps({"acts": 45, "fails": 22}))
    assert L.acts(tmp_path) == [[8, 10], [10, 30], [5, 5]]
    assert sum(k for k, _ in L.acts(tmp_path)) == 45 - 22


def test_a_line_is_answered_by_its_own_line_soon_and_near():
    t = S.TPS
    says = [{"type": "say", "from": "Mira", "tick": 0, "x": 0, "y": 0, "text": "hi"},
            {"type": "say", "from": "Rook", "tick": 2 * t, "x": 1, "y": 0, "text": "hey"},          # answered
            {"type": "say", "from": "Mira", "tick": 100 * t, "x": 0, "y": 0, "text": "wood?"},       # too late
            {"type": "say", "from": "Rook", "tick": (101 + S.REPLY_S) * t, "x": 0, "y": 0, "text": "here"},
            {"type": "say", "from": "Mira", "tick": 300 * t, "x": 0, "y": 0, "text": "far"},         # too far
            {"type": "say", "from": "Rook", "tick": 301 * t, "x": S.SAY_R + 5, "y": 0, "text": "?"}]
    assert L.answered(says, "Rook") == [1, 3]


def test_replies_whole_only_where_the_finish_was_logged(tmp_path):
    run = tmp_path / "run"
    (run / "Rook").mkdir(parents=True)
    (run / "saves" / "qa").mkdir(parents=True)
    (run / "saves" / "qa" / "events.jsonl").write_text("")
    write(run / "Rook" / "mind.jsonl", [{"facts": "x"}, {"facts": "y"}])                # (before it was logged)
    m = L.measures(run)["measures"]
    assert "replies_whole" not in m and m["home"] == [0, 6] and m["goals"] == [0, 0]
    write(run / "Rook" / "mind.jsonl", [{"finish": "stop"}, {"finish": "length"}, {"facts": "z"}])
    write(run / "Rook" / "brain.jsonl", [{"k": "tally", "goals": {"gather wood": [3, 2], "gather stone (with Mira)": [1, 1],
                                                                   "ask fiber_x3 (with Mira)": [4, 0]}}])
    m = L.measures(run)["measures"]
    assert m["replies_whole"] == [1, 2] and m["goals_gather"] == [3, 4] and m["goals_ask"] == [0, 4] and m["goals"] == [3, 8]
