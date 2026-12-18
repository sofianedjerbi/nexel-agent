"""The live scorecard (tools/scorecard.py): rows read from the game's events, the same for a person and an AI player."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import scorecard as S  # noqa: E402

M = 60 * S.TPS


def test_rows_from_the_games_events():
    ev = [{"tick": 0, "type": "join", "name": "Rook"}, {"tick": 0, "type": "join", "name": "mira"},
          {"tick": 10, "type": "say", "from": "mira", "text": "hey rook", "x": 0, "y": 0},
          {"tick": 30, "type": "say", "from": "Rook", "text": "Hey there friend", "x": 1, "y": 0, "bot": True},
          {"tick": M, "type": "craft", "name": "Rook", "made": {"plank": 2}},
          {"tick": M + 1, "type": "craft", "name": "Rook", "made": {"plank": 2}},
          {"tick": 2 * M, "type": "craft", "name": "Rook", "made": {"axe": 1}},
          {"tick": 2 * M + 5, "type": "attack", "attacker": "Rook", "target": "mira", "damage": 1},
          {"tick": 2 * M + 6, "type": "attack", "attacker": "mira", "target": "Rook", "damage": 1},     # (hits back: no first strike)
          {"tick": 2 * M + 7, "type": "attack", "attacker": "Rook", "target": "chicken#4", "damage": 1},
          {"tick": 3 * M, "type": "death", "name": "mira", "by": "Rook"},
          {"tick": 3 * M + 1, "type": "give", "from": "Rook", "to": "mira", "items": {"wood": 1}}]
    P = S.players(ev)
    r = S.row(P["Rook"])
    assert P["Rook"]["bot"] and not P["mira"]["bot"]
    assert r["active min"] == 4 and r["reply s (p50)"] == 2.0 and r["lowercase lines %"] == 0
    assert (r["distinct crafts"], r["repeat crafts %"], r["tools or weapons made"]) == (2, 33, 1)
    assert (r["first strikes on people / hour"], r["people killed"], r["gifts given"]) == (15.0, 1, 1)
    assert S.row(P["mira"])["first strikes on people / hour"] == 0


def test_a_person_is_told_from_a_creature_by_kind():
    """(#35) A creature's blow was named "a tusker", which has no #: it was counted a person who struck first. Who and
    whom say the kind (nexel-worlds#119); a player named like a creature is a person."""
    tusker, rook = {"kind": "tusker", "id": 7, "name": None}, {"kind": "agent", "id": 1, "name": "Rook"}
    odd = {"kind": "agent", "id": 2, "name": "a_tusker"}
    ev = [{"tick": 0, "type": "join", "name": "Rook"},
          {"tick": 5, "type": "attack", "attacker": "a tusker", "target": "Rook", "damage": 1},                     # (an older game's words)
          {"tick": 6, "type": "attack", "attacker": "a tusker", "target": "Rook", "who": tusker, "whom": rook},
          {"tick": 7, "type": "attack", "attacker": "a_tusker", "target": "Rook", "who": odd, "whom": rook},
          {"tick": 8, "type": "death", "name": "Rook", "by": "a_tusker", "code": "killed", "who": odd}]
    P = S.players(ev)
    assert "a tusker" not in P and P["a_tusker"]["first_strikes"] == 1 and P["a_tusker"]["people_killed"] == 1


def test_the_scorecard_has_a_stuck_loops_row_from_the_last_report(tmp_path):
    """#339: the refusals asked LOOP times or more, as the live body's report lists them, are one row; none is told too."""
    import json
    loop = {"loop": ["dig", {"dir": "S", "z": 12}], "error": "occupied", "n": 311, "first": 5, "last": 400}
    (tmp_path / "rl.jsonl").write_text(json.dumps({"t": 1, "fail_pct": 6.0, "loops": []}) + "\n" +
                                       json.dumps({"t": 2, "fail_pct": 6.1, "loops": [loop]}) + "\n")
    assert S.own(tmp_path)["stuck loops"] == '311x dig {"dir": "S", "z": 12} occupied'
    (tmp_path / "rl.jsonl").write_text(json.dumps({"t": 1, "fail_pct": 0.0, "loops": []}) + "\n")
    assert S.own(tmp_path)["stuck loops"] == "none"


def test_a_source_world_with_no_events_log_still_scores_the_copy(tmp_path, monkeypatch, capsys):
    """The live scorecard passes --humans the source world's events.jsonl; a world copied from a save with no events
    log (local/live291/w, the live sessions' world) has none. The copy's own log still holds the run: its people killed
    and first strikes are read from it, never lost to a FileNotFoundError (#298's confirm session lost them)."""
    import json
    t = 10 * M
    events = [{"type": "join", "name": "Rook", "tick": 0}, {"type": "join", "name": "Mira", "tick": 0},
              {"type": "attack", "who": {"kind": "agent", "id": 1, "name": "Rook"},
               "whom": {"kind": "agent", "id": 2, "name": "Mira"}, "tick": t},
              {"type": "death", "name": "Mira", "who": {"kind": "agent", "id": 1, "name": "Rook"}, "tick": t + 1}]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    monkeypatch.setattr(sys, "argv", ["scorecard.py", "--events", str(tmp_path / "events.jsonl"), "--who", "Rook",
                                      "--humans", str(tmp_path / "source" / "events.jsonl"), "--json"])
    S.main()
    who = json.loads(capsys.readouterr().out)["who"]
    assert (who["people killed"], who["first strikes on people / hour"] is not None) == (1, True), who
