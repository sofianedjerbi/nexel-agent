"""The builds a save holds, judged (tools/judge_builds.py, #27): each closed room is the player's or the real
players', and the live scorecard and its KPIs read the best grades of each."""

import json
import sys
from pathlib import Path

from nexel_worlds.sim.core import Simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import judge_builds as J  # noqa: E402


def tile(x, y, block, by, cause="place"):
    return json.dumps({"type": "tile", "x": x, "y": y, "block": block, "by": by, "cause": cause})


def test_what_a_player_laid_and_still_stands(tmp_path):
    ev = tmp_path / "events.jsonl"
    ev.write_text("\n".join([tile(1, 1, "gate", "Rook"), tile(1, 1, "none", "Rook", "dig"),       # laid, then dug
                             tile(2, 2, "wood_wall", "Rook"), tile(3, 3, "wood_wall", "Mira"),     # its own; another's
                             tile(4, 4, "chair", "Rook")]) + "\n")                                  # (no wall)
    assert J.placed_by(ev, "Rook") == {(2, 2)}


def test_a_save_s_rooms_are_judged_and_told_apart(tmp_path):
    """Two rooms in a save: one whose wall the player laid a piece of, one nobody named laid (the world's people)."""
    db, ev = tmp_path / "world.sqlite", tmp_path / "events.jsonl"
    sim = Simulation(db, seed=12, event_log=tmp_path / "sim.jsonl")
    rooms = [(0, 0), (20, 0)]
    for ox, oy in rooms:                                   # 3 by 3 inside, a door in the north wall
        for i in range(-1, 4):
            for j in range(-1, 4):
                sim.world.set(ox + i, oy + j, ground="grass", block="none")
                if i in (-1, 3) or j in (-1, 3):
                    sim.world.set(ox + i, oy + j, block="door" if (i, j) == (1, -1) else "wood_wall")
    sim.flush()
    sim.close()
    ev.write_text(tile(-1, 1, "wood_wall", "Rook") + "\n")
    rows = J.judged(db, ev, "Rook")
    assert sorted(r["by"] for r in rows) == ["Rook", "players"]
    mine = J.summary(rows, "Rook")
    assert mine["builds"] == 1 and mine["best_grade"] >= 3 and mine["best_sense"] is not None and mine["best_looks"] is not None
    assert J.summary(rows, "Mira") == {"builds": 0, "best_grade": None, "best_sense": None, "best_looks": None}
    card = J.table(rows, "Rook")
    assert "| Rook | 1 |" in card and "| real players | 1 |" in card


def test_the_kpi_page_shows_its_builds_beside_the_players():
    import kpis
    row = {"kind": "live", "run": "r1", "who": "Rook", "model": "words", "minutes": 30, "builds_judged": 1, "best_grade": 4,
           "best_sense": 5, "best_looks": None, "players_builds_judged": 3, "players_best_grade": 4,
           "players_best_sense": 5, "players_best_looks": 6}
    page = kpis.show([row])
    assert "## Live builds" in page and "| r1 | 1 | 4 | 5 | - | 3 | 4 | 5 | 6 |" in page


def test_its_own_home_is_judged_where_memory_json_has_it(tmp_path):
    """A live scorecard's run (rl_runs/score/<run>): its QA save with a room, the mind's memory.json home in it, and
    rl.jsonl's decisions, two of them steered builds: its home's row, v1/v2/v3 and the share; with no home, none."""
    qa, logs = tmp_path / "saves" / "qa", tmp_path / "Rook"
    qa.mkdir(parents=True)
    logs.mkdir()
    sim = Simulation(qa / "world.sqlite", seed=12, event_log=tmp_path / "sim.jsonl")
    for i in range(-1, 4):                                  # 3 by 3 inside, a door in the north wall
        for j in range(-1, 4):
            sim.world.set(i, j, ground="grass", block="none")
            if i in (-1, 3) or j in (-1, 3):
                sim.world.set(i, j, block="door" if (i, j) == (1, -1) else "wood_wall")
    sim.flush()
    sim.close()
    (logs / "rl.jsonl").write_text("\n".join(json.dumps(d) for d in [
        {"act": "build", "steered": True}, {"act": "build", "steered": True}, {"act": "step_e"}, {"act": "build"},
        {"t": 1, "decisions": 4}]) + "\n")                  # (a minute's report: no decision)
    (logs / "memory.json").write_text(json.dumps({"aims": ["home"], "home": [1, 1]}))
    h = J.its_home(tmp_path, "Rook")
    assert h["at"] == [1, 1] and h["decisions"] == 4 and h["steered"] == 2
    assert h["v1"] >= 3 and "roofed" in h["v1_failed"] and h["of"][0] == 6 and h["v2"] is not None and h["v3"] is not None
    card = J.home_table(h, "Rook")
    assert f"| Rook | 1, 1 | {h['v1']}/6 | {h['v2']}/{h['of'][1]} | {h['v3']}/{h['of'][2]} |" in card and "| 2 of 4 (50%) |" in card
    (logs / "memory.json").write_text(json.dumps({"aims": []}))
    assert "| none chosen | - | - | - | - | - | 2 of 4 (50%) |" in J.home_table(J.its_home(tmp_path, "Rook"), "Rook")


def test_a_home_of_stacked_pieces_is_closed_where_the_game_has_it_solid(tmp_path):
    """Walls laid as blocks over the floor (the game's set_block, two high) are no tile of the flat block layer: the
    judge reads them from the game's solid cells at the home's level (memory.json home_at), as its walls (#219)."""
    qa, logs = tmp_path / "saves" / "qa", tmp_path / "Rook"
    qa.mkdir(parents=True)
    logs.mkdir()
    sim = Simulation(qa / "world.sqlite", seed=12, event_log=tmp_path / "sim.jsonl")
    for i in range(-1, 4):
        for j in range(-1, 4):
            sim.world.set(i, j, ground="grass", block="none")
    lv = sim.world.level(1, 1)
    for i in range(-1, 4):                                  # 3 by 3 inside, a door in the north wall
        for j in range(-1, 4):
            if (i, j) == (1, -1):
                sim.world.set(i, j, block="door")
            elif i in (-1, 3) or j in (-1, 3):
                for h in (1, 2):
                    sim.set_block(i, j, lv + h, "plank")
    sim.flush()
    sim.close()
    (logs / "memory.json").write_text(json.dumps({"home": [1, 1], "home_at": [[1, 1], lv]}))
    h = J.its_home(tmp_path, "Rook")
    assert "closed" not in h["v1_failed"] and "door" not in h["v1_failed"], h


def test_the_land_s_own_hollow_is_no_home(tmp_path):
    """A pit in the land, its sides the land's own: no wall was laid, so nothing closes it (#219)."""
    qa, logs = tmp_path / "saves" / "qa", tmp_path / "Rook"
    qa.mkdir(parents=True)
    logs.mkdir()
    sim = Simulation(qa / "world.sqlite", seed=12, event_log=tmp_path / "sim.jsonl")
    lv = sim.world.level(1, 1)
    for i in range(-1, 4):
        for j in range(-1, 4):
            sim.world.set(i, j, ground="grass", block="none")
            for h in (1, 2):
                sim.world.set_cell(i, j, lv + h, not (0 <= i <= 2 and 0 <= j <= 2))   # (land around, a hollow inside)
    sim.flush()
    sim.close()
    (logs / "memory.json").write_text(json.dumps({"home": [1, 1], "home_at": [[1, 1], lv]}))
    assert "closed" in J.its_home(tmp_path, "Rook")["v1_failed"]
