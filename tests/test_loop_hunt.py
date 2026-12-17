"""tools/loop_hunt.py (#339): the loops a session reports, read from its printed scorecard, and the one table of them."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import loop_hunt as H  # noqa: E402

LOOP = {"loop": ["dig", {"dir": "S", "z": 12}], "error": "occupied", "n": 311, "first": 5, "last": 400}


def test_the_loops_of_a_session_are_read_from_its_report(tmp_path):
    (tmp_path / "Rook").mkdir()
    (tmp_path / "Rook" / "report.json").write_text(json.dumps({"loops": [LOOP]}) + "\n")
    assert H.loops_of(f"(all of it in {tmp_path}; its KPIs: docs/kpis.md)") == [LOOP]
    assert H.loops_of("the QA server did not come up") == []


def test_the_table_lists_every_loop_by_world_most_repeated_first():
    other = {**LOOP, "loop": ["climb", {"dir": "N"}], "error": "blocked", "n": 40}
    t = H.table([("caves", other), ("islands", LOOP)])
    assert t.splitlines()[2].startswith("| islands | dig {\"dir\": \"S\", \"z\": 12} | occupied | 311 | 5 | 400 |"), t
    assert t.splitlines()[3].startswith("| caves | climb {\"dir\": \"N\"} | blocked | 40 |"), t
    assert H.table([]) == "no loop found"


def test_the_home_row_is_one_line_a_world_and_a_save_of_an_older_game_is_skipped_with_its_reason(tmp_path):
    """t8 on #299: per world the home built (v1 of its 6), crafted, placed and what v1 lacks, kept with the run's folder."""
    row = {"home": "4/6", "crafted": 12, "placed": 80, "lacks": "roof, door"}
    t = H.home_table([("caves", row), ("qa", {"home": "no home chosen", "crafted": 0, "placed": 3, "lacks": ""})])
    assert t.splitlines()[2] == "| caves | 4/6 | 12 | 80 | roof, door |", t
    assert t.splitlines()[3] == "| qa | no home chosen | 0 | 3 | - |", t
    assert "world.sqlite" not in H.old_schema(tmp_path) and H.old_schema(tmp_path) != ""      # (no save here: not loadable, its reason told)
    assert H.RUNS.name == "loop_hunt" and H.RUNS.parent.name == "local"


def test_a_silent_session_set_home_builds_through_the_minds_own_apply(tmp_path):
    """#339: with no model the mind has nobody to think; --home hands it the goal a model would set. The build is on, its
    memory is written (home kept where the scorecard reads it), and the player takes the flag."""
    from nexel_agent.rl.args import parser
    from nexel_agent.rl.mind import Mind
    from nexel_agent.rl.social import SocialMemory
    assert parser(None, "").parse_args(["--home"]).home is True
    mind = Mind("Rook", "", "", None, tmp_path / "memory.json")
    mind.where, mind.social = {}, SocialMemory("Rook", ("plank",))
    mind.apply({"goal": "build"})
    assert mind.building and (tmp_path / "memory.json").exists()
