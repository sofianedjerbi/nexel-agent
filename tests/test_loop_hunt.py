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
