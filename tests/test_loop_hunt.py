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


def test_a_silent_home_session_chooses_build_again_when_its_build_ended_and_it_is_due_to_think(tmp_path):
    """#299 (hunt, qa 0/6): with no model, the build ended once ("nothing more it can lay here now") and nobody chose it
    again: the policy wandered and climbed its own wall, 139 pieces laid, none of the home counted. The turn a model
    takes when the mind is due (it woke itself on the end) is, with none, the same goal again."""
    import time
    from nexel_agent.rl.siting import silent_home
    from nexel_agent.rl.mind import Mind
    from nexel_agent.rl.social import SocialMemory
    b = type("B", (), {})()
    b.social = SocialMemory("Rook", ("plank",))
    b.mind = Mind("Rook", "", "", None, tmp_path / "memory.json")
    b.mind.where, b.mind.social = {}, b.social
    silent_home(b.mind, b.social)
    assert b.mind.building and b.social.site == "nearest"
    b.mind.stop_building("nothing more it can lay or make here now", wake=True)
    assert not b.mind.building and b.mind.due()
    silent_home(b.mind, b.social)
    assert b.mind.building and not b.mind.due() and time.monotonic() - b.mind.last < 5


def _run(tmp_path, acts, reports, placed_end):
    (tmp_path / "Rook").mkdir()
    lines = [{"t": float(t), "pos": pos, "hp": 20, "act": a} for t, a, pos in acts] + \
            [{"t": float(t), "fail_pct": 0.0, "crafted": 0, "placed": p} for t, p in reports]
    (tmp_path / "Rook" / "rl.jsonl").write_text("\n".join(json.dumps(x) for x in sorted(lines, key=lambda x: x["t"])))
    (tmp_path / "Rook" / "report.json").write_text(json.dumps({"crafted": 0, "placed": placed_end, "loops": []}))
    return tmp_path


def test_the_same_act_again_and_again_with_nothing_made_is_a_loop_with_no_refusal(tmp_path):
    """qa2 under argmax (#298): pursue x165 for 8 min, the game refusing nothing, nothing crafted or laid - the
    refusal count never saw it; jump_S x142 on one tile in qa."""
    walk = [(t, "pursue", [t, 0]) for t in range(165)]
    found = H.stalls(_run(tmp_path, walk, [(60, 0), (120, 0)], 0))
    assert [(x["loop"][0], x["n"], x["error"]) for x in found] == [("pursue", 165, "no refusal: nothing crafted or laid")], found


def test_a_long_build_that_lays_pieces_all_along_is_no_loop(tmp_path):
    build = [(t, "build", [0, 0]) for t in range(113)]          # (the longest build streak of a good session: 113)
    assert H.stalls(_run(tmp_path, build, [(60, 20), (120, 45)], 58)) == []


def test_a_short_streak_is_no_loop(tmp_path):
    assert H.stalls(_run(tmp_path, [(t, "pursue", [t, 0]) for t in range(H.STALL - 1)], [], 0)) == []


def _events(tmp_path, rows):
    q = tmp_path / "saves" / "qa"
    q.mkdir(parents=True, exist_ok=True)
    (q / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def _tile(tick, cause, block, by="Rook", x=-5, y=-12):
    return {"tick": tick, "type": "tile", "x": x, "y": y, "block": block if cause == "place" else "none", "by": by, "cause": cause}


def test_a_thing_laid_and_dug_back_up_again_and_again_is_a_loop_with_no_refusal(tmp_path):
    """#365: a workbench put down and dug up 130 times on one tile, `placed` climbing all along: no stall of #360."""
    rows = [r for k in range(H.UNDONE) for r in (_tile(100 + 23 * k, "place", "workbench"), _tile(118 + 23 * k, "dig", "workbench"))]
    found = H.undone(_events(tmp_path, rows))
    assert found == [{"loop": ["place then dig", {"at": [-5, -12], "block": "workbench"}], "error": "no refusal: laid and dug back",
                      "n": H.UNDONE, "first": 118, "last": 118 + 23 * (H.UNDONE - 1)}]


def test_a_thing_moved_a_few_times_or_dug_by_someone_else_is_no_loop(tmp_path):
    rows = [r for k in range(H.UNDONE - 1) for r in (_tile(10 * k, "place", "workbench"), _tile(10 * k + 5, "dig", "workbench"))]
    rows += [r for k in range(H.UNDONE) for r in (_tile(500 + 10 * k, "place", "door", x=0, y=0), _tile(505 + 10 * k, "dig", "door", by="Mira", x=0, y=0))]
    assert H.undone(_events(tmp_path, rows)) == [] and H.undone(None) == []
