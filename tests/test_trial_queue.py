"""tools/trial_queue.py: versions as given, and which trials count (#219: a dead model server played a trial with no
planner, published as if it had one)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import trial_queue as Q  # noqa: E402


def test_a_version_is_a_commit_a_label_and_its_extra_arguments():
    assert Q.spec("0e3763a") == {"label": "0e3763a", "commit": "0e3763a", "extra": []}
    assert Q.spec("stream=0e3763a:--view=stream") == {"label": "stream", "commit": "0e3763a", "extra": ["--view", "stream"]}


def test_a_trial_whose_planner_never_thought_does_not_count(tmp_path):
    (tmp_path / "Rook").mkdir()
    rep = tmp_path / "Rook" / "report.json"
    rep.write_text(json.dumps({"mind": {"thoughts": 0, "errors": 113}}))
    assert not Q.valid(tmp_path)
    rep.write_text(json.dumps({"mind": {"thoughts": 63}}))
    assert Q.valid(tmp_path)
    rep.write_text(json.dumps({"acts": 10}))                     # (a body with no planner asked)
    assert Q.valid(tmp_path) and not Q.valid(tmp_path / "none")


def test_a_server_that_lists_its_models_but_gives_no_completion_does_not_answer():
    assert not Q.answers("http://127.0.0.1:9/v1/chat/completions")
