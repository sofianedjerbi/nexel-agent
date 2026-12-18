"""Live play acts on the policy's most likely legal action (#298): the first strike on Mira in the confirm session was a
plain `attack` drawn from the tail of the distribution (craft_workbench 0.78 the frame before). Sampling stays in
training and eval (MaskablePPO, rl/vec.py); live, a draw happens only with --sample."""

from pathlib import Path

import numpy as np

from nexel_agent.rl.args import parser
from nexel_agent.rl.live import LiveBody

ROOK = Path(__file__).resolve().parents[1] / "models" / "rook.npz"


def _picks(argv) -> set:
    body = LiveBody(parser(ROOK, "").parse_args(argv))
    body.pol.logits = lambda obs: np.array([0.0, 2.0, 1.5, 3.0], np.float32)     # (index 3 most likely, but illegal)
    mask = np.array([True, True, True, False])
    return {body.pol.act({}, body.rng, mask) for _ in range(300)}


def test_live_play_takes_the_most_likely_legal_action_every_time():
    assert _picks([]) == {1}


def test_sample_draws_from_the_legal_distribution_for_experiments():
    picks = _picks(["--sample", "--seed", "3"])
    assert picks <= {0, 1, 2} and len(picks) > 1, picks
