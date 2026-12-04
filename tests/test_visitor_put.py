"""The scripted visitor is put only where a body can stand (tools/rl_social_soak.py put, #231): a dev teleport does not
check, and a visitor left on a tree had the player step into her tile 2,243 times."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rl_social_soak as V  # noqa: E402


class Fake:
    def __init__(self, ground):
        self.ground, self.at, self.events = ground, None, [[{"type": "say", "from": "Rook", "text": "hi"}], []]

    async def request(self, op, **kw):
        self.at = (kw["x"], kw["y"])
        return {"ok": True}

    async def observe(self):
        return {"self": {"standing_on": self.ground.get(self.at, "grass")}, "events": self.events.pop(0) if self.events else []}


def test_a_visitor_put_on_a_tree_goes_to_the_next_tile_and_keeps_what_it_heard():
    c = Fake({(5, 5): "grass+tree"})
    heard = asyncio.run(V.put(c, {"tree": True, "flower": False}, 5, 5))
    assert c.at == (6, 5) and heard == [{"type": "say", "from": "Rook", "text": "hi"}]


def test_a_tile_with_nothing_solid_on_it_is_kept():
    c = Fake({(5, 5): "grass+flower"})
    asyncio.run(V.put(c, {"tree": True, "flower": False}, 5, 5))
    assert c.at == (5, 5)
