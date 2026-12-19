"""Out of a pocket (rl/site.py way_out): someone standing in the way out is no wall (#365, the loop hunt on qa: its
workbench put down north of it, Mira standing south in the one gap left, the pocket read as shut - the bench dug back
up to get out, put down again, 130 times on one tile)."""

from nexel_agent.rl.actions import GROUND_CH, STEP, tool_for
from nexel_agent.rl.chars import AGENT, ITEMS, VIEW_R, WATER, YOU
from nexel_agent.rl.site import way_out

GROUND = GROUND_CH - {WATER, ITEMS}
N = 2 * VIEW_R + 1


def corridor(mid: str) -> dict:
    """It stands in a one-tile corridor walled (%) both sides, shut north by its bench (&), its south open to the edge
    of the view, `mid` on the tile two south of it."""
    rows = [["%"] * N for _ in range(N)]
    for y in range(VIEW_R, N):
        rows[y][VIEW_R] = "."
    rows[VIEW_R - 1][VIEW_R] = "&"
    rows[VIEW_R][VIEW_R] = YOU
    rows[VIEW_R + 2][VIEW_R] = mid
    return {"self": {"x": 0, "y": 0}, "grid": ["".join(r) for r in rows]}


def test_the_corridor_open_to_the_edge_of_view_is_no_pocket():
    assert way_out(corridor("."), GROUND, set(), STEP, tool_for) is None


def test_someone_standing_in_the_way_out_is_no_wall():
    """A body on a tile stands on ground: the way goes on past it (it walks by, or waits for it), nothing is dug."""
    assert way_out(corridor(AGENT), GROUND, set(), STEP, tool_for) is None



def test_the_build_never_digs_up_the_bench_it_just_put_down_for_its_bed():
    """The qa run's own view (#365), read off the game's stream at the step that looped: its hut's east wall west of
    it, a bush and flowers east, the bench it just put down north, Mira standing three tiles south. The bed is made
    at the bench; the bench was dug back up to get out of a pocket that was never shut."""
    import json
    from pathlib import Path
    from nexel_agent.rl.actions import to_command
    from nexel_agent.rl.core import PACK
    from nexel_agent.rl.social import SocialMemory
    from rl_kit import idx
    d = json.loads((Path(__file__).parent / "qa365_bench.json").read_text())
    social = SocialMemory("Rook", PACK)
    social.home, social.home_at = tuple(d["home"]), (tuple(d["home_at"][0]), d["home_at"][1])
    social.up_laid |= {tuple(c) for c in d["up_laid"]}
    assert to_command(idx("build"), d["obs"], "N", social, None) == ("craft", {"recipe": "bed"})
