"""Each item refused at a cell is counted on its own, from its own stand (#275, #281): a dig and a place, a bed and a
bench out of range, refused there in turn, are each bounded, and none takes another's stand or count."""

from nexel_agent.rl.social import REFUSED, SocialMemory, refused

def _place(s, item, code="bad_target", stand=(4, 6), z=None):
    s.achieved("place", {"x": 4, "y": 5, "item": item, **({"z": z} if z is not None else {})}, False, 0, 99.0, code=code, why="no", stand=stand)


def _dig(s, ok=False):
    s.achieved("dig", {"x": 4, "y": 5, "z": 2}, ok, 0, 99.0, **({"cell": (4, 5, 2)} if ok else {"code": "cannot_dig", "why": "water over it"}), stand=(4, 6))


def test_a_bench_out_of_range_lends_no_stand_to_the_bed_refused_there():
    """#281: a bed refused REFUSED times, then a bench refused out of range from (4, 8): the entry's stand was the cell's,
    and the bed read as tried again from any other stand."""
    s = SocialMemory("Rook", ("plank",))
    for _ in range(REFUSED):
        _place(s, "bed")
    _place(s, "workbench", code="out_of_range", stand=(4, 8))
    assert refused(s, 4, 5, None, 0, (4, 6), items=("bed",)) and refused(s, 4, 5, None, 0, None, items=("bed",)), str(s.refused)
    assert not refused(s, 4, 5, None, 0, (4, 8), items=("workbench",)), str(s.refused)


def test_an_item_out_of_range_counts_from_its_own_stand_whatever_another_did():
    """A bench refused out of range from (4, 8) and a bed from (4, 9), in turn: each counts from its own stand."""
    s = SocialMemory("Rook", ("plank",))
    for _ in range(REFUSED):
        _place(s, "workbench", code="out_of_range", stand=(4, 8))
        _place(s, "bed", code="out_of_range", stand=(4, 9))
    assert refused(s, 4, 5, None, 0, (4, 8), items=("workbench",)) and refused(s, 4, 5, None, 0, (4, 9), items=("bed",)), str(s.refused)
    assert not refused(s, 4, 5, None, 0, (4, 9), items=("workbench",)) and not refused(s, 4, 5, None, 0, (4, 8), items=("bed",)), str(s.refused)
    _place(s, "workbench", code="out_of_range", stand=(4, 7))     # (from another stand: counted anew there)
    assert not refused(s, 4, 5, None, 0, (4, 7), items=("workbench",)) and refused(s, 4, 5, None, 0, (4, 9), items=("bed",)), str(s.refused)


def test_a_dig_and_a_place_refused_in_turn_at_one_cell_each_reach_refused():
    """#281: a dig refused and a place refused in turn at one cell restarted each other: tried for ever."""
    s = SocialMemory("Rook", ("plank",))
    for _ in range(REFUSED - 1):
        _dig(s); _place(s, "plank", z=2)                  # noqa: E702
    assert not refused(s, 4, 5, 2, 1, items=("dig",)) and not refused(s, 4, 5, 2, 1, items=("plank",)), str(s.refused)
    _dig(s)
    assert refused(s, 4, 5, 2, 1, items=("dig",)) and not refused(s, 4, 5, 2, 1, items=("plank",)), str(s.refused)
    _place(s, "plank", z=2)
    assert refused(s, 4, 5, 2, 1, items=("plank",)) and refused(s, 4, 5, 2, 1, items=("dig",)), str(s.refused)


def test_a_cell_dug_drops_the_dig_refused_there_and_keeps_the_place():
    """The dig-ok drop (#263, #272) takes the dig's tries only: a place refused there stays refused, and once only the dig
    was refused the cell is free."""
    s = SocialMemory("Rook", ("plank",))
    for _ in range(REFUSED):
        _dig(s); _place(s, "plank", z=2)                  # noqa: E702
    _dig(s)
    _dig(s, ok=True)
    assert not refused(s, 4, 5, 2, 1, items=("dig",)) and refused(s, 4, 5, 2, 1, items=("plank",)), str(s.refused)
    t = SocialMemory("Rook", ("plank",))
    for _ in range(REFUSED):
        _dig(t)
    _dig(t, ok=True)
    assert not refused(t, 4, 5, 2, 1) and (4, 5, 2) not in t.refused, str(t.refused)


def test_a_dig_refused_and_then_done_leaves_the_place_refused_there_in_its_own_words():
    """#283's review: a cannot_dig rebuilt the whole entry as the dig's: a plank refused 'too low' there was then told
    to the planner in the dig's words ('water over it', 3 times), and once dug as no refusal at all."""
    s = SocialMemory("Rook", ("plank",))
    s.achieved("place", {"x": 4, "y": 5, "z": 2, "item": "plank"}, False, 7, 99.0, code="bad_target", why="too low", stand=(4, 6))
    for _ in range(REFUSED):
        _dig(s)
    e = s.refused[(4, 5, 2)]
    assert (e["item"], e["why"], e["n"], e["at"]) == ("plank", "too low", 1, 7) and refused(s, 4, 5, 2, 1, items=("dig",)), str(e)
    _dig(s, ok=True)
    e = s.refused[(4, 5, 2)]                              # (what home.refusals tells the planner: the plank's own line)
    assert (e["item"], e["why"], e["n"], e["tries_by"]) == ("plank", "too low", 1, {"plank": 1}), str(e)


def test_a_bed_held_for_someone_stays_held_through_a_dig_refused_there():
    """#283's review: a bed refused for someone standing there is held till they go (see()); one cannot_dig at the cell
    wiped the hold: the bed was sent again under them."""
    s = SocialMemory("Rook", ("plank",))
    s.achieved("place", {"x": 4, "y": 5, "z": 2, "item": "bed"}, False, 0, 99.0, code="occupied", why="someone is standing there", stand=(4, 6))
    s.refused[(4, 5, 2)]["held"] = True                   # (see(): its tile shows someone on it)
    _dig(s)
    e = s.refused[(4, 5, 2)]
    assert e.get("held") and e.get("code") == "occupied" and refused(s, 4, 5, 2, 1, items=("bed",)), str(e)


def test_the_mine_digs_a_cell_where_only_a_place_was_refused():
    """#283's review: the mine read any item's refusals at a cell (items=None): a plank refused REFUSED times on an ore's
    cell made the mine pass the ore by. It reads the dig's own."""
    from nexel_agent.rl.core import SimEnv
    from nexel_agent.rl.mine import mine
    env = SimEnv(ep_ticks=10 ** 6, roam=0, rivals=0)
    env.reset(5)
    obs = env.look()
    s, me = env.social, obs["self"]
    z = me.get("z", 0)
    me.setdefault("inventory", {})["pickaxe"] = 1
    obs["ores"] = [{"dx": 0, "dy": 1, "z": z, "ore": "copper_ore"}, {"dx": 1, "dy": 0, "z": z, "ore": "copper_ore"}]
    dirs = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
    for _ in range(REFUSED):
        s.achieved("place", {"x": me["x"], "y": me["y"] + 1, "z": z, "item": "plank"}, False, 0, 99.0, code="bad_target", why="no", stand=(me["x"], me["y"]))
    tool, args = mine(obs, "copper_ore", s, dirs)
    assert (tool, args["dir"]) == ("dig", "S"), str((tool, args, s.refused))
