"""#194's retrain batch: what a worker (a furnace, a campfire) makes over time, in the reward and the skill. A work
going is waited out by the body's own choice, not an empty take each decision; what its own worker holds is not
progress lost; an ingot, bread or cooked meat taken out is a first craft, and the body's frozen slot for it lights."""

from types import SimpleNamespace

from nexel_worlds.sim.constants import TICK_HZ

from nexel_agent.rl import vocab, works
from nexel_agent.rl.achieve import ACHIEVEMENTS, DEEP, KNOWN, Ledger
from nexel_agent.rl.goals import Goal, Goals
from nexel_agent.rl.progress import potential
from nexel_agent.rl.works import WORKED

INGOT = WORKED["iron_ingot"]
ORE, N = next(iter(INGOT.inputs.items()))
AT = (3, 4)
GOING = {"in": {ORE: N}, "out": {}, "fuel": {"wood": 1}, "burn": 1, "left": 6.0, "told": 100}


def test_a_work_going_is_the_bodys_wait_until_it_is_due():
    """#194 (1): at work, the skill gave an empty take each decision (~30 an ingot). While the game's state says the
    work goes, no step: the body chooses (its works event wakes it); once due with nothing heard, a take."""
    due = 100 + 6.0 * TICK_HZ
    assert works.step(INGOT, {}, GOING, AT, True, 100) is None
    assert works.step(INGOT, {}, GOING, AT, True, due - 1) is None
    assert works.step(INGOT, {}, GOING, AT, True, due) == ("take", {"x": 3, "y": 4})
    assert works.step(INGOT, {}, GOING, AT, True) == ("take", {"x": 3, "y": 4})      # (no tick: as before)
    made = {**GOING, "in": {}, "out": {"iron_ingot": 1}, "left": None, "told": 130}
    assert works.step(INGOT, {}, made, AT, True, 130) == ("take", {"x": 3, "y": 4})  # (made: taken out at once)


def test_the_state_heard_or_answered_keeps_the_tick_it_was_told_at():
    social = SimpleNamespace()
    works.told(social, {"x": 3, "y": 4}, {"in": {ORE: N}, "left": 6.0}, 250)
    assert social.works[AT]["told"] == 250 and social.works[AT]["left"] == 6.0
    obs = {"tick": 300, "self": {"x": 0, "y": 0}, "events": [{"type": "works", "dx": 3, "dy": 4, "works": {"out": {"iron_ingot": 1}}}]}
    works.heard(social, obs)
    assert social.works[AT] == {"out": {"iron_ingot": 1}, "told": 300}


def test_what_its_own_worker_holds_is_not_progress_lost():
    """#194 (2): the potential read the pack only, so storing the ore lowered it and the take paid it back: a cost at
    the moment of the store. Ore in its own furnace counts as the pack's."""
    def goals(pack, inside):
        g = Goals.__new__(Goals)
        g.a = SimpleNamespace(inventory=dict(pack))
        g.sim = SimpleNamespace(works_said=lambda x, y: {"in": dict(inside), "out": {}} if (x, y) == AT else {})
        g.worked = {AT} if inside else set()
        return g
    g = Goal("craft", "iron_ingot")
    assert potential(g, goals({ORE: N, "wood": 2}, {}).held(), lambda s: True, 5) == 0.0     # (set with the ore in the pack)
    assert potential(g, goals({"wood": 2}, {ORE: N}).held(), lambda s: True, 5) == 0.0      # (stored in its furnace: no loss)
    assert potential(g, {"wood": 2}, lambda s: True, 5) < 0.0                                 # (the pack alone read a loss)


def test_an_ingot_taken_out_of_a_worker_is_a_first_craft_as_deep_as_it_is():
    """#194 (3): ingots, bread and cooked meat are no recipes, so a take unlocked nothing and the frozen craft_ingot
    slot never lit. A worker's take of what it made pays as a first craft; a chest's take of the same does not."""
    led = Ledger()
    assert "craft_iron_ingot" in ACHIEVEMENTS and DEEP["iron_ingot"] >= 1.0
    assert not {f"collect_{k}" for k in WORKED} & set(ACHIEVEMENTS)                  # (made, not collected: paid once)
    r = led.result("take", {"x": 3, "y": 4}, {"ok": True, "works": {}, "took": {"iron_ingot": 1}})
    assert r == DEEP["iron_ingot"] and "craft_iron_ingot" in led.done and "iron_ingot" in led.crafted
    assert led.result("take", {"x": 3, "y": 4}, {"ok": True, "works": {}, "took": {"iron_ingot": 1}}) == 0.0   # (once)
    other = Ledger()
    assert other.result("take", {"x": 3, "y": 4}, {"ok": True, "chest": {}, "took": {"iron_ingot": 1}}) == 0.0
    for frozen in ("craft_ingot", "craft_bread", "craft_cooked_meat"):
        assert frozen in vocab.KNOWN and vocab.now(frozen) in KNOWN, frozen
