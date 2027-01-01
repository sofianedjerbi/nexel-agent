"""live.py's choice line (LiveBody._chosen, #158): the policy chooses among its own acts (CALM unless a being struck
it), the planner's drive and a gather or craft goal's skill take over, unless it is under attack; the body's own acts
(a meal, sleep, armour, a pile at its feet, a blow back) stand over both."""

from types import SimpleNamespace

import numpy as np
import pytest

from nexel_agent.rl import live
from nexel_agent.rl.encode import ACTIONS
from nexel_agent.rl.project import BUILD, LOOKS, PURSUE, UNASKED

STEP = next(k for k, a in enumerate(ACTIONS) if a[0] == "step")
EAT = next(k for k, a in enumerate(ACTIONS) if a[0] == "eat")
CRAFT = next(k for k, a in enumerate(ACTIONS) if a[0] == "craft")


class Policy:
    """Chooses `pick` whatever the mask, and keeps the mask it was given."""
    def __init__(self, pick):
        self.pick, self.mask = pick, None

    def act(self, enc, rng, mask):
        self.mask = mask
        return self.pick


def body(monkeypatch, pick, *, hurt=0.0, hitter=None, goal=None, drive=None):
    """A LiveBody with no game and no model: its policy chooses `pick`; its mind's drive returns `drive` (None: the
    choice as it came) for its goal; every act legal but the looks (legal only when a search asks a way)."""
    monkeypatch.setattr(live, "legal", lambda obs, facing, social, goal: ~LOOKS)    # (no search asking a way: #362)
    monkeypatch.setattr(live, "encode", lambda *a, **k: {})
    b = live.LiveBody.__new__(live.LiveBody)
    b.a, b.pol, b.rng = SimpleNamespace(mask=True), Policy(pick), np.random.default_rng(0)
    b.facing, b.last, b.last_ok, b.hurt = "S", 0, 0.0, hurt
    b.social = SimpleNamespace(flags=lambda obs: None, people_flags=lambda obs, n: None,
                               began_flags=lambda obs, n: None, hitter=lambda obs: hitter)
    b.ledger, b.project, b.draft = SimpleNamespace(done=set()), None, None
    b.brain = SimpleNamespace(seen=None)
    b.brain.see = lambda obs, body, enc, mask, i: setattr(b.brain, "seen", mask)
    b.mind = None if goal is None and drive is None else SimpleNamespace(
        goal=goal, building=False, build_words=None,
        drive=lambda project, i, mask, under, obs, social, g: (i if drive is None else drive, g))
    b.stats, b.reactions, b.own = {"decisions": 0}, {}, {}
    b.now = SimpleNamespace(did=lambda name: None)
    return b


def chosen(b):
    i, _, _ = b._chosen({"self": {}})
    return i


GATHER = SimpleNamespace(kind="gather")


def unasked(mask):
    return [ACTIONS[k] for k in range(len(ACTIONS)) if mask[k] and ACTIONS[k][0] in UNASKED]


def test_unstruck_the_policy_never_chooses_to_craft_place_or_dig(monkeypatch):
    b = body(monkeypatch, STEP)
    chosen(b)
    assert unasked(b.pol.mask) == [] and b.pol.mask[STEP] and b.pol.mask[EAT], \
        f"unasked left legal: {unasked(b.pol.mask)}"


@pytest.mark.parametrize("hitter", [None, "Mira"])
def test_only_a_blow_from_a_being_lifts_calm(monkeypatch, hitter):
    b = body(monkeypatch, STEP, hurt=2.0, hitter=hitter)     # (hp lost: to a being near, or to hunger, fire, a fall)
    chosen(b)
    assert bool(b.pol.mask[CRAFT]) == (hitter is not None), f"hitter {hitter}: craft legal {bool(b.pol.mask[CRAFT])}"


def test_a_gather_goals_skill_takes_over_a_step(monkeypatch):
    assert chosen(body(monkeypatch, STEP, goal=GATHER)) == PURSUE


@pytest.mark.parametrize("hurt, hitter", [(2.0, None), (0.0, "Mira")])
def test_under_attack_the_skill_does_not_take_over(monkeypatch, hurt, hitter):
    i = chosen(body(monkeypatch, STEP, hurt=hurt, hitter=hitter, goal=GATHER))   # (hit now, or its hitter near)
    assert i == STEP, f"hurt {hurt}, hitter {hitter}: chose {ACTIONS[i]}"


def test_the_planners_build_takes_over_a_step(monkeypatch):
    assert chosen(body(monkeypatch, STEP, goal=SimpleNamespace(kind="build"), drive=BUILD)) == BUILD


@pytest.mark.parametrize("goal, drive", [(GATHER, None), (SimpleNamespace(kind="build"), BUILD)])
def test_its_own_meal_stands_over_the_drive_and_the_skill(monkeypatch, goal, drive):
    i = chosen(body(monkeypatch, EAT, goal=goal, drive=drive))
    assert i == EAT, f"goal {goal.kind}: chose {ACTIONS[i]}"


@pytest.mark.parametrize("goal", [None, GATHER])
def test_the_brain_feed_shows_what_the_policy_chose_among(monkeypatch, goal):
    b = body(monkeypatch, STEP, goal=goal)                   # (unstruck: CALM; a gather goal: its own acts or the skill)
    chosen(b)
    shown = [ACTIONS[k] for k in range(len(ACTIONS)) if b.brain.seen[k] and not b.pol.mask[k]]
    assert (b.brain.seen == b.pol.mask).all(), f"shown legal, not the policy's: {len(shown)}, e.g. {shown[:3]}"


def test_the_minute_report_tallies_its_own_acts_by_kind_and_how_often_they_stood(monkeypatch):
    b = body(monkeypatch, EAT, goal=GATHER)                   # (a meal over the gather goal's skill: it stands)
    chosen(b)
    chosen(b)
    b.pol.pick = STEP                                         # (a step: no own act, nothing tallied)
    chosen(b)
    b.mind = None
    b.pol.pick = EAT                                          # (no goal: a meal over nothing)
    chosen(b)
    b.crafts, b.social_done, b.loops, b.fails_by = set(), set(), {}, {}
    b.stats.update(acts=0, fails=0, idle=0)
    own = b.report({}, "eat")["own"]
    assert own == {"eat": [3, 2]}, f"own tally: {own}"
