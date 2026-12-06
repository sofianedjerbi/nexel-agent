"""The planner's own notes (rl/notes.py): written in its words, shown back numbered, forgotten by number, a few kept."""

from nexel_agent.rl.notes import LONG, MOST, Notes


def test_a_note_is_kept_shown_and_forgotten_by_its_number():
    n = Notes()
    assert n.line() is None
    n.write("Mira gave me wood at the river")
    n.write("coal in the cliff east of home")
    n.write("coal in the cliff east of home")                    # (the same again: kept once)
    line = n.line()
    assert "note 1: Mira gave me wood at the river" in line and "note 2: coal in the cliff east of home" in line
    n.write("", forget=[1])
    assert [e["text"] for e in n.saved()] == ["coal in the cliff east of home"]


def test_only_the_newest_are_kept_and_each_short_and_a_save_reads_back():
    n = Notes()
    for k in range(MOST + 3):
        n.write(f"note {k} " + "x" * 200)
    assert len(n.saved()) == MOST and n.saved()[-1]["text"].startswith(f"note {MOST + 2}")
    assert all(len(e["text"]) <= LONG for e in n.saved())
    assert Notes(n.saved()).saved() == n.saved()
    n.write(None, forget="1")                                     # (a model's odd answer: nothing breaks)
    assert len(n.saved()) == MOST
