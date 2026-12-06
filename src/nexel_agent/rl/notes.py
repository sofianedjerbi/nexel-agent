"""The planner's own notes: what it chose to remember, in its own words - who was kind, where the coal was, what it
promised. Written by the model when it thinks (its JSON's "note"), shown back in its facts, numbered, the newest last;
it forgets one by its number ("forget") when it is no longer true. A few at most, the oldest let go first, kept in
memory.json across sessions. What to note, and when, is the model's call: nothing here picks one."""

import time

MOST = 8                    # notes kept, the newest
LONG = 100                  # characters a note keeps


class Notes:
    def __init__(self, saved=()):
        self.items = [dict(e) for e in saved if isinstance(e, dict) and str(e.get("text") or "").strip()]

    def write(self, note, forget=()):
        """The model's answer: the notes numbered in `forget` (as the facts showed them) dropped, then `note` kept."""
        gone = {int(n) for n in (forget if isinstance(forget, list) else []) if str(n).strip().isdigit()}
        self.items = [e for i, e in enumerate(self.items, 1) if i not in gone]
        text = " ".join(str(note or "").split())[:LONG]
        if text and text.lower() not in {e["text"].lower() for e in self.items}:
            self.items = (self.items + [{"text": text, "at": round(time.time())}])[-MOST:]

    def saved(self) -> list:
        return self.items

    def line(self) -> str | None:
        """The facts line, or None with no notes."""
        if not self.items:
            return None
        now = time.time()
        return "Your notes, yours to keep or forget by number: " + "; ".join(
            f"note {i}: {e['text']} ({(now - e['at']) / 60:.0f} min ago)" for i, e in enumerate(self.items, 1)) + "."   # (not
        #   '1. 9 wood for the roof': '1. 9 tiles E' was read as place 9, #222)
