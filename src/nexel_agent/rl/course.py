"""The mind's side of the goal it set (rl/mind.py): a promise made its goal (commit), the goal judged as the sim judges
it (track), its asks put on the record as it says them (speak), and its end told back and tallied (end). A mixin of
rl/mind.py's Mind (its state: goal, goal_at, pack, tick, where, stats, now, agenda, tried, ended, salient)."""

import time

from nexel_worlds.sim.constants import sec
from .facts import dist, people
from .goals import Goal, account, judge

PROMISE = sec(120)         # a promise to hand something over is kept within this, or broken


def goal_text(g: Goal) -> str:
    return "" if g.kind == "free" else " ".join(str(p) for p in (g.kind, g.item, g.person and f"(with {g.person})") if p)


class Course:
    def track(self, obs: dict, results: list, got_from: dict):
        """Judges the goal as the sim does (rl/goals.py judge; the time and count are the planner's own). When it ends, done or not, the goal is
        free again, as in training, and the planner thinks at once, told how it went."""
        g, tick = self.goal, obs.get("tick", self.tick)
        if g.kind == "free":
            return
        p = next((b for b in people(obs) if b.get("name") == g.person), None)
        done = judge(g, tick, lambda k: self.pack.get(k, 0), results, got_from, dist(p) if p else 99.0, p and p.get("id"))
        if done or tick >= g.until:
            self.end(g, account(g, tick, "done" if done else "timed out, not done"), kept=bool(done), done=bool(done))

    def commit(self, to: str, item: str, n: int = 1):
        """Its own line promised `to` the item (rl/acts.py): the promise is its goal now, a give with a deadline. Kept
        or broken, it goes on the record with that person (rl/now.py), as their gifts and blows do."""
        if self.goal.promise:
            self.end(self.goal, "set aside for another promise", kept=False)
        g = Goal("give", item, to, self.tick, self.pack.get(item, 0), until=self.tick + PROMISE)
        g.seen, g.promise = self.where.get(to), True
        self.goal, self.goal_at = g, time.monotonic()
        self.stats["promises"] = self.stats.get("promises", 0) + 1

    async def speak(self, voice, line: str):
        """Its own line, through the one speaker. Said to the person of an ask goal, it is the ask: on the record, as
        the body's own asks are (live trial 4: 25 lines asking Mira for wood went unrecorded, the goal read 'you have
        not asked yet', and it asked again 96 plans running)."""
        g = self.goal
        r = await voice.speak(line, g.person)
        if r is not None and g.kind == "ask" and g.item and g.person:
            g.asked += 1
            self.now.ask(self.name, g.person, g.item)
        return r

    def end(self, g: Goal, how: str, kept: bool = False, done: bool = False):
        """The goal ended, `how` told back ("4 s of 180 s, done"); `done`, whether it was (live trial 5: read from how
        it began, every goal tallied "0 of 27" though done, and the agenda never took one up)."""
        if g.promise:
            self.now.remember(g.person, "you kept a promise to them" if kept else "you broke a promise to them")
            how += "; it was a promise"
        self.ended = f"{goal_text(g)}: {how}"
        if done:
            self.agenda.taken_up(g)
        if g.kind != "free":                                    # (how each goal it set went, this session)
            tally = self.tried.setdefault(goal_text(g), [0, 0])
            tally[0] += 1
            tally[1] += done
        self.goal, self.goal_at, self.salient = Goal(start=self.tick), time.monotonic(), True
