"""The LLM layer over a learned body: now and then (when it asked to think again, or at once when something happens to it: spoken
to, asked, hit, given something) one small local model is given the facts - what is happening to it now (the same
text the words get: rl/voice.py Now), what it carries, its own standing aims and how far it is from each, the goal it
is on and since when, what happened between it and each person (outcomes only) - and answers with JSON: the next goal
for the policy, who with, what item, a line to say, its aims, who it calls an ally, what someone told it a thing
takes (the game's own recipes it reads itself; a person is who it asks for the rest), a note of its own; aims, allies,
the records, what it was told and its notes (rl/notes.py) are kept in memory.json across sessions. Whether to do what someone asks, to refuse, to team up or to
break off is the model's call from those facts; nothing here says what to do when. The policy pursues the goal and
answers danger by itself, at its own pace (rl/live.py)."""

import json
import re
import time
from pathlib import Path

from nexel_worlds.sim.constants import sec
from nexel_worlds.tiles import FOOD
from .facts import Attack, Give, Say, can_make, dist, events, named, needs, people, short
from .actions import BLOCK_NAME
from .agenda import Agenda
from .notes import Notes
from .building import BUILD, Building
from .goals import KINDS, Goal, account, judge, whole
from .pursue import DROPS
from .works import FUEL, MAKES, WORKED
from . import home, mine, pile, site, siting, social as memory
from .now import Now
from .voice import CHAT_STYLE, THOUGHT_TOKENS

PROMISE = sec(120)         # a promise to hand something over is kept within this, or broken
THINK_S = 20.0             # (till it first says when to think again: its think_in; rl/voice.py MODEL)
PERSON_KINDS = ("give", "ask", "stay", "help", "avoid")    # goals that are with a person
HOME = "home"               # an aim that is no item: its home, what it takes its lacks (rl/home.py)
GOALS_DOC = (f"Goals: gather (an item; an ore is dug where you stand), craft (an item; once you have a home, the ore it takes is mined by it; an ingot or cooked food is smelted or cooked over time: the ore or the food, and {' or '.join(FUEL)} to burn, put in a furnace or a campfire and taken out once made), give (an item, to a person), ask (a person, for an item), "
             "stay (with a person), help (a person, in a fight), avoid (a person), build (what you describe in "
             "\"build\": a home, a tower of up to 3 storeys, a round house or a walled yard, a home dug underground, a "
             "garden; its roof flat, gabled or domed, of shingles, planks, stone or earth; once your home stands, "
             "another build named is set beside it - the body lays it all, making what it lacks), home (back to your "
             "home: the body walks there, finishes what it lacks and lies in its bed, where you wake after dying; a build alone ends once laid), fetch (back to where you fell, your things taken up), store (an item into the chest laid in your home: n of it, or all of it; a build that lacks something takes it back out), free (no goal). Change it "
             "whenever you see fit: a goal you leave before it is done is kept, set aside, in your facts")
def item_name(s) -> str:
    """An item as the game spells it ("Stone Block" is stone_block)."""
    return str(s or "").strip().lower().replace(" ", "_")


def goal_text(g: Goal) -> str:
    return "" if g.kind == "free" else " ".join(str(p) for p in (g.kind, g.item, g.person and f"(with {g.person})") if p)


class Mind(Building):
    def __init__(self, name: str, persona: str, model_url: str, http, path: Path, now: Now | None = None):
        self.name, self.persona, self.url, self.http, self.path = name, persona, model_url, http, Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)      # (its notes, thoughts and timings go there)
        mem = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.aims = list(mem.get("aims", []))                  # what it wants to own or build, its own choice
        self.agenda = Agenda(mem.get("agenda", []))            # goals set aside, kept across sessions too
        self.notes = Notes(mem.get("notes", []))               # what it chose to remember, in its own words
        self.told = dict(mem.get("told", {}))                  # item: what a person told it that takes, in their words
        self.now = now or Now(name)       # (what is happening to it: fed by the live body; it keeps the records)
        self.relations = self.now.relations                  # name: {ally, record}
        self.relations.update(mem.get("people", {k: v for k, v in mem.items() if k not in ("aims", "told", "home", "home_at")}))
        self.home = tuple(mem["home"]) if mem.get("home") else None   # where its home is (the body chose it: rl/home.py)
        at = mem.get("home_at")                                  # (its land's level, read off its own footprint: #213 -
        self.home_at = ((tuple(at[0]), at[1]) if at else None)   # a stone roof laid reads as land after a restart)
        self.social, self.home_back, self.home_read = None, False, None   # (the body's memory, live.py hands it: its home handed back once)
        self.goal, self.goal_at, self.think_s, self.starving = Goal(), time.monotonic(), THINK_S, False
        self.tick, self.pack, self.ended = 0, {}, ""     # (the game's tick and the pack, last seen; how the last goal went)
        self.where: dict = {}             # each person: where last seen (rl/social.py SocialMemory.where, live.py hands it)
        self.last, self.salient, self.busy = 0.0, False, False
        self.to_say: str | None = None
        self.tried: dict = {}                # goal text: [set, done] this session
        self.building, self.build_words = False, None   # its home being laid, the planner's call (steer); what, in words
        self.build_end = ""                  # why the building ended, till the next facts grade the home and tell it
        self.names: dict = {}
        self.asks = ""                   # an ask open now, with what it carries of that item
        self.log = self.path.with_name("mind.jsonl")   # each thought: the facts it got, what it answered
        self.voice = None                                 # (rl/voice.py: the one model, chat lines first)
        self.stats = {"thoughts": 0, "said": 0, "errors": 0, "goals": {}}

    def see(self, obs: dict):
        """Something that happened to it (spoken to - unless the voice answers -, given, hit, an ally hit) thinks at once."""
        self.keep_home()
        me, self.tick, self.pack = self.name, obs.get("tick", self.tick), dict((obs.get("self") or {}).get("inventory") or {})
        for ev in events(obs):
            match ev:
                case Say(src=who):
                    mine = self.voice is None
                case Give(src=who, to=to):
                    mine = to == me
                case Attack(by=who, target=tgt):
                    mine = tgt == me or tgt in self.relations
                case _:
                    continue
            self.salient |= mine and bool(who and who != me)
        starving = (obs.get("self") or {}).get("hunger", 1) <= 0 and not any(k in FOOD for k in self.pack)   # (the game's
        self.salient |= starving and not self.starving           # starving, nothing to eat: think now)
        self.starving = starving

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

    def due(self) -> bool:                                     # (when it asked to think again; at once when spoken to, hit...)
        return not self.busy and (self.salient or time.monotonic() - self.last >= self.think_s)

    def facts(self, obs: dict) -> str:
        """What is happening now (rl/voice.py Now: the same text the words get, the pack in it), then the planner's own:
        its aims and what each takes (the game's recipes: facts.needs), the goal, what it could make, what people told
        it, an open ask, the people it knows who are not here."""
        me = obs["self"]
        have, known = me.get("inventory", {}), self.now.items
        self.home_read = home.reading(obs, self.home, self.social) if self.home else None    # (what it is told of its home: the brain view shows it)
        self.built()
        close = sorted((sum(short(r, have).values()), name) for name, r in MAKES.items() if name not in have)
        close = [f"{name} ({needs(name, obs, social=self.social)})" for miss, name in close if 0 < miss <= 2][:5]
        lines = [self.now.text(),
                 ("Your aims: " + "; ".join(f"{a} ({self.home_needs(obs) if a == HOME else self.aim_needs(a, obs, known, self.social)})" for a in self.aims) + "."
                  if self.aims
                  else "You have set yourself no aims yet."),
                 (f"Your goal now: {self.doing()}" + (f": {self.stands()[0]}." if self.doing() == BUILD else ".") if self.building else
                  f"Your goal now: {goal_text(self.goal)}: {account(self.goal, self.tick, have=self.pack.get(self.goal.item, 0))}; you think again in {self.think_s:.0f} s."
                  if self.goal.kind != "free" else "You have no goal now.")]
        lacks = self.lacks(have, {p.get("name") for p in people(obs)}, obs)
        if lacks:
            lines.append("What your aims lack, and who had it: " + "; ".join(lacks) + ".")
        if self.home_read:
            lines.append(home.told(obs, r=self.home_read))
        for line in (home.day(obs, self.home, self.social), pile.told(obs, self.social)):
            lines += [line] if line else []                    # (night coming; its things where it fell: rl/pile.py)
        if self.ended:
            lines.append(f"Your last goal: {self.ended}.")
        lines += [x for x in (self.agenda.line(), self.notes.line()) if x]     # (goals set aside; its own notes)
        lines += ["Your drawn build waits: it is laid only while your goal is build."] if self.waits() else []
        if getattr(self.social, "ready", None):          # (#273: drawn over the home it began; its call which to keep)
            lines.append(f"The build you described (\"{self.social.ready}\") is drawn and ready; your home stands as begun. "
                         "To build the drawing instead, your goal build with \"new_home\": true (this home is left), keeping \"build\" "
                         "as it is, or empty: other words are drawn anew.")
        lines += [x for x in (siting.told(obs, self.social), site.reach_told(obs, self.social), mine.told(obs, self.social, self.goal.item, self.goal.kind)) if x]   # (siting; what is out of reach; the mine)
        if self.tried:
            lines.append("Your goals so far, and how often done: " + "; ".join(
                f"{t}: {d} of {n}" for t, (n, d) in sorted(self.tried.items(), key=lambda kv: -kv[1][0])[:5]) + ".")
        made = list(me.get("craftable") or ())[:8]       # (the game's list: its recipes; the works, a smelt, a dish, it does not list)
        made += [k for k in can_make(have) if k in WORKED and k not in made]
        if made:
            lines.append("Your pack has enough to make: " + ", ".join(made) + ".")
        if close:
            lines.append("Things you could make with a little more: " + "; ".join(close) + ".")
        if self.told:
            lines.append("What people told you: " + "; ".join(f"{k} ({v})" for k, v in list(self.told.items())[-6:]) + ".")
        if self.asks:
            lines.append(self.asks + ".")
        here = {p.get("name") for p in people(obs)}
        self.names = {str(n).lower(): n for n in here | set(self.relations)}
        others = [n for n in self.relations if n not in here]
        if others:
            lines.append("People you know, not here: " + "; ".join(f"{n} ({self.now.person(n)})" for n in others[:6]))
        return "\n".join(lines)

    def lacks(self, have: dict, here: set, obs: dict | None = None) -> list:
        """Each input its aims lack (the game's recipes), with the people it knows had some (rl/now.py who_has: seen
        with it or gave it some), how far it trusts each and who owes whom, who of them is here, and what in sight gives
        it (the game's drops: a tree, wood). Facts only: whether to ask, trade or go and get it is the model's call."""
        out, seen = [], set("".join((obs or {}).get("grid") or []))
        aims = [a for a in self.aims if a in MAKES and not have.get(a)]
        for item, n in {k: n for a in aims for k, n in short(MAKES[a], have).items()}.items():
            had = [", ".join([p + (" (here)" if p in here else "")] + self.now.standing(p)) for p in self.now.who_has(item)[:2]]
            src = sorted({BLOCK_NAME[c].replace("_", " ") for c in set(DROPS.get(item, ())) & seen})   # (rope: no drop)
            land = sorted({BLOCK_NAME[c].replace("_", " ") for c in DROPS.get(item, ())})
            out.append(f"{n} {item} (" + ("; ".join(had) if had else "nobody you know had any")
                       + (f"; in sight, {' or '.join(src)} gives it" if src
                          else f"; none in sight: {' or '.join(land)} gives it" if land else "") + ")")
        return out[:4]

    def messages(self, obs: dict) -> list:
        sys_ = (f"You are {self.name}, a player in a survival sandbox game. Your character: {self.persona}\n"
                "Your body moves, eats what it carries, sleeps, puts on armour, picks up and fights back by itself; it gathers, crafts, places "
                "and digs only for the goal you set (with goal free it collects nothing): gather sends "
                "it to get an item from the land (it knows what gives what: a tree wood, a rock stone), craft to make one "
                "(it fetches what the recipe takes), ask to ask a person for one, give to hand one over. "
                f"{GOALS_DOC}. The other players know the game too: what a thing takes, where it is found; your line can ask them. "
                "Reply with JSON only: "
                '{"why": "one sentence first: what you want most now, and the quickest way to it from these facts", '
                '"aims": ["1 to 3 items you want to own or build, from your character (kept: repeat them, or change them)"], '
                '"goal": "gather|craft|give|ask|stay|help|avoid|build|home|fetch|store|free", "with": "a name you see, or empty", "item": "a game item name, or empty", "site": "with build or home and no home yet: the number of a place to build you were told", "new_home": true|false (true with build: leave your home and build a new one), "build": "the build you want, in your own words (what, how big, its roof, of what): drawn when you name it; your body lays it to the end, gathering what it takes, only while your goal is build; kept till you name another, or none to give it up; or empty", "say": "a short chat line or empty", "n": "gather only: how many more, 1 to 10000, counted from when you set it; empty keeps what runs; on a new goal, empty: no count", "minutes": "how long you give a gather, craft, give, ask, stay, help or avoid goal, 1 to 600, from now; empty keeps what runs; on a new goal, empty: until done or changed", "think_in": "seconds till you think again, 5 to 600 (empty: 20); you are woken anyway when spoken to, hit or given something", '
                '"relation_update": {"PERSON": {"ally": true|false}}, "note": "something worth remembering later, at most 8 words, or empty", "forget": [numbers of your notes no longer true], '
                '"learned": {"ITEM": {"by": "the other player who said it, by name", "what": "what they said it takes or where it is found, short"}} '
                '(only what another player said in these facts; what you know yourself is not learned: else {})}. '
                "The line you say, if any: " + CHAT_STYLE)
        return [{"role": "system", "content": sys_}, {"role": "user", "content": self.facts(obs) + "\n/no_think"}]

    async def think(self, obs: dict):
        self.busy, self.salient, self.last = True, False, time.monotonic()
        try:
            msgs = self.messages(obs)
            if self.voice is not None:
                out, timing = await self.voice.post(msgs, THOUGHT_TOKENS, words=False)
            else:
                r = await self.http.post(self.url, timeout=40, json={"model": "default_model", "messages": msgs,
                                                                     "max_tokens": THOUGHT_TOKENS, "temperature": 0.7})
                out, timing = r.json()["choices"][0]["message"]["content"] or "", {}
            with open(self.log, "a") as f:
                f.write(json.dumps({"t": round(time.time(), 1), "facts": msgs[1]["content"].removesuffix("\n/no_think"), "reply": out, **timing}) + "\n")
            self.apply(json.loads(re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", out, flags=re.S), re.S).group(0)))
            self.stats["thoughts"] += 1
        except Exception as e:                                 # (kept, with where: trial 7 lost 75 thoughts unseen)
            self.stats["errors"], self.think_s = self.stats["errors"] + 1, THINK_S    # (no thought: again soon)
            import traceback
            with open(self.log.with_name("mind_errors.log"), "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {type(e).__name__}: {e}\n{traceback.format_exc(limit=6)}\n")
        finally:
            self.busy = False

    def apply(self, d: dict):
        kind = str(d.get("goal", "free")).split()[0].lower() if d.get("goal") else "free"
        if self.building and kind not in ("build", "home", "store", "fetch"):
            self.stop_building("you set another goal")
        new_home = str(d.get("new_home")).lower() in ("true", "yes")
        fresh = (not self.building and kind in ("build", "home")) or (new_home and kind == "build")   # (a build chosen
        #   anew: after another goal, or a new home - not a store or fetch, not the same build reworded: #212)
        self.building = memory.building_again(self.social, self.body_goal(kind, item_name(d.get("item")) or None,
                                                                          whole(d.get("n"), 1, 10 ** 4), whole(d.get("site"), 1, 9),
                                                                          new_home), fresh)   # (steer)
        said = str(d.get("build") or "").strip()[:240]          # (the architect's brief, named in any goal: kept till
        self.build_words = None if said.lower() == "none" else said or self.build_words   # another, "none" - trial 6 lost two)
        kind = kind if kind in KINDS else "free"
        said = str(d.get("with") or "").strip()
        who = self.names.get(said.lower()) or None             # (the name as the game spells it; people it saw only)
        item = item_name(d.get("item")) or None
        n, mins, self.think_s = whole(d.get("n"), 1, 10 ** 4), whole(d.get("minutes"), 1, 600), whole(d.get("think_in"), 5, 600) or THINK_S
        g = Goal(kind, item, who, self.tick, self.pack.get(item, 0) if item else 0, self.tick + sec(60 * mins) if mins else float("inf"), n)
        g.mins = mins
        g.seen = self.where.get(who) if who else None
        g.look = kind in ("gather", "craft")                   # (its skill looks further when none is in view: rl/pursue.py)
        g.by_home = kind == "craft"                           # (the ore a thing made takes is mined by its home; a gather's, where it stands: mine.told)
        if (g.kind, g.item, g.person) != (self.goal.kind, self.goal.item, self.goal.person):
            if self.goal.promise:                               # (the planner's call: it may break its word)
                self.end(self.goal, "broken: you set another goal")
            else:                                                # (not forgotten: set aside, rl/agenda.py)
                self.agenda.set_aside(self.goal, account(self.goal, self.tick))
            self.agenda.taken_up(g)
            self.goal, self.goal_at = g, time.monotonic()
            self.stats["goals"][kind] = self.stats["goals"].get(kind, 0) + 1
            if item and self.now.items and item not in self.now.items:
                self.end(g, f"there is no item called {item} in the game")
            elif said and who is None and kind in PERSON_KINDS:   # (live trial 2: it asked a player it made up, 19
                self.end(g, f"nobody named {said} is here or known to you")   # times, alone in the world)
        elif not self.goal.promise:                              # (the same goal: a count or time it changed, from now;
            self.goal.until, self.goal.mins = (g.until, mins) if mins and mins != self.goal.mins else (self.goal.until, self.goal.mins)
            self.goal.base, self.goal.n = (g.base, n) if n and n != self.goal.n else (self.goal.base, self.goal.n)   # same: runs on)
        say = str(d.get("say") or "").strip()
        self.to_say = say[:120] or None
        if isinstance(d.get("aims"), list) and d["aims"]:
            said = [str(a) for a in d["aims"][:3]]               # ("a house with a door and bed": door, bed - the
            aims = [k for a in said for k in named(a, [*self.now.items, HOME])] if self.now.items else \
                [HOME if a.strip().lower() == HOME else item_name(a) for a in said]
            self.aims = list(dict.fromkeys(a for a in aims if a))[:3]   # game's items it names; a phrase is no item)
        self.notes.write(d.get("note"), d.get("forget"))
        for who, upd in (d.get("relation_update") or {}).items():
            who = self.names.get(str(who).lower())              # (people it has seen only)
            if isinstance(upd, dict) and who and "ally" in upd:
                self.relations.setdefault(who, {})["ally"] = bool(upd["ally"])
        for item, t in (d.get("learned") or {}).items():
            by = self.names.get(str(t.get("by") or "").lower()) if isinstance(t, dict) else None   # (people it has seen only)
            if by and by != self.name and item_name(item) and str(t.get("what") or "").strip():
                self.told[item_name(item)] = f'{by}: "{str(t["what"]).strip()[:80]}"'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"aims": self.aims, "agenda": self.agenda.saved(), "people": self.relations, "told": self.told, "notes": self.notes.saved(),
                                         **({"home": list(self.home)} if self.home else {}),
                                         **({"home_at": [list(self.home_at[0]), self.home_at[1]]} if self.home and self.home_at else {})}, indent=1))
