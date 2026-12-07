"""A learned player on the real server: the policy trained in the sim (rl/npolicy.py, numpy) acts on the agent API's
observation with the same encoding (rl/encode.py) and the same timing as in training: a decision when the last action
ends (0.2 s at the soonest), at once when hurt or someone comes into view, or after 5 s. No model in the action loop:
the policy's own acts stand (a meal, sleep, armour, a pile, a blow back: project.OWN); else the planner's goal's
skill acts, the body crafting, placing, digging only for it unless struck (CALM); --model-url: the model's words
(rl/voice.py), else a plain short line. The model to serve there: voice.MODEL (Qwen3-30B-A3B-Instruct-2507, 4-bit), or
voice.FALLBACK_MODEL (the 4B) on a Mac with less than ~20 GB free.
    python -m mlx_lm.server --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --port 8080
    nexel-agent --name Rook          # the shipped models/rook.npz, the game at :7777, words from :8080 (= python -m nexel_agent)"""

import asyncio
import json
import math
import time
from pathlib import Path

import numpy as np

from . import architect
from .achieve import Ledger, from_wire
from .args import parser
from .brain import Brain
from .core import split
from .stream import RegionRefused
from .encode import ACTIONS, N_NEAR, PACK, action_name, encode, legal, to_command
from .facts import HOSTILE, Join, Say, dist, events
from .social import SocialMemory
from .verbs import cell_of, on_refused, sent
from .mind import goal_text
from .now import Now
from .project import OWN, PURSUE, Project, played
from .voice import Voice

POLICY = Path(__file__).resolve().parents[3] / "models/rook.npz"     # (the shipped body: models/README.md)
LOOP = 10                                    # (a refusal that came back this often is a loop, #339)
MODEL_URL = "http://127.0.0.1:8080/v1/chat/completions"             # (the shared local model server, as players.py starts it)

MIN_S, IDLE_S, WAIT_MAX_S, POLL_S = 0.2, 0.5, 5.0, 0.25


class LiveBody:
    def __init__(self, a):
        from .npolicy import NumpyPolicy
        self.a, self.pol, self.rng = a, NumpyPolicy(a.policy), np.random.default_rng(a.seed)
        self.facing, self.last, self.last_ok, self.hurt = "S", 0, 0.0, 0.0
        self.stats = {"decisions": 0, "acts": 0, "fails": 0, "interrupted": 0, "idle": 0, "crafted": 0, "placed": 0,
                      "deaths": 0, "hits": 0, "won": 0, "lost": 0, "kills": 0, "chat": 0, "said": 0, "gave": 0}
        self.crafts, self.reactions, self.foes, self.fails_by = set(), {}, {}, {}
        self.loops: dict = {}                                   # (each refusal by what was asked and why: [count, first tick, last tick], loops())
        self.results: list = []                                 # (the actions that came back since the last look)
        self.refused: list = []                                 # (the acts the game refused since the last log line, its words)
        self.held: list = []                                    # (the pieces held back since: they rest on one refused)
        self.ledger, self.made, self.pack = Ledger(), {}, None      # what it has done this life, as in the sim (rl/achieve.py)
        self.social, self.social_done, self.http, self.game = SocialMemory(a.name, PACK), set(), None, None
        self.tick, self.me, self.obs_entities, self.fighting = 0, {}, [], False
        self.mind = self.voice = self.draft = None          # (the LLM planner that sets goals: rl/mind.py; words: voice.py)
        self.project = Project()                            # (a drawn build laid to its end: rl/project.py, #87)
        self.now = Now(a.name, PACK)                            # (what is happening to it, for every prompt: rl/voice.py)
        self.log = open(a.log, "a") if a.log else None
        self.brain = Brain(a.brain, a.log and Path(a.log).with_name("brain.jsonl"), a.name, a.persona) if getattr(a, "brain", 0) else None

    def done(self, tool, args, r, tick=None):
        res = from_wire(r)
        self.results.append((tool, args, res))                 # (for the goal's judge, rl/goals.py: what came back)
        self.ledger.result(tool, args, res, self.foes.get(args.get("target"), ""), self.me.get("hp", 20))
        for k, n in (res.get("made") or {}).items():       # (made, not found: no collect for it)
            self.made[k] = self.made.get(k, 0) + n
        if not r.get("ok") and r.get("error") == "interrupted":
            self.stats["interrupted"] += 1
            return
        self.stats["acts"] += 1
        if not r.get("ok"):
            self.stats["fails"] += 1
            self.fails_by[r.get("error")] = self.fails_by.get(r.get("error"), 0) + 1
            n = self.__dict__.setdefault("loops", {}).setdefault(json.dumps([tool, {k: v for k, v in args.items() if not k.startswith("_")}, r.get("error")],
                                                 sort_keys=True, default=str), [0, tick, tick])
            n[0], n[2] = n[0] + 1, tick                         # (a stand it was sent from is no part of what was asked)
            if self.log:
                self.refused.append([tool, args, r.get("error"), r.get("detail"), tick])    # (the game's own words, #198)
        elif tool == "craft":
            self.stats["crafted"] += 1
            self.crafts.add(args["recipe"])
        elif tool == "place":
            self.stats["placed"] += 1
        elif tool in ("say", "give"):
            self.stats["said" if tool == "say" else "gave"] += 1
        elif tool == "attack":
            self.stats["swings"] = self.stats.get("swings", 0) + 1
            if (r.get("result") or {}).get("killed"):
                self.stats["kills"] += 1
                if args.get("target") in self.foes:
                    self.stats["won"] += 1
                    self.foes.pop(args["target"])
        self.game.view.answered(tool, args, r, self.tick)        # (a refusal it is told: who lies in that bed, rl/stream.py)
        near = min((dist(b) for b in self.obs_entities if b.get("kind") == "agent"), default=99)
        self.social_done |= set(self.social.achieved(tool, args, bool(r.get("ok")), self.tick, near,
                                                     (r.get("result") or {}).get("to"), (r.get("result") or {}).get("cell"), r.get("detail") or r.get("error"), (r.get("result") or {}).get("works"),
                                                     r.get("error") or ("hopped" if tool == "jump" and args.get("dir") and (r.get("result") or r).get("hopped") else None),
                                                     args.get("_stand") or (self.me.get("x"), self.me.get("y"))))     # (a jump that only hopped: no step)
        self.last_ok = 1.0 if r.get("ok") else -1.0

    async def call(self, game, cmd):
        """One action as in the env (core.split): a tool call, or a climb's digs then jump."""
        r, tick = None, self.tick                     # (the deciding look's tick: a late refusal is traced to it)
        self.fighting = cmd[0] == "attack"
        refused = set()                                # (pieces of this pick the game refused: what rests on them waits)
        for step in split(cmd):
            if on_refused(step, refused):
                refused.add(cell_of(step))             # (held back: what rests on it is held back too)
                if self.log:
                    self.held.append([step[0], sent(step[1]), tick])     # (logged: what was held back, #270)
                continue
            if step[0] == "say":                       # the words: the LLM's (rl/voice.py), or the plain line
                step = ("say", {**step[1], "text": await self.words(step[1].get("ask"), step[1]["text"])})
                r = await (self.voice.speak(step[1]["text"], self.ask_to()) if self.voice else self.say(step[1]["text"]))
                if r is None:
                    continue                           # (it chose to say nothing, or the speaker held it back)
                self.done("say", step[1], r, tick)
                continue
            r = await game.act(step[0], **sent(step[1]))       # (_stand, _on: ours alone)
            self.done(step[0], step[1], r, tick)
            if step[0] == "place" and not r.get("ok"):
                refused.add(cell_of(step))
        self.fighting = False
        return r

    async def observed(self, game, tries=3):
        """game.observe(), asked again when the game refused a region read (the view asks it whole next time); the run
        ends only when the game keeps refusing (#238)."""
        for left in range(tries, 0, -1):
            try:
                return await game.observe()
            except RegionRefused:
                if left == 1:
                    raise
                await asyncio.sleep(POLL_S)

    async def wait(self, game, task, me, t0):
        """As in the env (rl/core.py): till the action ends (0.2 s at the soonest; idle, 0.5 s), or at once when hurt
        or someone comes into view, or 5 s at the latest. The events seen meanwhile are all kept. (Decision timing only:
        a hit or a newcomer never chooses what to do; the policy does.)"""
        seen = {b["id"] for b in self.obs_entities}
        events = []
        await asyncio.sleep(MIN_S)
        while True:
            obs = await self.observed(game)
            events += obs.get("events", [])
            self.listen(game, obs)
            s, dt = obs["self"], time.monotonic() - t0
            new = {b["id"] for b in obs.get("entities", [])} - seen
            hurt = s["hp"] < me["hp"] and not (self.fighting and task is not None and not task.done())
            if hurt or s["deaths"] != me["deaths"] or new or dt >= WAIT_MAX_S \
                    or (task.done() if task is not None else dt >= IDLE_S):
                obs["events"] = events
                self.obs_entities = obs.get("entities", [])
                return obs
            await asyncio.sleep(POLL_S)

    def listen(self, game, obs):
        """Each observation: into what is happening now; a line heard, or someone it knows joining: to the voice."""
        self.now.see(obs)
        for ev in events(obs) if self.voice else ():
            if isinstance(ev, Say) and ev.src != self.a.name:
                if self.voice.hear(ev.src, ev.text[:200], self.doing) and self.mind:
                    self.mind.salient = True                     # (said to it: the planner thinks at once, as told)
            elif isinstance(ev, Join) and ev.name != self.a.name and ev.name in self.now.relations:
                self.voice.news(f"{ev.name}, whom you know, joined the game", self.doing)     # (it may greet, or not)

    async def say(self, line):
        """The one place a line goes to the game (with a voice, through Voice.speak)."""
        r = await self.game.act("say", text=line)
        self.social.my_last = self.tick
        self.stats["chat"] += 1
        self.stats["said"] += 1                          # (said: every line it sent, the voice's and the policy's say; #209)
        return r

    def heard(self, who, kind, item):
        """What a line said to it does, as the words model told it (rl/acts.py): an ask is recorded (social, now)."""
        if kind == "ask" and item:
            self.social.heard_ask(who, item, self.tick)
            self.now.ask(who, self.a.name, item)

    def ask_to(self) -> str | None:                    # (whom the policy's line is to: the goal's person)
        return self.mind.goal.person if self.mind else None

    def doing(self, ask=None) -> str:                  # (what it is after, for the words)
        return f"some {ask}" if ask else goal_text(self.mind.goal) if self.mind else ""

    async def words(self, ask=None, plain="hey") -> str:
        """The policy chose to speak (or ask): the words are the LLM's, or none (an answer under way is its turn)."""
        if not self.voice:
            return plain if ask else "hey"
        if ask:
            self.now.ask(self.a.name, None, ask)
        if self.voice.answering:
            return ""
        return await self.voice.line([], self.doing(ask), kind="start")

    def loops_over(self, n: int = LOOP) -> list:
        """The refusals that came back at least n times (`loop`: what was asked, `error`, `n`, the game's `first` and `last`
        tick), most repeated first: a body asking the game the same thing again and again, #339."""
        out = [{"loop": json.loads(k)[:2], "error": json.loads(k)[2], "n": c[0], "first": c[1], "last": c[2]}
               for k, c in self.loops.items() if c[0] >= n]
        return sorted(out, key=lambda x: -x["n"])

    async def play(self):
        self._mind_up()
        t_end = time.monotonic() + self.a.minutes * 60 if self.a.minutes else math.inf
        from .stream import StreamGame
        async with StreamGame(self.a.game) as game:     # (its own view, from what a page is told: rl/stream.py, #236)
            self.game = game
            await game.hello(self.a.name, f"rl-{self.a.name}", self.a.persona)
            if self.a.teleport:                       # (a --dev server: put it somewhere first, for a demo or a test)
                x, y, z = (int(v) for v in self.a.teleport.split(","))
                await game.request("dev_teleport", x=x, y=y, z=z)
            obs = await self.observed(game)
            self.obs_entities = obs.get("entities", [])
            self.listen(game, obs)                    # (later ones: each poll of wait)
            hp, deaths, task, running, t_report = obs["self"]["hp"], obs["self"]["deaths"], None, None, time.monotonic()
            while time.monotonic() < t_end and not (self.a.stop_loop and any(c[0] >= self.a.stop_loop for c in self.loops.values())):
                me, hp, deaths = self._looked(obs, hp, deaths)
                i, goal, steered = self._chosen(obs)
                cmd = to_command(i, obs, self.facing, self.social, goal)
                t0, self.last_ok = time.monotonic(), 0.0        # (as in the env: how the actions that end in this wait went)
                if cmd is not None and running and running[0] == cmd and not running[1].done():
                    cmd = None                                  # the same action again, still under way: it goes on
                if cmd is None:
                    self.stats["idle"] += me.get("action") is None
                else:
                    if running and not running[1].done():
                        running[1].cancel()                     # (a new action replaces the one under way)
                    if cmd[0] == "say":                  # (the chat cooldown starts now, as in the sim, not when the line comes back)
                        self.social.my_last = obs["tick"]
                    task = asyncio.create_task(self.call(game, cmd))
                    running = (cmd, task)
                under_way = running[1] if running and not running[1].done() else None
                self.last = i
                obs = await self.wait(game, under_way, me, t0)
                t_report = self._logged(obs, i, steered, t_report)
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        if self.mind and not self.http:               # (the silent build of --home: the home it chose, kept in its memory as the
            self.mind.keep_home()                     # mind keeps it - the scorecard reads it there)
            self.mind.apply({"goal": "build"})
        if self.http:
            await self.http.aclose()
        return self.report(obs["self"], "")

    def _mind_up(self):
        """The mind, the architect and the voice, when a model answers (--model-url); without one, --home's silent mind."""
        if self.a.model_url:
            import httpx
            from .mind import Mind
            self.http = httpx.AsyncClient()
            self.mind = Mind(self.a.name, self.a.persona, self.a.model_url, self.http,
                             Path(self.a.memory or f"agents/{self.a.name}/memory.json"), self.now)
            self.mind.where, self.mind.social, self.social.site = self.social.where, self.social, None   # (its memory; where to live: the planner's)
            self.draft = architect.Drafting(architect.model(self.a.model_url), self.mind.path.with_name("plan.json"),
                                  self.a.persona) if getattr(self.a, "architect", 1) else None
            self.voice = self.mind.voice = Voice(self.a.name, self.a.persona, self.a.model_url, self.http,
                                                 self.mind.path.with_name("latency.jsonl"), self.now)
            self.voice.out = self.say
            self.voice.on_heard, self.voice.on_promise = self.heard, self.mind.commit
            self.social.words_tell = self.now.words_tell = True       # (asks are what the words model tells: rl/acts.py)
        elif getattr(self.a, "home", False):            # (no model: the mind with nobody to think, handed the goal a model
            from .siting import silent_home
            from .mind import Mind                       # would set, build, through its own apply - so a silent session builds, #339)
            self.mind = Mind(self.a.name, self.a.persona, "", None, Path(self.a.memory or f"agents/{self.a.name}/memory.json"), self.now)
            self.mind.where, self.mind.social, self.social.site = self.social.where, self.social, None
            silent_home(self.mind, self.social)

    def _looked(self, obs, hp, deaths):
        """What the last look tells: its memories, how hurt, what it gained, a new life. -> me, hp, deaths."""
        me = self.me = obs["self"]
        self.tick = obs["tick"]
        self.social.see(obs)
        results, self.results = self.results, []           # (what came back since the last look)
        if self.mind:
            self.mind.see(obs)
            self.mind.track(obs, results, self.social.got_by)
            if self.mind.due() and not self.mind.http:   # (the silent build of --home: its model's turn, chosen again)
                from .siting import silent_home
                silent_home(self.mind, self.social)
            elif self.mind.due():
                ask = self.social.ask_open(obs["tick"])
                self.mind.asks = (f"{self.social.asked_by} asked you for {ask}; you carry "
                                  f"{me.get('inventory', {}).get(ask, 0)} {ask}") if ask else ""
                asyncio.create_task(self.mind.think(obs))
            if self.mind.to_say:                    # (its own line: through the one speaker, at its pace)
                line, self.mind.to_say = self.mind.to_say, None
                asyncio.create_task(self.mind.speak(self.voice, line))
        self.hurt = max(0.0, hp - me["hp"]) if me["deaths"] == deaths else hp
        for k, n in self.social.got_now.items():           # (given, not found)
            self.made[k] = self.made.get(k, 0) + n
        if me["deaths"] > deaths:
            self.ledger = Ledger()                           # (a new life: nothing done yet)
            self.stats["deaths"] += me["deaths"] - deaths
            self.stats["lost"] += len(self.foes)
            self.foes.clear()
        elif self.pack is not None:
            self.ledger.gained(self.pack, me.get("inventory", {}), self.made)
        self.pack, self.made = dict(me.get("inventory", {})), {}
        if self.hurt > 0:
            self.stats["hits"] += 1
            foe = next((b for b in obs.get("entities", []) if b.get("kind") in HOSTILE + ("agent",) and dist(b) <= 5), None)
            if foe:
                self.foes[foe["id"]] = foe["kind"]
        hp, deaths = me["hp"], me["deaths"]
        return me, hp, deaths

    def _chosen(self, obs):
        """The action: the policy's, the mind's drive and its goal's skill, its own acts standing. -> i, goal,
        steered."""
        goal = self.mind.goal if self.mind else None
        enc = encode(obs, self.facing, self.last, self.last_ok, self.hurt, self.social.flags(obs), goal,
                     self.social.people_flags(obs, N_NEAR), self.ledger.done, self.social.began_flags(obs, N_NEAR))
        mask = legal(obs, self.facing, self.social, goal) if self.a.mask else None
        hitter = self.social.hitter(obs)
        under = self.hurt > 0 or hitter is not None    # (under attack: hit now, or its hitter still near)
        words = self.mind.build_words if self.mind else None                # (named in any goal: drawn)
        held = bool(self.mind and self.draft and self.draft.holds(self.social, self.mind.building or bool(words), obs, self.stats, words))
        drawing = bool(self.draft and self.draft.drawing())    # (a drawing out: the hut waits for it, #270)
        i = chose = self.pol.act(enc, self.rng, played(mask, None if held else goal, self.hurt > 0 and hitter is not None, under,
                                                       drawing))
        if self.mind and not held:
            i, goal = self.mind.drive(self.project, i, mask, under, obs, self.social, goal)   # (its build, if it chose one)
            if not under and ACTIONS[i][0] != "build" and goal is not None and goal.kind in ("gather", "craft") and (mask is None or mask[PURSUE]):
                i = PURSUE                     # (a goal's skill acts when it has a step: tools/scenarios.py, 2-22x fewer)
        i = chose if OWN[chose] else i                      # (the body's own acts stand - a meal: live trial 10, food
        kind = ACTIONS[i][0]                                 # at 1 of 20, 30 fruit carried, a project at the helm)
        steered = bool(self.mind and self.mind.building and kind == "build")    # (the mind's build: rl/mind.py steer)
        if self.hurt > 0:
            self.reactions[kind] = self.reactions.get(kind, 0) + 1
        if kind in ("step", "jump", "dig", "dig_at", "climb") and ACTIONS[i][1]:
            self.facing = ACTIONS[i][1]
        self.stats["decisions"] += 1
        self.now.did(action_name(i))
        if self.brain:
            self.brain.see(obs, self, enc, mask, i)
        return i, goal, steered

    def _logged(self, obs, i, steered, t_report):
        """Its decision in the log, a report each minute. -> when the last report was."""
        if self.log:                 # (each decision: where, what, how hurt; a full report each minute)
            s = obs["self"]
            self.log.write(json.dumps({"t": round(time.time(), 2), "pos": [s["x"], s["y"]], "hp": s["hp"],
                                       "act": action_name(i), "hurt": self.hurt,
                                       **({"steered": True} if steered else {}),
                                       **({"refused": self.refused} if self.refused else {}),
                                       **({"held": self.held} if self.held else {})}) + "\n")
            self.refused, self.held = [], []
            if time.monotonic() - t_report > 60:
                t_report = time.monotonic()
                self.log.write(json.dumps(self.report(s, action_name(i))) + "\n")
            self.log.flush()
        return t_report

    def report(self, me, last):
        s = dict(self.stats)
        s["distinct_crafts"] = sorted(self.crafts)
        s["social"] = sorted(self.social_done)
        if self.mind:
            s["mind"] = dict(self.mind.stats, goal=[self.mind.goal.kind, self.mind.goal.item, self.mind.goal.person],
                             allies=sorted(n for n, r in self.mind.relations.items() if r.get("ally")), aims=self.mind.aims)
        if (g := getattr(self, "game", None)) is not None:     # (how its view was made: rl/stream.py)
            s["view"] = {"observes": g.observes, "regions": g.regions, "late": g.late}
        s["loops"] = self.loops_over()
        s["fail_pct"] = round(100 * s["fails"] / max(1, s["acts"]), 1)
        s["idle_pct"] = round(100 * s["idle"] / max(1, s["decisions"]), 1)
        return {"t": time.time(), **s, "reactions": self.reactions, "fails_by": self.fails_by,
                "inventory": me.get("inventory"), "hp": me.get("hp"), "last": last}


def main():
    a = parser(POLICY, MODEL_URL).parse_args()
    print(json.dumps(asyncio.run(LiveBody(a).play())))


if __name__ == "__main__":
    main()
