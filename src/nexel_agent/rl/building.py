"""The mind's side of its home and its building (#30): the home the body chose kept across sessions, the build the
planner set steered to its end (the body lays it: rl/build.py), how the home stands told and graded. A mixin of
rl/mind.py's Mind (its state: home, social, building, build_end, home_read, tried, ended)."""

from . import home, social as memory

from .facts import counted, needs
from .goals import Goal

BUILD = "build your home"     # (the build goal: no goal kind the body knows, the mind's own - steer)
BUILT = 5                    # a home built: the judge's v1 at 5 of its 6 checks or more (rl/judge.py CHECKS)
LACKING = {"closed": "walls all round", "door": "a door", "roofed": "a roof", "lit": "a light", "bed": "a bed",
           "room_enough": "room inside"}


class Building:
    def keep_home(self):
        """The home the body chose (rl/build.py social.home), kept: at the start, the one it had last session is handed
        back to a body that has none; after that it is the body's, kept as it is (dropped when the body gives it up)."""
        s = self.social
        if s is None:
            return
        if not self.home_back:
            self.home_back = True
            if s.home is None and self.home:
                s.home, s.home_at = self.home, getattr(self, "home_at", None)
        self.home = tuple(s.home) if s.home else None
        self.home_at = getattr(s, "home_at", None) if s.home else None

    def steer(self, i: int, mask, hurt: float) -> int:
        """The body's action, or build while the mind is building its home (the planner's call: goal 'build'): the
        learned body has not learned to finish a hut (r51-r65), the build verb does it (rl/build.py). Hurt, the body
        acts as it learned (a fight, a flight); build with nothing to lay ends the building, told in the next facts."""
        from .actions import ACTIONS
        b = next(k for k, a in enumerate(ACTIONS) if a[0] == "build")
        if not self.building or hurt > 0:
            return i
        if mask is not None and not mask[b]:
            from .siting import why
            self.stop_building(why(self.social) or "nothing more it can lay or make here now", wake=True)
            return i
        return b

    def drive(self, project, i: int, mask, hurt: float, obs: dict, social, goal):
        """(action, goal) while the planner's build is on: the project carries its choice to the end, the material the
        build lacks gathered first (rl/project.py); with nothing to gather, the build verb (steer). Not building, or
        hurt: the body's own action and goal - the project no longer takes the body over a goal the planner set (#150)."""
        from .project import BUILD as b, SEEK
        if self.building and not hurt and getattr(social, "fetch", False):    # (its fetch: the build verb walks and picks)
            if social.pile is not None and (mask is None or mask[b]):
                return b, goal
            why = getattr(social, "pile_end", None) if social.pile is None else "there is no way to where you fell from here"
            self.stop_building(why or "your things are no longer where you fell", wake=True, done=social.pile is None and
                               why == "you took your things back up")
            social.fetch = False
            return i, goal
        if self.building and not hurt and (st := getattr(social, "store", None)):    # (its store: the build verb stores)
            why = self.storing(obs, social, st, mask is None or bool(mask[b]))
            if why is None:
                return b, goal
            self.stop_building(why, wake=True, done=why.startswith("stored "))
            social.store = None
            return i, goal
        p = project.act(obs, social, mask is None or bool(mask[b])) if self.building and not hurt else None
        if p == SEEK:                           # (its search has no way to look: the body's pick, a look as it learned, #362)
            return i, goal
        if p is None and self.building and not hurt and getattr(project, "stuck", None) and mask is not None and not mask[b]:
            self.stop_building(f"it lacks {counted(project.stuck)}, none within its reach", wake=True)   # (the true reason)
            return i, goal
        return (p[0], p[1] or goal) if p else (self.steer(i, mask, hurt), goal)

    def set_build(self, kind: str, item, n, site, new_home: bool):
        """The planner's goal, for its build (steer): another goal ends a build under way, one left undone set aside as
        a goal is; a build, a home, a store or a fetch steers the body; a build set again comes off the agenda."""
        if self.building and kind not in ("build", "home", "store", "fetch"):
            how, built = self.stands()
            if self.doing() == BUILD and not built:              # (a build left undone: set aside as a goal is, #155 -
                self.agenda.set_aside(Goal("build"), how)       #  its goal is free while it steers, rl/agenda.py)
            self.stop_building("you set another goal")
        fresh = (not self.building and kind in ("build", "home")) or (new_home and kind == "build")   # (a build chosen
        #   anew: after another goal, or a new home - not a store or fetch, not the same build reworded: #212)
        self.building = memory.building_again(self.social, self.body_goal(kind, item, n, site, new_home), fresh)   # (steer)
        if kind == "build":                                     # (set again: off the agenda)
            self.agenda.taken_up(Goal("build"))

    def body_goal(self, kind: str, item, n, site=None, new_home=False) -> bool:
        """What its build verb is for, from the planner's goal: build or home (its bed, home only), store (a known item,
        n of it or all: what to keep on its back), fetch (its things where it fell). -> the body is steered by it."""
        store = (item, max(0, self.pack.get(item, 0) - n) if n else 0) if kind == "store" and item and (
            not self.now.items or item in self.now.items) else None
        fetch = kind == "fetch" and getattr(self.social, "pile", None) is not None
        if kind == "fetch" and not fetch:
            self.ended = "fetch: nothing of yours lies where you fell"
        elif fetch:                                          # (its call to try again: the ways found shut are tried anew)
            from .site import no_way
            no_way(self.social).clear()
            from .social import reach_again
            reach_again(self.social)
        if self.social is not None:
            self.social.rest, self.social.store, self.social.put, self.social.fetch = kind == "home", store, 0, fetch
            self.social.site = site if kind in ("build", "home") else getattr(self.social, "site", "nearest")   # (its number)
            if new_home and kind == "build":                 # (a new home here: the old one left - its call)
                self.social.home, self.social.site_wait = None, None
        return kind in ("build", "home") or bool((store or fetch) and self.social)

    @staticmethod
    def storing(obs, social, st, can) -> str | None:
        """None while its store goes on; else how it ended, as the game has it (stored counts what it took)."""
        from .build import FAR, laid_by, plan_of
        from .site import _at
        me, (item, keep), plan, put = obs.get("self") or {}, st, plan_of(social), getattr(social, "put", 0)
        chests = [c for c in plan.cells if c[3] == "chest"]
        if social.home is None or not chests:
            return "you have no chest laid in your home to store in"
        _, _, far = plan.away(me, *social.home, lambda X, Y: _at(obs, "grid", X, Y))    # (as the build verb measures it)
        if far is not None and far > FAR:
            return "your home is too far to store anything in its chest from here"
        if far is None and not any(laid_by(obs, social, plan)(c) for c in chests):   # (seen: none laid; out of view, it
            return "you have no chest laid in your home to store in"                 # walks home first, then knows)
        if me.get("inventory", {}).get(item, 0) <= keep:
            return f"stored {put} {item} in your chest" if put else f"you carry no {item} to store"
        return None if can else "your chest cannot be reached from here"

    def doing(self) -> str:
        """What its steered body is about, in the planner's words: its build, or a fetch, or a store."""
        s = self.social
        return "fetch your things" if getattr(s, "fetch", False) else f"store {s.store[0]}" if getattr(s, "store", None) else BUILD

    def stop_building(self, why: str, wake: bool = False, done=None):
        """The building ends: told and tallied in the next facts, with how the home stands then (built). Ended by the
        body (wake): the planner thinks at once; ended by the planner's own new goal, it already has."""
        self.building, self.build_end, self.build_what, self.build_done = False, why, self.doing(), done
        self.ended = f"{self.build_what}: {why}"
        self.salient = self.salient or wake

    def waits(self) -> bool:
        """A drawn build not under way, with pieces still to lay (or not sited yet): told so in the facts."""
        if not getattr(getattr(self, "social", None), "plan", None) or self.building:
            return False
        r = self.home_read or {}
        return not getattr(self.social, "home", None) or ("pieces" in r and r["pieces"][0] < r["pieces"][1])

    def stands(self) -> tuple:
        """How its home stands, from the home's reading (rl/home.py reading: the judge's v1 on the observation, as the
        home facts line says it): ("it stands at 4/6, lacking a roof", built: 5 of 6 or more)."""
        r = self.home_read
        if not self.home:
            return "you have no home yet", False
        if not r or r.get("far"):
            return "your home is too far to see how it stands", False
        if "pieces" in r:                                    # (a drawn build: whole once every piece is done)
            n, of = r["pieces"]
            return (f"{n} of {of} pieces done" if n < of else "it stands whole"), n == of
        v = r["verdict"]
        lack = [LACKING.get(k, k.replace("_", " ")) for k in v["failed"]]
        return f"it stands at {v['grade']}/{v['of']}" + (f", lacking {', '.join(lack)}" if lack else ", whole"), v["grade"] >= BUILT

    def built(self):
        """The building that ended since the last facts, graded: done when the home stands at 5 of 6 or more."""
        if not self.build_end:
            return
        what = getattr(self, "build_what", BUILD)
        how, done = self.stands() if what == BUILD else ("", bool(getattr(self, "build_done", False)))
        self.ended = f"{what}: " + (f"{how}; " if how else "") + self.build_end
        tally = self.tried.setdefault(what, [0, 0])
        tally[0] += 1
        tally[1] += done
        self.build_end = ""

    @staticmethod
    def aim_needs(item: str, obs: dict, known=(), social=None) -> str:
        """An aim it owns already reads as owned, and its recipe's inputs are no longer lacks (live trial 4: two beds
        carried, 'bed: you lack 3 fiber' read for an hour, 15 fiber gathers, no build)."""
        have = ((obs.get("self") or {}).get("inventory") or {}).get(item, 0)
        return f"you have {have}: it is yours already" if have else needs(item, obs, known, social)

    def home_needs(self, obs: dict) -> str:
        """What its home still takes, for the aim "home": its lacks beyond the pack, or that it has not chosen one."""
        if not self.home:
            return "you have no home yet: find a flat spot and build"
        lack = home.lacks(obs, self.home, self.social)
        return f"it lacks {counted(lack)}" if lack else "you have all it takes"
