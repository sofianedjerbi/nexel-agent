"""A line it says goes out whole: the body's own acts never cut it (rl/stream.py StreamGame.act, #352)."""


def test_a_line_it_says_is_never_cut_by_its_own_next_act():
    """#352, the live session of 12-18: its answer to Mira went out as a say, the body's next act came 0.1 s later and
    replaced it in the game (a say takes 0.1 s, nexel_worlds sim/social.py): her "no, sorry, i need it" got no answer.
    The game here is that rule: a say is said at its end, unless an act of the body came meanwhile."""
    import asyncio
    from nexel_agent.rl.stream import StreamGame

    class Game:
        def __init__(self):
            self.sent, self.said, self.doing = [], [], None

        async def act(self, tool, **args):
            self.sent.append(tool)
            me = self.doing = object()
            if tool != "say":
                return {"ok": True}
            await asyncio.sleep(0.02)                       # (its 0.1 s, as the game takes them)
            if self.doing is not me:
                return {"ok": False, "error": "interrupted", "detail": "replaced by walk"}
            self.said.append(args["text"])
            return {"ok": True}

    g = StreamGame("ws://127.0.0.1:1")
    g.client = Game()

    async def go():
        say = asyncio.create_task(g.act("say", text="i'll wait for wood when you're ready"))
        await asyncio.sleep(0)                              # (the say sent: the body's next act comes meanwhile)
        walk = await g.act("walk", dir="N")
        return await say, walk
    said, walk = asyncio.run(go())
    assert said["ok"] and walk["ok"] and g.client.said == ["i'll wait for wood when you're ready"], \
        f"say {said}, walk {walk}, the game said {g.client.said}, sent {g.client.sent}"


def test_an_answer_the_game_did_not_say_is_logged_unsaid_not_sent(tmp_path):
    """#352: the cut answer was logged `sent` (the game's result was read as said whatever it was), so the log showed an
    answer the visitor never got."""
    import asyncio
    import json
    from test_rl_speaker import person, settle, speaker
    v, said = speaker(tmp_path, near=(person("Mira", 3),))

    async def out(line):
        said.append(line)
        return {"ok": False, "error": "interrupted"}
    v.out = out

    async def go():
        v.hear("Mira", "no, sorry, i need it")
        await settle(v)
    asyncio.run(go())
    log = [json.loads(ln) for ln in (tmp_path / "l.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in log]
    assert said == ["sure"] and "sent" not in kinds and {"kind": "unsaid", "error": "interrupted"}.items() <= log[-1].items(), log
