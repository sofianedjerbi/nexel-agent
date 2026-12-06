# models/rook.npz

The learned body of the shipped AI player, as numpy weights (`nexel_agent/rl/npolicy.py` loads it; no torch needed).
`python -m nexel_agent.rl.live --name Rook` uses it by default.

| | |
|---|---|
| Run | r73 best (the 661k check; from r63 via --init, 2 h; the body paid only for what it decides: goals, hurt, death, observed goal shaping, no Crafter achievements, no unseen build potential, #188 #191; trained on the choices and goals it plays with, #174 #184; help judged by outcome, #190) |
| Date | 2026-11-30 |
| Trained | PPO with the legal-action mask (sb3-contrib MaskablePPO), in the in-process sim (`rl/core.py`), played=1 (the live choice set), ach=0, mined=0; today's game (nexel-worlds 99658ce1: heights fixed, beds four ways, the furnace) |
| Held-out (48 lush worlds, ship gate against r63, 4 passes, today's game) | first strikes per near-minute 0.019 (r63 0.196), deaths 0.5 (3.75), ask 81% (45%), score 1.68 (1.38); worse: failed actions 10.0% (3.4%: mostly the build verb's placements, #197), gather 67% (73%) |
| Live-like (24 held-out starts, same gate) | first strikes 0.006 (0.290), deaths 0.0 (1.5), ask 80% (46%), score 1.49 (1.20); worse: avoid 23% (47%); failed actions 11.3% (1.1%, interval wide) |
| The bodies before it | r63 (2026-11-26): the r63 column above (in git: models/rook.npz before this); r50, r47, r46, r37: rl_runs/LEDGER.md |
| Baselines | random 1.08, legal random 1.56, noop 0.04 (same score, same starts) |
| Observation | `grid` 21x21 tile codes (70 chars), `height` 21x21, `vec` 728 floats; tile chars, items, kinds and actions as frozen in `rl/vocab.py` (the new bed chars read as the bed it learned) |
| Actions | 240 (`rl/vocab.py`, `pursue` and `build` included) |
| Size | 5.0 MB, sha256 `fb26f9f207db71a185fe9247c32c8375c8f8e1427e400e40e1c3e06790b054d9` |

Known limits: failed actions are higher than r63's in the sim (10%: the build verb's own placements, #197); live,
with the planner on, both r63 and r73 fail about 60% of their acts (loops of climbs and gives in place, #198), a live
path's bug, not this body's. Live checks before shipping (tools/live_gate.py's scorecards, 10 min silent; a 30 min trial
with the 4B planner, the 30B not fitting the memory free): r73 struck no one first, killed no one, never struck the
visitor Mira; r63 in the same trial struck first 27 times an hour, killed 7, struck Mira 14 times.

The words and the planner come from a local model, not from this file: serve Qwen3-30B-A3B-Instruct-2507 (4-bit) on
:8080 (`python -m mlx_lm.server --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --port 8080`), or the 4B on a
Mac with less than ~20 GB free. With no model server it plays on in silence.
