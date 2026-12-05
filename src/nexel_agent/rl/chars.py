"""The agent's own picture of the world: a char per thing it sees, made by the agent from the facts a player's page
gets (the hello's rules, a region, a watch's ticks: rl/stream.py), never by the game (#236, nexel-worlds #643: the
server makes no view for agents). The game names each tile and body; this table says how the agent draws that name.

Frozen: the policy learned these chars (rl/vocab.py CHARS, the game's own as of nexel-worlds ed32d3cf), so a char the
game changes or adds never moves what the body reads. One change from that game: bed_w is drawn '7', a bed, not '$',
which is only the items lying there (the game drew both '$', and the body had to guess which: #193, nexel-worlds #642).
A name the table does not know is drawn UNKNOWN, which the body reads as a char it has no place for (rl/encode.py)."""

VIEW_R = 10                         # how far round it the agent draws (the policy's 21 x 21: rl/encode.py SIDE)
YOU, ITEMS, WATER, AGENT = "@", "$", "~", "P"     # drawn over the land: itself, items lying there, running water, a person
UNKNOWN = "\x01"                    # a tile or a body the table has no char for
LOW, HIGH = -26, 35                 # the heights its height chars tell apart (deeper or higher reads as the end one)
ORES_SEEN = {"r": 4, "below": 3, "above": 4}      # the ore it reads off a region: this far round it, under and over it
STAIRS = "stairs"                   # the built cell its "built" leaves out (a flight of stairs is walked, not a wall)

TILES = {
    # grounds
    "water": "~", "bridge": ":", "grass": ".", "dirt": ",", "tilled": "o", "cobble": "_", "ash": "'", "deep_water": "=",
    "wet_tilled": "u", "floor": "n", "cave_floor": "-", "mid_water": "(", "abyss": ")",
    # blocks
    "tree": "T", "berry_bush": "b", "rock": "M", "ore": "*", "thicket": "H", "mushroom": "Q", "fence": "#",
    "stone_wall": "%", "door": "+", "campfire": "^", "workbench": "&", "furnace": "8", "furnace_lit": "9", "sign": "?",
    "flag": "!", "fire": "x", "crop": '"', "ripe_crop": "w", "stump": "t", "chest": "C", "fruit_tree": "F",
    "sprout": ";", "flower": "f", "bed": "B", "chair": "h", "table": "L", "plant": "p", "clock": "K", "rug": "r",
    "gate": "g", "wood_wall": "W", "boat": "V", "mailbox": "X", "well": "Y", "coop": "J", "picnic_blanket": "m",
    "basket": "q", "part": "Z", "flat_part": "z", "trough": "e", "hay_bale": "y", "bare_bush": "v",
    "bare_fruit_tree": "U", "cave_wall": "R", "hole": "O", "ladder": "l", "torch": "|", "torch_n": "{", "torch_e": "]",
    "torch_s": "}", "torch_w": "[", "bed_e": "3", "bed_s": "5", "bed_w": "7",
}
BODIES = {
    "chicken": "c", "cow": "k", "chick": "c", "sheep": "`", "calf": "k", "tusker": "D", "pincer": "I", "strawman": "S",
    "wisp": "i", "gustling": "j", "grumblestump": "N", "skeleton": ">", "redknee": "<", "snapbloom": "d", "hob": "a",
    "wyrm": "E", "mossback": "G", "nyxwing": "A", "sporeling": "s",
}
NAME = {c: n for n, c in TILES.items()}             # a tile's char -> its name (each tile char is one tile's)
DRAWN_OVER = frozenset({YOU, AGENT, UNKNOWN, *BODIES.values()})     # who stands on a tile, drawn over it: the tile unseen
LEGEND = {YOU: "you", AGENT: "person", **{c: k for k, c in reversed(BODIES.items())}, ITEMS: "items", **NAME}   # what a char
#  shows (a char two bodies share: the first, the grown one: "c" a chicken, "k" a cow)


def ch(name: str) -> str:
    """The agent's char for a tile the game names."""
    return TILES.get(name, UNKNOWN)


def height_char(lv: int) -> str:
    """A height as a char: 0-9 and A, B, C (10-12) up; a, b, c... (-1, -2, -3...) down. Z is HIGH or higher, z LOW
    or deeper (its own height is said in full, `z`)."""
    return str(lv) if 0 <= lv <= 9 else chr(55 + min(lv, HIGH)) if lv > 9 else chr(96 - max(lv, LOW))
