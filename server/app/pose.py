"""The stick figure: joints from the web page become a pose picture and a description for the image model.

Positions are shares of the picture, x to the right and y down. The figure faces us, so its right hand (r_) is to the
left in the picture. The drawing follows the OpenPose convention, which image models are trained on.
"""

import math

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 3, 4  # proportions of the drawing area and of the finished picture
JOINTS = ("head", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
          "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle")  # fmt: skip
STANCES = {
    "standing": "standing on both feet",
    "walking": "walking towards us, in the middle of a step",
    "sitting": "sitting on the ground, seen from the front, with the legs towards us",
    "kneeling": "kneeling on the ground",
    "jumping": "jumping with both feet off the ground",
}
CLOTHES = {
    "keep": "the same clothes as in the picture, continued naturally over the whole body with matching trousers and shoes",
    "casual": "a plain T-shirt, jeans and sneakers",
    "hoodie": "a hooded sweatshirt, jogging trousers and sneakers",
    "suit": "a dark suit with a white shirt, a tie and black shoes",
    "dress": "a knee-length everyday dress and flat shoes",
    "work": "work trousers with pockets, a high-visibility vest over a sweater and sturdy boots",
    "sport": "a football shirt, shorts, long socks and football boots",
    "winter": "a padded winter jacket, thick trousers, a woolly hat, mittens and boots",
    "superhero": "an original superhero costume in green and purple with a plain yellow star on the chest, a cape, a belt and boots",
    "knight": "a knight's plate armour without a helmet",
    "astronaut": "a white space suit without a helmet",
    "chef": "a white chef's jacket, an apron, a chef's hat and dark trousers",
    "custom": "",
}
PROPORTIONS = {
    "natural": "natural body proportions",
    "bighead": "a caricature body: the head is about a third of the total height, on a small but complete body",
    "chibi": (
        "chibi proportions: a huge head that fills at least half of the total height and is clearly wider than the "
        "shoulders, on a very short, small and chunky body with short arms and short legs"
    ),
    "giant": (
        "extreme bobblehead proportions: a gigantic head that takes up two thirds of the total height, from the top of "
        "the hair to the chin, and is much wider than the shoulders. Only the lowest third is left for a tiny but "
        "complete body with very short arms, very short legs, hands and feet. Keep the head this large even though it "
        "looks exaggerated, whatever else is said about the body"
    ),
    # No longer offered by the page, kept for queued jobs and old clients.
    "strong": "a broad-shouldered muscular body",
    "round": "a soft, round and sturdy body",
}

BUILDS = {
    "keep": "",
    "slim": "Give the character a slim, thin body with narrow shoulders.",
    "muscular": "Give the character a muscular body with broad shoulders and thick arms.",
    "round": "Give the character a soft, round, chubby body with a big belly.",
    "stocky": "Give the character a short, stocky body that is wide and sturdy.",
    "tall": "Give the character a tall body with long legs.",
}

_COLOURS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
            (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
            (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]  # fmt: skip
_LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
          (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]  # fmt: skip


# Radius of the head in lengths from neck to face, as the page draws it (SIZE in web/src/pose.ts). Without a drawn head
# the image model takes the long line for a neck: "giant" gave a head of 47 % instead of two thirds (real weights).
HEADS = {"chibi": 0.72, "giant": 1.0}


def draw(joints: dict[str, tuple[float, float]], proportions: str = "natural", height: int = 1024) -> Image.Image:
    size = (height * WIDTH // HEIGHT, height)
    p = [(joints[n][0] * size[0], joints[n][1] * size[1]) for n in JOINTS]
    # Eyes and ears around the nose, turned with the neck.
    (hx, hy), (nx, ny) = p[0], p[1]
    up = ((hx - nx) * 0.35, (hy - ny) * 0.35)
    side = (-up[1], up[0])  # towards the figure's left, to the right in the picture
    p += [(hx + s * side[0] + u * up[0], hy + s * side[1] + u * up[1])
          for s, u in ((-0.45, 0.45), (0.45, 0.45), (-1.05, 0.2), (1.05, 0.2))]  # fmt: skip
    image = Image.new("RGB", size)
    pen, thick = ImageDraw.Draw(image), max(3, height // 90)
    if proportions in HEADS:
        r = HEADS[proportions] * math.hypot(hx - nx, hy - ny)
        pen.ellipse([hx - r, hy - r, hx + r, hy + r], fill=(235, 235, 235))
    for (a, b), colour in zip(_LIMBS, _COLOURS, strict=False):
        pen.line([p[a], p[b]], fill=tuple(int(c * 0.6) for c in colour), width=thick)
    for (x, y), colour in zip(p, _COLOURS, strict=True):
        pen.ellipse([x - thick * 0.6, y - thick * 0.6, x + thick * 0.6, y + thick * 0.6], fill=colour)
    return image


def _arm(j: dict, side: str) -> str:
    (sx, sy), (ex, ey), (wx, wy) = (j[f"{side}_{n}"] for n in ("shoulder", "elbow", "wrist"))
    # In units of the picture's height, so that angles are right.
    ratio = WIDTH / HEIGHT
    out = (sx - wx if side == "r" else wx - sx) * ratio
    straight = math.hypot((wx - sx) * ratio, wy - sy) > 0.88 * (
        math.hypot((ex - sx) * ratio, ey - sy) + math.hypot((wx - ex) * ratio, wy - ey)
    )
    hip = j[f"{side}_hip"]
    if wy < j["head"][1]:
        return "raised above the head" if straight else "bent and raised, with the hand up next to the head"
    if straight:
        if out > 2 * abs(wy - sy):
            return "stretched straight out to the side"
        if wy < sy:
            return "stretched diagonally upwards to the side"
        return "stretched diagonally downwards to the side" if out > 0.5 * (wy - sy) else "hanging down along the body"
    if math.hypot((wx - hip[0]) * ratio, wy - hip[1]) < 0.07:
        return "bent with the hand on the hip"
    if out < 0:
        return "bent with the hand in front of the body"
    return "bent with the hand held up" if wy < sy else "bent at the elbow, with the hand away from the body"


def _leg(j: dict, side: str) -> str:
    hip, knee, ankle = (j[f"{side}_{n}"] for n in ("hip", "knee", "ankle"))
    other = j[f"{'l' if side == 'r' else 'r'}_ankle"]
    if ankle[1] < other[1] - 0.06:
        return "lifted from the ground with a bent knee"
    out = (hip[0] - ankle[0] if side == "r" else ankle[0] - hip[0]) * WIDTH / HEIGHT
    if out > 0.35 * (ankle[1] - hip[1]):
        return "placed far out to the side"
    return "bent at the knee" if abs(knee[0] - (hip[0] + ankle[0]) / 2) > 0.05 else "straight"


def describe(joints: dict[str, tuple[float, float]], stance: str) -> str:
    text = f"The figure is {STANCES[stance]}. "
    for side, name in (("r", "left"), ("l", "right")):
        text += f"The arm on the {name} side of the picture is {_arm(joints, side)}. "
        if stance in ("standing", "walking"):
            text += f"The leg on the {name} side of the picture is {_leg(joints, side)}. "
    return text.strip()
