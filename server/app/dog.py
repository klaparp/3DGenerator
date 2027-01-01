"""The dog: joints from the web page become a mannequin picture and a description for the image model.

Seen from the side. Positions are shares of the picture, x to the right and y down. Legs are named n(ear)/f(ar) and
f(ront)/h(ind): `nf_paw` is the front paw on the side towards us. The picture is grey thin bones and a disc for the head:
a filled body was copied as it stood (tubes for legs), and coloured legs coloured the dog's legs (real weights).
"""

import math

from PIL import Image, ImageDraw

LEGS = ("nf", "ff", "nh", "fh")
JOINTS = ("nose", "head", "neck", "rump", "tail", *(f"{leg}_{part}" for leg in LEGS for part in ("top", "mid", "paw")))
STANCES = {
    "standing": "standing on all four legs",
    "sitting": "sitting: the rump is on the ground, the hind legs are folded and the front legs are straight",
    "lying": "lying on its belly with the front legs stretched forward along the ground and the head up",
    "walking": "walking, with one front leg and one hind leg in front of the others",
    "running": "running at full speed with all legs stretched out",
    "begging": "begging: sitting upright on its hind legs with both front paws held up in front of the chest",
    "paw": "sitting and holding up one front paw to shake hands",
    "playing": "in a play bow: the chest and the front legs are down on the ground and the rump is high in the air",
}
# Diameter of the head in body lengths (neck to rump).
HEADS = {"natural": 0.42, "bighead": 0.55, "chibi": 0.75, "giant": 1.0}
# The body as the breed has it is described by the prompt itself; "short" also has shorter leg bones (web/src/dog.ts).
BUILDS = {
    "keep": "",
    "slim": "Give the dog a slim, light body with a narrow chest and a tucked-up belly.",
    "muscular": "Give the dog a very muscular body with a broad deep chest, strong shoulders and thick thighs.",
    "round": "Give the dog a round, chubby body with a big belly.",
    "short": "Give the dog very short legs and a long body, like a dachshund.",
    "puppy": "Make it a puppy: a small chunky body, soft short legs, big paws and a round head.",
}
CLOTHES = {
    "keep": "",
    "none": "The dog wears nothing: no collar, no harness and no clothes.",
    "collar": "The dog wears a collar around its neck.",
    "scarf": "The dog wears a knitted scarf around its neck.",
    "blanket": "The dog wears a warm dog blanket over its back, strapped under the belly. The legs, head and tail are free.",
    "cape": "The dog wears a superhero cape tied around its neck, lying over its back. The legs are free.",
    "custom": "",
}
# Said about the disc when the head is much larger than a dog's.
LARGE = {
    "chibi": (
        "The large pale disc in picture 2 is the size of the head: the head with its ears fills the whole disc, "
        "far larger than on a real dog, on a small, short and chunky body as small as the stick figure. "
    ),
    "giant": (
        "Extreme bobblehead proportions: the large pale disc in picture 2 is the size of the head. The gigantic head with "
        "its ears fills the whole disc, on a tiny but complete body as small as the stick figure. Keep the head this large "
        "even though it looks exaggerated. "
    ),
}
# Greys only: coloured legs came out as an orange and a purple leg on the dog (real weights).
_NEAR, _FAR, _FACE = (200,) * 3, (95,) * 3, (235,) * 3


def size(stance: str) -> tuple[int, int]:
    return (3, 4) if stance == "begging" else (4, 3)


def draw(joints: dict, stance: str, proportions: str = "natural", long: int = 1024) -> Image.Image:
    """Bones as thin lines, and the head as a disc. A filled body was copied as it stood: tubes for legs (real weights)."""
    w, h = (long * n // 4 for n in size(stance))
    p = {n: (x * w, y * h) for n, (x, y) in joints.items()}
    image, thick = Image.new("RGB", (w, h)), max(3, long // 100)
    pen = ImageDraw.Draw(image)

    def bones(points, colour, width=thick):
        pen.line(points, fill=colour, width=width)
        for x, y in points:
            pen.ellipse([x - width * 0.8, y - width * 0.8, x + width * 0.8, y + width * 0.8], fill=colour)

    for leg in ("ff", "fh", "nf", "nh"):  # the near legs last, on top
        root = p["neck" if leg[1] == "f" else "rump"]
        bones([root, *(p[f"{leg}_{n}"] for n in ("top", "mid", "paw"))], _NEAR if leg[0] == "n" else _FAR)
    bones([p["rump"], p["tail"]], _NEAR)
    bones([p["head"], p["neck"], p["rump"]], _NEAR)
    r = HEADS[proportions] * math.dist(p["neck"], p["rump"]) / 2
    x, y = p["head"]
    pen.ellipse([x - r, y - r, x + r, y + r], fill=_FACE)
    bones([p["head"], p["nose"]], (60,) * 3)
    return image


def describe(joints: dict, stance: str) -> str:
    side = "left" if joints["nose"][0] < joints["rump"][0] else "right"
    return f"The dog is {STANCES[stance]}. It is seen from the side and its nose points to the {side} of the picture."
