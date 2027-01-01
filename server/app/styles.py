"""Cartoon styles and the prompt sent to the image model."""

from . import dog, pose

STYLES = {
    "cartoon3d": "a polished 3D animated movie character render with soft rounded shapes and smooth clean surfaces",
    "toy": "a collectible vinyl toy figure with simplified chunky proportions and smooth glossy surfaces",
    "anime": "a clean cel-shaded anime illustration with clear outlines and flat colours",
    "clay": "a handmade clay stop-motion model with rounded shapes and matte surfaces",
    "lowpoly": "a low-poly 3D model render with large flat facets and few colours",
    "comic": "a comic book hero drawing with bold ink outlines and flat bright colours",
    "wood": "a hand-carved wooden figure with simple shapes and painted details",
    "knitted": "a crocheted yarn doll with simple rounded shapes and few colours",
    "brick": "a figure built from plain toy building blocks with square shapes and solid colours",
    "custom": "",
}

_CLEAN_FACE = (
    "Remove the moustache, the beard and all stubble, so that the skin is bare and smooth. "
    "The mouth stays, with clearly visible lips."
)
# What the user may change about the character; "keep" leaves it as in the picture.
LOOKS = {
    "sex": {"keep": "", "male": "Make the character a man.", "female": "Make the character a woman."},
    "beard": {
        "keep": "",
        "none": _CLEAN_FACE,
        "stubble": "Give the face short stubble.",
        "moustache": "Give the face a clear moustache and no beard.",
        "full": "Give the face a full beard.",
    },
    "hair": {
        "keep": "",
        "short": "Give the character short hair.",
        "long": "Give the character long hair down past the shoulders.",
        "curly": "Give the character curly hair.",
        "ponytail": "Tie the character's hair in a clearly visible ponytail.",
        "bald": "Make the head completely bald, without any hair.",
    },
    "glasses": {
        "keep": "",
        "yes": "Put glasses with thick frames on the face.",
        "no": "Remove any glasses: the eyes are bare.",
    },
    "eyes": {"keep": "", "big": "Make the eyes clearly bigger.", "small": "Make the eyes clearly smaller."},
    "nose": {"keep": "", "big": "Make the nose clearly bigger.", "small": "Make the nose clearly smaller."},
    "ears": {"keep": "", "big": "Make the ears clearly bigger and sticking out."},
    "mood": {
        "keep": "",
        "happy": "Give the face a wide, happy smile.",
        "serious": "Give the face a serious look without a smile.",
        "angry": "Give the face an angry look with lowered eyebrows.",
        "surprised": "Give the face a surprised look with raised eyebrows and an open mouth.",
    },
    "age": {
        "keep": "",
        "child": "Show the character as a young child.",
        "adult": "Show the character as a grown adult.",
        "old": "Show the character as an old person with grey hair and wrinkles.",
    },
    "build": pose.BUILDS,
}

# The same for a dog.
DOG_LOOKS = {
    "ears": {
        "keep": "",
        "floppy": "Give the dog soft floppy ears that hang down.",
        "erect": "Give the dog upright pointed ears.",
    },
    "tail": {
        "keep": "",
        "short": "Give the dog a short tail.",
        "long": "Give the dog a long tail.",
        "curly": "Give the dog a tail that curls up over its back.",
    },
    "coat": {
        "keep": "",
        "short": "Give the dog a short, smooth coat.",
        "long": "Give the dog a long, flowing coat.",
        "curly": "Give the dog a thick curly coat.",
    },
    "eyes": LOOKS["eyes"],
    "mood": {
        "keep": "",
        "happy": "Give the dog a happy face with an open mouth and the tongue out.",
        "serious": "Give the dog a calm, serious face with a closed mouth.",
        "angry": "Give the dog an angry look with lowered brows and bared teeth.",
        "surprised": "Give the dog a surprised look with wide open eyes and a tilted head.",
    },
    "age": {
        "keep": "",
        "adult": "Show the dog as a grown adult.",
        "old": "Show the dog as an old dog with a greying muzzle.",
    },
}

RULES = (
    "Keep the main subject recognisable: same pose, clothing, colours and distinctive features. "
    "Show exactly one complete subject, fully inside the frame and centred, seen slightly from the front. "
    "Plain pure white background, even soft lighting, no shadows on the background. "
    "Make thin parts such as fingers, hair strands, straps and ears thicker and connected, suitable for 3D printing. "
    "No text, no logos, no frame, no extra objects."
)


# The local model keeps photos realistic unless it is told clearly what to change.
LOCAL = {
    "cartoon3d": "a stylised 3D cartoon character from an animated family film, with a slightly larger head, big expressive eyes, simplified rounded shapes and smooth skin or fur without fine texture",
    "toy": "a chunky collectible vinyl toy figure with a large head, a small simplified body, smooth plastic surfaces and few solid colours",
    "anime": "a cel-shaded anime character with clear dark outlines, big eyes, simplified hair shapes and flat colours",
    "clay": "a handmade clay stop-motion puppet with simplified rounded shapes, visible soft modelling and matte single-colour surfaces",
    "lowpoly": "a low-poly 3D model built from large flat triangular facets, each facet in one solid colour",
    "comic": "a comic book character with bold black ink outlines, strong simple shapes and flat bright colours without halftone dots",
    "wood": "a hand-carved wooden figure with simplified rounded shapes, clear knife-cut edges and solid painted colours",
    "knitted": "a crocheted yarn doll with simplified rounded shapes, small bead eyes and few solid yarn colours",
    "brick": "a chunky figure built from plain toy building blocks, with square shapes and solid plastic colours, without any brand",
}
LOCAL_RULES = (
    "This must clearly look like the described style and not like a photo. "
    "Keep who it is recognisable: face shape, hair, markings, colours, clothing and pose. "
    "Show the one main subject alone, complete with the top of the head, centred with empty space around it. "
    "Replace the background with plain pure white. "
    "Flat even light from the front, without shadows or highlights on the face, body or background. "
    "Thin parts such as hair strands, whiskers and straps become thick solid shapes or are left out. No text."
)


# The outline from behind is the mirrored outline from the front, so the picture can be laid straight onto the shape.
BACK = (
    "Show exactly the same character from directly behind: the camera has moved half a turn around it. "
    "We see the back of the head and the back of the body. The face, eyes, nose, mouth and chest are not visible. "
    "Same pose, same size and same position in the picture, so that the outline is the mirror image of the original. "
    "Same drawing style, colours, clothing and markings, continued naturally on the back. "
    "Plain pure white background. Flat even light without shadows or highlights. No text."
)


def _chosen(looks: dict | None) -> dict:
    return {k: v for k, v in (looks or {}).items() if v != "keep"}


def looks_text(looks: dict | None) -> str:
    """The user's choices as orders to the image model; empty when everything is kept."""
    chosen = _chosen(looks)
    if not chosen:
        return ""
    words = {k: LOOKS[k][v] for k, v in chosen.items()}
    child = chosen.get("age") == "child"
    if child and "sex" in chosen:
        words["sex"] = f"Make the character a {'girl' if chosen['sex'] == 'female' else 'boy'}."
    # A woman or a child gets no moustache from the picture; a beard that was chosen wins.
    if "beard" not in chosen and (child or chosen.get("sex") == "female"):
        words["beard"] = _CLEAN_FACE
    return " ".join(words[k] for k in LOOKS if k in words) + " These choices override the picture."


def _kept(looks: dict | None, *words: str) -> str:
    """The features to keep from the picture, without those that the user changes."""
    chosen = _chosen(looks)
    changed = {
        "face shape": {"age", "nose", "ears"} & chosen.keys(),
        "hair": "hair" in chosen,
        "beard": "beard" in chosen or chosen.get("sex") == "female" or chosen.get("age") == "child",
        "glasses": "glasses" in chosen,
    }
    return ", ".join(w for w in words if not changed.get(w))


def _local_look(style: str, extra: str, looks: dict | None, big_head: bool = False) -> str:
    """The style in the local model's words, without what a choice of the user contradicts."""
    look = LOCAL.get(style) or extra
    if style in LOCAL and "eyes" in _chosen(looks):
        look = look.replace("big expressive eyes", "expressive eyes").replace("big eyes", "eyes")
        look = look.replace("small bead eyes", "bead eyes")
    if style in LOCAL and big_head:  # the style's own head size would weaken the chosen one
        look = look.replace("a slightly larger head, ", "").replace("a large head, a small simplified body, ", "")
    return look


def figure_prompt(style: str, extra: str, figure: dict, looks: dict | None = None) -> str:
    """Picture 1 is the photo or drawing, picture 2 the stick figure."""
    look = _local_look(style, extra, looks, figure["proportions"] in ("chibi", "giant"))
    clothes = pose.CLOTHES[figure["clothes"]] or figure["clothes_text"]
    wishes = f" Extra wishes: {extra}" if extra and STYLES[style] else ""
    changes = f"{looks_text(looks)} " if _chosen(looks) else ""
    head = (
        "The large pale disc in picture 2 is the size of the head: the head with its hair fills the whole disc, "
        "the chin rests directly on the shoulders without a visible neck, and the body is as small as the stick figure. "
        if figure["proportions"] in pose.HEADS
        else ""
    )
    return (
        f"Draw the character from picture 1 as a complete full-body figure, turned into {look}. "
        f"Picture 1 decides who it is: keep the {_kept(looks, 'face shape', 'hair', 'beard', 'glasses', 'markings')} "
        "and colours recognisable. "
        f"{changes}"
        "Picture 2 is a coloured stick figure and decides only the pose: put the head, arms, hands, legs and feet "
        "exactly where they are in picture 2, and do not draw the stick figure itself. "
        f"{head}"
        f"{pose.describe(figure['joints'], figure['stance'])} "
        f"Body: {pose.PROPORTIONS[figure['proportions']]}. Clothes: {clothes}. "
        "The whole figure is visible from the top of the head to the soles of the shoes, seen straight from the front, "
        "alone, with empty space around it. Plain pure white background. "
        "Flat even light from the front, without shadows or highlights. "
        "Thin parts become thick solid shapes. No text, no floor, no extra objects."
        f"{wishes}"
    )


def dog_prompt(style: str, extra: str, figure: dict, looks: dict | None = None) -> str:
    """Picture 1 is the photo or drawing, picture 2 the grey stick dog. The wording is the one that worked (real weights)."""
    look = _local_look(style, extra, looks, figure["proportions"] in dog.LARGE)
    chosen = _chosen(looks)
    kept = ", ".join(w for w in ("breed", "face", "ears", "coat", "markings") if w not in chosen)
    changes = " ".join(DOG_LOOKS[k][chosen[k]] for k in DOG_LOOKS if k in chosen)
    changes = f"{changes} These choices override the picture. " if changes else ""
    build = figure["build"]
    # A chosen slim, round or puppy body contradicts the breed's strong one.
    body = "" if build in ("slim", "round", "puppy") else " a deep chest, strong shoulders, muscular thighs,"
    build = f"{dog.BUILDS[build]} " if dog.BUILDS[build] else ""
    wears = (
        f"The dog wears: {figure['clothes_text']}." if figure["clothes"] == "custom" else dog.CLOTHES[figure["clothes"]]
    )
    wears = f"{wears} " if wears else ""
    wishes = f" Extra wishes: {extra}" if extra and STYLES[style] else ""
    return (
        f"Draw the dog from picture 1 as a complete full-body dog, turned into {look}. "
        f"Picture 1 decides which dog it is: keep the {kept} and colours recognisable. "
        f"{changes}"
        "Picture 2 is a grey stick figure of a dog. Its thin lines are the bones and decide only the pose: put the head, "
        "back, legs, paws and tail where they are in picture 2, and do not draw the lines. The pale disc is the size of "
        "the head. The light grey legs are on the near side, the dark grey legs on the far side. The greys are not "
        "colours of the dog: every leg has the coat of the dog in picture 1. "
        f"{dog.LARGE.get(figure['proportions'], '')}"
        f"Around the bones the dog has the real body of its breed:{body} natural dog legs with joints and round paws "
        "with toes. "
        f"{build}"
        f"{dog.describe(figure['joints'], figure['stance'])} "
        "The head is turned slightly towards us so that both eyes are visible. "
        f"{wears}"
        "It is an ordinary four-legged animal with exactly four legs, all four visible and clearly apart from each other, "
        "and one tail. The whole dog is visible from the ears to the paws, alone, with empty space around it. "
        "Plain pure white background. Flat even light, without shadows or highlights. "
        "Thin parts become thick solid shapes. No text, no floor, no extra objects."
        f"{wishes}"
    )


def local_prompt(style: str, extra: str, looks: dict | None = None) -> str:
    wishes = f" Extra wishes: {extra}" if extra and STYLES[style] else ""
    rules = LOCAL_RULES.replace("face shape, hair, markings", _kept(looks, "face shape", "hair", "markings"))
    changes = f" {looks_text(looks)}" if _chosen(looks) else ""
    return f"Turn the subject of this picture into {_local_look(style, extra, looks)}. {rules}{changes}{wishes}"


def build_prompt(style: str, extra: str, looks: dict | None = None) -> str:
    look = STYLES[style] or extra
    rules = RULES
    if _chosen(looks):
        rules = f"{RULES.replace('distinctive features', 'other distinctive features')} {looks_text(looks)}"
    prompt = f"Redraw the attached picture as {look}. {rules}"
    if extra and STYLES[style]:
        prompt += f" Extra wishes: {extra}"
    return prompt
