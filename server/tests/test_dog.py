"""The dog figure: joints, words and picture, and that the human figure is as it was before there were dogs."""

import hashlib
import json
import re
import sqlite3

import numpy as np
import pytest

from app import dog, pose, styles

from .conftest import upload, wait
from .test_local3d import STICK, redraw
from .test_looks import FIGURE

LEGS = {
    "nf": [(0.35, 0.5), (0.35, 0.7), (0.34, 0.9)],
    "ff": [(0.38, 0.5), (0.42, 0.69), (0.43, 0.9)],
    "nh": [(0.7, 0.5), (0.74, 0.7), (0.71, 0.9)],
    "fh": [(0.67, 0.5), (0.65, 0.69), (0.62, 0.9)],
}
JOINTS = {
    "nose": (0.15, 0.31),
    "head": (0.23, 0.24),
    "neck": (0.36, 0.4),
    "rump": (0.68, 0.42),
    "tail": (0.8, 0.33),
} | {
    f"{leg}_{part}": point
    for leg, points in LEGS.items()
    for part, point in zip(("top", "mid", "paw"), points, strict=True)
}
DOG = dict(
    kind="dog", joints=JOINTS, stance="standing", clothes="keep", clothes_text="", proportions="natural", build="keep"
)
# The wording that worked with the real image model, for a sitting or standing dog with nothing chosen.
PROVEN = (
    "Draw the dog from picture 1 as a complete full-body dog, turned into LOOK. Picture 1 decides which dog it is: keep "
    "the breed, face, ears, coat, markings and colours recognisable. Picture 2 is a grey stick figure of a dog. Its thin "
    "lines are the bones and decide only the pose: put the head, back, legs, paws and tail where they are in picture 2, "
    "and do not draw the lines. The pale disc is the size of the head. The light grey legs are on the near side, the "
    "dark grey legs on the far side. The greys are not colours of the dog: every leg has the coat of the dog in picture "
    "1. Around the bones the dog has the real body of its breed: a deep chest, strong shoulders, muscular thighs, "
    "natural dog legs with joints and round paws with toes. The dog is standing on all four legs. It is seen from the "
    "side and its nose points to the left of the picture. The head is turned slightly towards us so that both eyes are "
    "visible. It is an ordinary four-legged animal with exactly four legs, all four visible and clearly apart from each "
    "other, and one tail. The whole dog is visible from the ears to the paws, alone, with empty space around it. Plain "
    "pure white background. Flat even light, without shadows or highlights. Thin parts become thick solid shapes. No "
    "text, no floor, no extra objects."
)
HUMAN_ONLY = r"\b(beard|moustache|stubble|glasses|hair|man|woman|boy|girl|arm|arms|trousers|shoes|character)\b"
# Hashes of the human prompt and stick picture from the code before there were dogs.
BEFORE = {
    "natural": ("e2b2a8dcf4528150", "6172686fa2fbdb7a"),
    "bighead": ("57a6a61a8a419a1e", "6172686fa2fbdb7a"),
    "chibi": ("db36f39c3359fd11", "57e9b0c67df3364d"),
    "giant": ("9003dd5b3d0894b0", "98ab1e9d4765a0cd"),
    "strong": ("2bcf92c89cffbd0f", "6172686fa2fbdb7a"),
    "round": ("df2ecee23272f605", "6172686fa2fbdb7a"),
}


@pytest.mark.parametrize("size", BEFORE)
def test_the_human_prompt_and_picture_are_as_before_to_the_byte(size):
    figure = FIGURE | {"stance": "walking", "clothes": "knight", "proportions": size}
    prompt = styles.figure_prompt("toy", "a red cap", figure, {"sex": "female", "build": "slim", "eyes": "big"})
    short = lambda data: hashlib.sha256(data).hexdigest()[:16]  # noqa: E731
    assert (short(prompt.encode()), short(pose.draw(STICK, size).tobytes())) == BEFORE[size]


def test_the_proven_wording():
    assert styles.dog_prompt("cartoon3d", "", DOG) == PROVEN.replace("LOOK", styles.LOCAL["cartoon3d"])


@pytest.mark.parametrize("stance", dog.STANCES)
def test_every_stance_is_in_the_prompt_without_words_for_humans(stance):
    looks = {name: list(values)[-1] for name, values in styles.DOG_LOOKS.items()}
    for clothes in dog.CLOTHES:
        for build in dog.BUILDS:
            figure = DOG | {"stance": stance, "clothes": clothes, "clothes_text": "a red coat", "build": build}
            for size in dog.HEADS:
                # an own style, so that only the words about the dog are searched
                text = styles.dog_prompt("custom", "a painting", figure | {"proportions": size}, looks)
                assert dog.STANCES[stance] in text
                assert not re.search(HUMAN_ONLY, text), (clothes, build, size)


def test_the_choices_reach_the_prompt():
    looks = {"ears": "erect", "coat": "curly", "tail": "keep"}
    text = styles.dog_prompt(
        "cartoon3d", "a ball", DOG | {"build": "slim", "clothes": "custom", "clothes_text": "a bell"}, looks
    )
    assert "keep the breed, face, markings and colours recognisable" in text
    assert f"{styles.DOG_LOOKS['ears']['erect']} {styles.DOG_LOOKS['coat']['curly']} These choices override" in text
    assert "strong shoulders" not in text
    assert dog.BUILDS["slim"] in text
    assert "The dog wears: a bell." in text
    assert text.endswith("Extra wishes: a ball")
    assert "bobblehead" in styles.dog_prompt("cartoon3d", "", DOG | {"proportions": "giant"})
    assert "slightly larger head" not in styles.dog_prompt("cartoon3d", "", DOG | {"proportions": "chibi"})


def test_every_choice_has_words():
    for name, values in styles.DOG_LOOKS.items():
        for value, words in values.items():
            assert bool(words) == (value != "keep"), (name, value)
    assert all(bool(words) == (value != "keep") for value, words in dog.BUILDS.items())
    assert all(bool(words) == (value not in ("keep", "custom")) for value, words in dog.CLOTHES.items())


def test_the_dog_is_drawn_in_greys_and_seen_from_either_side():
    image = np.asarray(dog.draw(JOINTS, "standing"))
    assert image.shape == (768, 1024, 3)
    assert dog.draw(JOINTS, "begging").size == (768, 1024)
    assert (image[..., 1:] == image[..., :1]).all()
    x, y = JOINTS["nf_paw"]
    assert image[round(y * 768), round(x * 1024)].max() == 200
    heads = [(np.asarray(dog.draw(JOINTS, "standing", size)) == 235).all(axis=2).sum() for size in dog.HEADS]
    assert heads == sorted(heads)
    assert heads[0] > 0
    mirrored = {n: (1 - x, y) for n, (x, y) in JOINTS.items()}
    assert "to the right of the picture" in dog.describe(mirrored, "standing")


@pytest.mark.parametrize(("stance", "size"), [("standing", (427, 320)), ("begging", (240, 320))])
def test_a_dog_is_built_with_the_shape_of_its_picture(make, tmp_path, seen, stance, size):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    figure = DOG | {"stance": stance, "build": "short", "clothes": "cape"}
    assert redraw(c, pid, img, figure=figure, looks={"ears": "floppy", "age": "keep"}).status_code == 202
    p = wait(c, pid)
    assert p["jobs"][0]["status"] == "done"
    assert (p["images"][1]["width"], p["images"][1]["height"]) == size
    assert dog.STANCES[stance] in seen[0]
    assert dog.BUILDS["short"] in seen[0]
    params = json.loads(sqlite3.connect(tmp_path / "app.db").execute("SELECT params FROM jobs").fetchone()[0])
    assert (params["figure"]["kind"], params["looks"]) == ("dog", {"ears": "floppy"})


def test_a_request_without_a_kind_is_a_human(make, tmp_path, seen):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    assert redraw(c, pid, img, figure={"joints": STICK}).status_code == 202
    assert wait(c, pid)["jobs"][0]["status"] == "done"
    params = json.loads(sqlite3.connect(tmp_path / "app.db").execute("SELECT params FROM jobs").fetchone()[0])
    assert params["figure"]["kind"] == "human"
    assert "stick figure and decides only the pose" in seen[0]


def test_a_job_stored_before_dogs_still_runs(make, tmp_path, seen, monkeypatch):
    real = pose.draw
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    stored = []
    monkeypatch.setattr(pose, "draw", lambda *a: stored.append(a) or real(*a))
    old = {k: v for k, v in (FIGURE | {"joints": STICK}).items() if k != "kind"}
    from app import main

    monkeypatch.setattr(main.Figure, "model_dump", lambda self: old)  # what an older version wrote to the database
    assert redraw(c, pid, img, figure={"joints": STICK}).status_code == 202
    assert wait(c, pid)["jobs"][0]["status"] == "done"
    assert stored
    assert "coloured stick figure" in seen[0]


@pytest.mark.parametrize(
    ("figure", "looks"),
    [
        (DOG | {"joints": {k: v for k, v in JOINTS.items() if k != "tail"}}, None),
        (DOG | {"joints": JOINTS | {"r_hip": (0.5, 0.5)}}, None),
        (DOG | {"joints": STICK}, None),
        ({"joints": JOINTS}, None),
        (DOG | {"kind": "cat"}, None),
        (DOG | {"stance": "jumping"}, None),
        (DOG | {"clothes": "suit"}, None),
        (DOG | {"build": "tall"}, None),
        (DOG | {"clothes_text": "x" * 201}, None),
        (DOG, {"beard": "full"}),
        (DOG, {"ears": "big"}),
        ({"joints": STICK}, {"tail": "long"}),
        ({"joints": STICK, "stance": "lying"}, None),
        ({"joints": STICK, "build": "short"}, {"build": "short"}),
    ],
)
def test_what_does_not_belong_to_the_kind_is_refused(make, figure, looks):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    r = redraw(c, pid, img, figure=figure, looks=looks)
    assert (r.status_code, r.json()["code"]) == (400, "invalid")


def test_own_text_for_what_the_dog_wears_must_not_be_blank(make):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    r = redraw(c, pid, img, figure=DOG | {"clothes": "custom", "clothes_text": " "})
    assert (r.status_code, r.json()["code"]) == (400, "style_text_missing")
