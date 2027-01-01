"""Face and body choices: the words that reach the image model, and what the API accepts."""

import json
import sqlite3

import numpy as np
import pytest

from app import pose, styles

from . import fake_openrouter
from .conftest import upload, wait
from .test_local3d import STICK, redraw

FIGURE = dict(joints=STICK, stance="standing", clothes="keep", clothes_text="", proportions="natural")
# The prompts as they were before looks existed. Nothing chosen must give exactly these.
CARTOON3D = (
    "a stylised 3D cartoon character from an animated family film, with a slightly larger head, big expressive eyes, "
    "simplified rounded shapes and smooth skin or fur without fine texture"
)
BUILD = (
    "Redraw the attached picture as a collectible vinyl toy figure with simplified chunky proportions and smooth glossy "
    "surfaces. Keep the main subject recognisable: same pose, clothing, colours and distinctive features. Show exactly "
    "one complete subject, fully inside the frame and centred, seen slightly from the front. Plain pure white "
    "background, even soft lighting, no shadows on the background. Make thin parts such as fingers, hair strands, "
    "straps and ears thicker and connected, suitable for 3D printing. No text, no logos, no frame, no extra objects. "
    "Extra wishes: a red cap"
)
LOCAL = (
    f"Turn the subject of this picture into {CARTOON3D}. This must clearly look like the described style and not like "
    "a photo. Keep who it is recognisable: face shape, hair, markings, colours, clothing and pose. Show the one main "
    "subject alone, complete with the top of the head, centred with empty space around it. Replace the background with "
    "plain pure white. Flat even light from the front, without shadows or highlights on the face, body or background. "
    "Thin parts such as hair strands, whiskers and straps become thick solid shapes or are left out. No text. "
    "Extra wishes: a red cap"
)
FULL = (
    f"Draw the character from picture 1 as a complete full-body figure, turned into {CARTOON3D}. Picture 1 decides who "
    "it is: keep the face shape, hair, beard, glasses, markings and colours recognisable. Picture 2 is a coloured stick "
    "figure and decides only the pose: put the head, arms, hands, legs and feet exactly where they are in picture 2, "
    "and do not draw the stick figure itself. The figure is standing on both feet. The arm on the left side of the "
    "picture is bent and raised, with the hand up next to the head. The leg on the left side of the picture is "
    "straight. The arm on the right side of the picture is hanging down along the body. The leg on the right side of "
    "the picture is straight. Body: BODY. Clothes: the same clothes as in the picture, continued naturally over the "
    "whole body with matching trousers and shoes. The whole figure is visible from the top of the head to the soles of "
    "the shoes, seen straight from the front, alone, with empty space around it. Plain pure white background. Flat even "
    "light from the front, without shadows or highlights. Thin parts become thick solid shapes. No text, no floor, no "
    "extra objects. Extra wishes: a red cap"
)
OLD_BODIES = {
    "natural": "natural body proportions",
    "bighead": "a caricature body: the head is about a third of the total height, on a small but complete body",
    "strong": "a broad-shouldered muscular body",
    "round": "a soft, round and sturdy body",
}
KEEP = dict.fromkeys(styles.LOOKS, "keep")


def prompts(looks, proportions="natural", style="cartoon3d"):
    return (
        styles.build_prompt(style, "", looks),
        styles.local_prompt(style, "", looks),
        styles.figure_prompt(style, "", FIGURE | {"proportions": proportions}, looks),
    )


@pytest.mark.parametrize("looks", [None, {}, KEEP])
def test_nothing_chosen_gives_the_old_prompts_to_the_byte(looks):
    assert styles.build_prompt("toy", "a red cap", looks) == BUILD
    assert styles.local_prompt("cartoon3d", "a red cap", looks) == LOCAL
    for name, body in OLD_BODIES.items():
        figure = FIGURE | {"proportions": name}
        assert styles.figure_prompt("cartoon3d", "a red cap", figure, looks) == FULL.replace("BODY", body)


def test_a_woman_gets_a_clean_face_and_nothing_asks_to_keep_a_beard():
    for text in prompts({"sex": "female"}):
        assert f"Make the character a woman. {styles._CLEAN_FACE}" in text
        assert "These choices override the picture." in text
    assert "keep the face shape, hair, glasses, markings and colours" in prompts({"sex": "female"})[2]


@pytest.mark.parametrize("beard", ["stubble", "moustache", "full"])
def test_a_chosen_beard_wins_over_woman(beard):
    text = styles.looks_text({"sex": "female", "beard": beard})
    assert styles.LOOKS["beard"][beard] in text
    assert styles._CLEAN_FACE not in text


def test_no_beard_and_a_child():
    assert styles._CLEAN_FACE in styles.looks_text({"beard": "none"})
    child = styles.looks_text({"sex": "male", "age": "child"})
    assert "a boy" in child
    assert "a man" not in child
    assert styles._CLEAN_FACE in child


def test_what_is_changed_is_no_longer_asked_to_be_kept():
    looks = {"hair": "bald", "beard": "full", "glasses": "no", "nose": "big"}
    build, local, figure = prompts(looks)
    assert "keep the markings and colours recognisable" in figure
    assert "Keep who it is recognisable: markings, colours, clothing and pose." in local
    assert "other distinctive features" in build
    # the choices come after the sentence about who it is
    assert figure.index("recognisable.") < figure.index("bald") < figure.index("Picture 2 is")
    assert local.index("Keep who it is") < local.index("bald")
    assert build.index("Keep the main subject") < build.index("bald")


@pytest.mark.parametrize(
    ("style", "gone"), [("cartoon3d", "big expressive"), ("anime", "big eyes"), ("knitted", "small bead")]
)
def test_the_style_does_not_fight_the_chosen_eyes(style, gone):
    assert gone in styles.local_prompt(style, "")
    size = "big" if style == "knitted" else "small"
    for text in prompts({"eyes": size}, style=style)[1:]:
        assert gone not in text


@pytest.mark.parametrize("proportions", ["chibi", "giant"])
@pytest.mark.parametrize("style", ["cartoon3d", "toy"])
def test_the_style_does_not_fight_a_large_head(proportions, style):
    text = prompts(None, proportions, style)[2]
    assert "slightly larger head" not in text
    assert "a large head" not in text
    assert pose.PROPORTIONS[proportions] in text


def test_the_largest_heads_are_drawn_and_explained():
    """Real weights: without a drawn head, "giant" gave the same head as the smaller sizes."""
    plain = pose.draw(STICK)
    assert pose.draw(STICK, "bighead").tobytes() == plain.tobytes()
    assert "pale disc" not in styles.figure_prompt("cartoon3d", "", FIGURE)
    areas = {}
    for size in pose.HEADS:
        areas[size] = (np.asarray(pose.draw(STICK, size)) == 235).all(axis=2).sum()
        assert "pale disc" in styles.figure_prompt("cartoon3d", "", FIGURE | {"proportions": size})
    assert 0 < areas["chibi"] < areas["giant"]


def test_every_choice_has_words():
    for name, values in styles.LOOKS.items():
        for value, words in values.items():
            assert bool(words) == (value != "keep"), (name, value)
            assert (words in styles.looks_text({name: value})) if words else not styles.looks_text({name: value})


def stored(tmp_path):
    return [json.loads(r[0]) for r in sqlite3.connect(tmp_path / "app.db").execute("SELECT params FROM jobs")]


@pytest.mark.parametrize(
    "figure", [None, {"joints": STICK, "proportions": "giant"}, FIGURE | {"proportions": "strong"}]
)
def test_choices_are_stored_and_reach_the_worker(make, tmp_path, seen, figure):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    looks = {"sex": "female", "build": "slim", "hair": "keep"}
    assert redraw(c, pid, img, looks=looks, figure=figure).status_code == 202
    assert wait(c, pid)["jobs"][0]["status"] == "done"
    assert stored(tmp_path)[0]["looks"] == {"sex": "female", "build": "slim"}
    assert "a woman" in seen[0]
    assert pose.BUILDS["slim"] in seen[0]


def test_only_real_choices_are_stored(make, tmp_path, seen):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    assert redraw(c, pid, img, looks=KEEP).status_code == 202
    wait(c, pid)
    assert "looks" not in stored(tmp_path)[0]
    assert seen[0] == styles.local_prompt("toy", "")


def test_openrouter_gets_the_choices_too(fake, ai):
    pid, img = upload(ai)
    r = redraw(ai, pid, img, provider="openrouter", looks={"mood": "happy"})
    assert r.status_code == 202
    wait(ai, pid)
    assert styles.LOOKS["mood"]["happy"] in fake.last_image["prompt"]


def test_the_lan_server_gets_the_choices_too(fake, make):
    c = make(openrouter_url=f"{fake.url}/api", local_image_url=f"{fake.url}/v1", local_image_model="m")
    pid, img = upload(c, fake_openrouter.cartoon_png())
    assert redraw(c, pid, img, provider="local", looks={"glasses": "yes"}).status_code == 202
    wait(c, pid)
    assert styles.LOOKS["glasses"]["yes"] in fake.last_image["prompt"]


@pytest.mark.parametrize("bad", [{"sex": "other"}, {"build": "huge"}, {"tail": "long"}, {"hair": None}])
def test_an_unknown_choice_is_refused(make, bad):
    c = make(local_cartoon="tests.fake_cartoon")
    pid, img = upload(c)
    r = redraw(c, pid, img, looks=bad)
    assert (r.status_code, r.json()["code"]) == (400, "invalid")
