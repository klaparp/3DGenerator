import io
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest
import trimesh

from app.mesh import export

from .conftest import upload, wait

MODEL = "3D/3dmodel.model"
CONFIG = "Metadata/model_settings.config"
ALL = {"wall_loops": "3", "sparse_infill_density": "15%", "layer_height": "0.12", "enable_support": "1"}


@pytest.fixture
def plain(tmp_path):
    m = trimesh.creation.box((10, 10, 10))
    m.metadata["face_colours"] = np.array([[255, 0, 0, 255]] * 6 + [[0, 0, 255, 255]] * 6, np.uint8)
    export.write_3mf(m, tmp_path / "model.3mf")
    return tmp_path / "model.3mf"


def read(data: bytes) -> zipfile.ZipFile:
    z = zipfile.ZipFile(io.BytesIO(data))
    assert z.testzip() is None
    assert len(z.namelist()) == len(set(z.namelist()))
    return z


def settings_of(z: zipfile.ZipFile) -> tuple[ET.Element, dict[str, str]]:
    (obj,) = ET.fromstring(z.read(CONFIG)).findall("object")
    return obj, {m.get("key"): m.get("value") for m in obj.findall("metadata")}


@pytest.mark.parametrize(("key", "value"), ALL.items())
def test_only_the_chosen_setting_is_written(plain, key, value):
    obj, found = settings_of(read(export.with_settings(plain, {key: value}, "katt")))
    assert found == {"name": "katt", key: value, "extruder": "1"}
    assert obj.get("id") == "1"
    (part,) = obj.findall("part")
    assert part.attrib == {"id": "1", "subtype": "normal_part"}


def test_one_colour_leaves_the_model_untouched(tmp_path):
    path = tmp_path / "model.3mf"
    export.write_3mf(trimesh.creation.box((10, 10, 10)), path)
    before = path.read_bytes()
    old, new = read(before), read(export.with_settings(path, ALL, "katt"))
    assert path.read_bytes() == before
    assert new.read(MODEL) == old.read(MODEL)
    assert "extruder" not in settings_of(new)[1]
    assert b'Extension="config"' in new.read("[Content_Types].xml")
    assert b'Extension="model"' in new.read("[Content_Types].xml")
    assert sorted(new.namelist()) == sorted([*old.namelist(), CONFIG])


def test_colours_become_painted_filaments_in_the_order_of_the_page(plain):
    """Bambu Studio showed one colour when only the materials extension was there (owner, 2026-12-31)."""
    old = read(plain.read_bytes()).read(MODEL)
    for colours, red, blue in (
        ([], "8", "4"),  # as in the file: sorted
        (["#FF0000", "#0000FF"], "4", "8"),
        (["#00ff00", "#0000ff", "#0000FF", "#FF0000"], "8", "4"),  # unused and repeated ones take no filament
    ):
        new = read(export.with_settings(plain, ALL, "katt", colours)).read(MODEL)
        assert re.sub(rb' paint_color="\w+"', b"", new) == old
        painted = [t.get("paint_color") for t in ET.fromstring(new).iter() if t.tag.endswith("triangle")]
        assert painted == [red] * 6 + [blue] * 6


def test_paint_codes_are_those_of_the_slicers():
    assert export.PAINT[:17] == "4 8 0C 1C 2C 3C 4C 5C 6C 7C 8C 9C AC BC CC DC EC".split()
    assert export.PAINT[17:] == "0FC 1FC 2FC 3FC 4FC 5FC 6FC 7FC 8FC 9FC AFC BFC CFC DFC EFC".split()
    assert len(set(export.PAINT)) == len(export.PAINT) >= 26  # 8 of the figure, base, text and 16 painted


def test_special_characters_are_escaped(plain):
    name = """Åke's <katt> & "hund" />"""
    obj, found = settings_of(read(export.with_settings(plain, ALL, name)))
    assert found["name"] == name
    assert obj.find("part/metadata").get("value") == name


@pytest.fixture
def printed(make):
    c = make()
    pid, img = upload(c, name="Åke & <co>.png")
    r = c.post(f"/api/projects/{pid}/model", json={"request_id": "req-slicer-1", "image_id": img, "engine": "relief"})
    assert r.status_code == 202, r.text
    return c, f"/api/prints/{wait(c, pid)['prints'][0]['id']}"


def test_download_with_settings(printed):
    c, url = printed
    plain = c.get(f"{url}/3mf")
    assert CONFIG not in read(plain.content).namelist()
    r = c.get(f"{url}/3mf?walls=10&infill=0&layer=0.28&supports=0")
    assert r.status_code == 200
    for header in ("content-disposition", "content-type"):
        assert r.headers[header] == plain.headers[header]
    z = read(r.content)
    assert z.read(MODEL) == read(plain.content).read(MODEL)
    assert settings_of(z)[1] == {
        "name": "Åke & <co>",
        "wall_loops": "10",
        "sparse_infill_density": "0%",
        "layer_height": "0.28",
        "enable_support": "0",
    }
    assert c.get(f"{url}/3mf").content == plain.content  # the stored file is not changed
    assert c.get(f"{url}/stl?walls=3").content == c.get(f"{url}/stl").content


@pytest.mark.parametrize(
    "query",
    ["walls=0", "walls=11", "walls=2.5", "walls=", "infill=-1", "infill=101", "infill=15%25", "layer=0.07"]
    + ["layer=0.29", "layer=nan", "supports=2", "supports=yes"],
)
def test_bad_settings_are_refused(printed, query):
    c, url = printed
    r = c.get(f"{url}/3mf?{query}")
    assert (r.status_code, r.json()) == (400, {"code": "invalid", "detail": query.split("=")[0]})
