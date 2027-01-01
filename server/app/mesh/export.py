"""Writes STL, 3MF, OBJ (vertex colours) and GLB. Print formats are in millimetres with z up."""

import io
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import trimesh

FORMATS = {
    "3mf": "model/3mf",
    "stl": "model/stl",
    "obj": "model/obj",
    "glb": "model/gltf-binary",
}

TYPES, MODEL, CONFIG = "[Content_Types].xml", "3D/3dmodel.model", "Metadata/model_settings.config"
# How Bambu Studio and OrcaSlicer write "this whole triangle is filament 1, 2, 3..." (CONST_FILAMENTS in their Model.cpp).
PAINT = ["4", "8", *(f"{n:X}C" for n in range(15)), *(f"{n:X}FC" for n in range(15))]

_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
)
_RELS = (
    '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    "</Relationships>"
)


def write_3mf(m: trimesh.Trimesh, path: Path) -> None:
    """Colours use the 3MF materials extension (one colorgroup, all three corners given), which Bambu Studio imports.

    Bambu Studio looks for the literal prefix "m:" and reads p2/p3 only when they are written out.
    """
    colours = m.metadata.get("face_colours")
    namespace = group = default = ""
    rows = m.faces.tolist()
    if colours is None:
        triangles = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in rows)
    else:
        table, index = np.unique(colours[:, :3], axis=0, return_inverse=True)
        namespace = 'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02" '
        entries = "".join('<m:color color="#{:02X}{:02X}{:02X}FF"/>'.format(*c) for c in table.tolist())
        group = f'<m:colorgroup id="2">{entries}</m:colorgroup>'
        default = ' pid="2" pindex="0"'
        triangles = "".join(
            f'<triangle v1="{a}" v2="{b}" v3="{c}" pid="2" p1="{k}" p2="{k}" p3="{k}"/>'
            for (a, b, c), k in zip(rows, index.reshape(-1).tolist(), strict=True)
        )
    points = "".join(f'<vertex x="{x:.5f}" y="{y:.5f}" z="{z_:.5f}"/>' for x, y, z_ in m.vertices.tolist())
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        z.writestr(TYPES, _TYPES)
        z.writestr("_rels/.rels", _RELS)
        with z.open(MODEL, "w") as f:
            f.write(
                '<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xml:lang="en-US" '
                f'{namespace}xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
                f'{group}<object id="1" type="model"{default}><mesh><vertices>'.encode()
            )
            f.write(points.encode())
            f.write(b"</vertices><triangles>")
            f.write(triangles.encode())
            f.write(b'</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')


def with_settings(path: Path, settings: dict[str, str], name: str, colours: Sequence[str] = ()) -> bytes:
    """A copy of a 3MF of ours with per-object print settings, as Bambu Studio and OrcaSlicer read them from a
    foreign file. They only take effect when the file is opened as a project.

    A file with settings counts as a project in Bambu Studio, which then drops the colours of the materials extension
    (seen by the owner). So they are also written the slicer's own way, as painted filaments. That way has no room for
    the colours themselves: filament 1, 2, 3... follow `colours` (#RRGGBB, the order on the page), unused ones left out.
    The part element ties the object's mesh (same id) to the metadata.
    """
    with zipfile.ZipFile(path) as z:
        files = {n: z.read(n) for n in z.namelist()}
    model = files[MODEL]
    table = [c.decode() for c in re.findall(rb'<m:color color="(#[0-9A-F]{6})FF"/>', model)]
    values = dict(settings)
    if table:
        order = [c for c in dict.fromkeys(c.upper() for c in colours) if c in table]
        order += [c for c in table if c not in order]
        code = [f' paint_color="{PAINT[order.index(c)]}"'.encode() for c in table]
        files[MODEL] = re.sub(rb' p3="(\d+)"', lambda m: m[0] + code[int(m[1])], model)
        values["extruder"] = "1"
    name = f'<metadata key="name" value={quoteattr(name)}/>'
    rows = "".join(f'<metadata key="{k}" value={quoteattr(v)}/>' for k, v in values.items())
    files[CONFIG] = (
        f'<?xml version="1.0" encoding="UTF-8"?><config><object id="1">{name}{rows}'
        f'<part id="1" subtype="normal_part">{name}</part></object></config>'
    ).encode()
    xml = b'<Default Extension="config" ContentType="application/xml"/></Types>'
    files[TYPES] = files[TYPES].replace(b"</Types>", xml)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for n, content in files.items():
            z.writestr(n, content)
    return data.getvalue()


def split_colours(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """For viewing: vertices on a colour border are doubled, so the border is sharp. Normals stay smooth."""
    colours = m.metadata.get("face_colours")
    if colours is None:
        return m.copy()
    table, index = np.unique(colours, axis=0, return_inverse=True)
    key = m.faces.astype(np.int64) * len(table) + index.reshape(-1)[:, None]
    pairs, faces = np.unique(key, return_inverse=True)
    vertex, colour = np.divmod(pairs, len(table))
    return trimesh.Trimesh(
        m.vertices[vertex],
        faces.reshape(-1, 3),
        vertex_colors=table[colour],
        vertex_normals=m.vertex_normals[vertex],
        process=False,
    )


def write_obj(m: trimesh.Trimesh, path: Path) -> None:
    colour = np.asarray(m.visual.vertex_colors)[:, :3] / 255
    rows = np.c_[m.vertices, colour].tolist()
    with path.open("w") as f:
        f.write("# 3D Generator, millimetres, z up, colour per vertex\no model\n")
        f.writelines("v {:.5f} {:.5f} {:.5f} {:.4f} {:.4f} {:.4f}\n".format(*r) for r in rows)
        f.writelines(f"f {a} {b} {c}\n" for a, b, c in (m.faces + 1).tolist())


def write_all(m: trimesh.Trimesh, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_3mf(m, folder / "model.3mf")
    write_obj(m, folder / "model.obj")
    m.export(folder / "model.stl")
    glb = split_colours(m)  # glTF: metres, y up
    glb.apply_scale(0.001)
    glb.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    colour = np.asarray(glb.visual.vertex_colors).copy()  # glTF wants linear colour, ours is sRGB
    c = colour[:, :3] / 255
    colour[:, :3] = np.round(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) * 255)
    normals = glb.vertex_normals.copy()
    glb.visual = trimesh.visual.ColorVisuals(glb, vertex_colors=colour)
    glb.vertex_normals = normals
    glb.export(folder / "model.glb", include_normals=True)
