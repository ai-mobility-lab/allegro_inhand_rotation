"""Nominal ArUco placement located by the stock V4 left palm-cover outline.

The outline, face plane and URDF visual transform are checked against the shipped
mesh. Physical cover fit and paper flatness must also match; CAD is not metrology.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
PALM_MESH = REPO / "assets/allegro/meshes/allegro/base_link_left.obj"
PALM_MESH_SHA256 = "10ecd4f66d1eea541e49ee33daedea1b9efedea0f9b3386280f26812344c576b"
PALM_PRESET_ID = "allegro_v4_left_palm_outline_v1"
PALM_PRESET_LABEL = "V4 left palm — align full-size paper outline"
PALM_MARKER_LENGTH_M = .03
PALM_FACE_X_M = .0113
PAPER_THICKNESS_M = .0001
MARKER_CENTER_YZ_M = (.025, -.030)


def palm_marker_pose():
    """Printed +X along base +Y, printed +Y along base +Z; face normal is base +X."""
    return np.array([[0., 0., 1., PALM_FACE_X_M + PAPER_THICKNESS_M],
                     [1., 0., 0., MARKER_CENTER_YZ_M[0]],
                     [0., 1., 0., MARKER_CENTER_YZ_M[1]],
                     [0., 0., 0., 1.]])


def palm_reference(urdf, side):
    """Enable the preset only for the matching left-hand palm visual geometry."""
    if side != "left":
        raise ValueError("The palm outline preset is for the stock V4 LEFT cover only")
    root = ET.parse(urdf).getroot()
    base = root.find("./link[@name='base_link']")
    visuals = [] if base is None else base.findall("visual")
    for visual in visuals:
        mesh = visual.find("geometry/mesh")
        if mesh is None:
            continue
        filename = Path(urdf).resolve().parent / mesh.get("filename", "")
        if not filename.is_file() or hashlib.sha256(filename.read_bytes()).hexdigest() != PALM_MESH_SHA256:
            continue
        origin = visual.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")
        scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        if (xyz.shape != (3,) or rpy.shape != (3,) or scale.shape != (3,)
                or not np.allclose(xyz, 0, atol=1e-8, rtol=0)
                or not np.allclose(scale, 1, atol=1e-8, rtol=0)
                or not np.allclose(Rotation.from_euler("xyz", rpy).as_matrix(),
                                   Rotation.from_euler("x", -np.pi/2).as_matrix(), atol=2e-6, rtol=0)):
            continue
        return dict(id=PALM_PRESET_ID, label=PALM_PRESET_LABEL,
                    dictionary="DICT_4X4_50", marker_id=0, length_m=PALM_MARKER_LENGTH_M,
                    marker_to_hand=palm_marker_pose().tolist(),
                    reference="stock left palm cover, full-size outline aligned at A/B/C",
                    mesh_sha256=PALM_MESH_SHA256, palm_face_x_m=PALM_FACE_X_M,
                    nominal_paper_thickness_m=PAPER_THICKNESS_M,
                    accuracy="nominal CAD geometry; physical outline fit and flatness must match")
    raise ValueError("This URDF's palm mesh/visual transform does not match the V4 left outline preset")


def palm_outline_mm():
    """Extract the perimeter of the flat +X palm cover, in base (Y,Z) millimeters."""
    if hashlib.sha256(PALM_MESH.read_bytes()).hexdigest() != PALM_MESH_SHA256:
        raise ValueError("Palm mesh changed; the placement preset and print template need review")
    lines = PALM_MESH.read_text().splitlines()
    vertices = np.array([[float(x) for x in line.split()[1:4]] for line in lines if line.startswith("v ")])*1000
    faces = np.array([[int(x.split("/")[0])-1 for x in line.split()[1:4]] for line in lines if line.startswith("f ")])
    # Exact -90 degree X rotation (URDF stores a rounded -1.570795 radians).
    vertices = vertices[:, [0, 2, 1]] * [1, 1, -1]
    faces = faces[np.all(np.abs(vertices[faces, 0]-PALM_FACE_X_M*1000) < .002, axis=1)]
    vertices, indices = np.unique(np.round(vertices, 3), axis=0, return_inverse=True)
    faces = indices[faces]
    counts = Counter(tuple(sorted(edge)) for f in faces for edge in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])))
    neighbors = defaultdict(list)
    for (a, b), count in counts.items():
        if count == 1:
            neighbors[a].append(b)
            neighbors[b].append(a)
    if not neighbors or any(len(n) != 2 for n in neighbors.values()):
        raise ValueError("Expected one closed palm-cover perimeter")
    start = min(neighbors)
    chain, previous, current = [start], None, start
    while True:
        following = next(v for v in neighbors[current] if v != previous)
        if following == start:
            break
        if following in chain:
            raise ValueError("Invalid palm-cover perimeter")
        chain.append(following)
        previous, current = current, following
    if len(chain) != len(neighbors):
        raise ValueError("Unexpected additional palm-cover perimeter")
    return vertices[chain, 1:]
