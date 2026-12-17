#!/usr/bin/env python3
"""Generate a V4 left palm alignment sheet, or a custom OpenCV ArUco marker.

Print PDF at Actual size / 100%, then measure the outside of the BLACK square.
Example: python scripts/generate_feelsight_aruco.py --output-dir docs/calibration
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
from PIL import Image

from scripts.dataset_collection.aruco_calibration import (
    DEFAULT_DICTIONARY, DEFAULT_MARKER_ID, DEFAULT_LENGTH_M, marker_dictionary, opencv,
)
from scripts.dataset_collection.palm_marker import PALM_MARKER_LENGTH_M, MARKER_CENTER_YZ_M, palm_outline_mm


def generate_marker_assets(directory, dictionary=DEFAULT_DICTIONARY, marker_id=DEFAULT_MARKER_ID,
                           length=DEFAULT_LENGTH_M, *, placement="custom"):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    length_mm = length*1000
    if not np.isfinite(length_mm) or not 10 <= length_mm <= 100:
        raise ValueError("Print-sheet black-square side must be between 10 and 100 mm")
    if placement not in ("palm", "custom"):
        raise ValueError("Placement must be palm or custom")
    if placement == "palm" and (dictionary != DEFAULT_DICTIONARY or marker_id != 0
                               or not np.isclose(length, PALM_MARKER_LENGTH_M, atol=1e-10, rtol=0)):
        raise ValueError("The palm outline requires DICT_4X4_50, ID 0 and a 30 mm black square; do not resize it")
    cv2 = opencv()
    definition = marker_dictionary(dictionary, marker_id)
    cells = definition.markerSize+2  # One-cell black border on each side.
    bits = cv2.aruco.generateImageMarker(definition, marker_id, cells, borderBits=1)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"aruco_{dictionary[5:].lower()}_id{marker_id}_{length_mm:g}mm"
    if placement == "palm":
        stem = "allegro_v4_left_palm_" + stem
    paths = {extension: directory / f"{stem}.{extension}" for extension in ("pdf", "svg", "png")}

    # One full white cell on all sides. Nearest-neighbor scaling preserves bits.
    pixels = np.pad(bits, 1, constant_values=255).repeat(100, axis=0).repeat(100, axis=1)
    dpi = cells*100/length_mm*25.4
    Image.fromarray(pixels).save(paths["png"], dpi=(dpi, dpi))

    figure = Figure(figsize=(210/25.4, 297/25.4))
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 210), ylim=(297, 0), aspect="equal")
    ax.axis("off")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
           '<rect width="210" height="297" fill="white"/>']

    def text(x, y, message, size=10, center=True):
        import html
        ax.text(x, y, message, ha="center" if center else "left", va="center", fontsize=size)
        anchor = "middle" if center else "start"
        svg.append(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" dominant-baseline="middle" '
                   f'font-family="sans-serif" font-size="{size*25.4/72:g}">{html.escape(message)}</text>')

    def line(x1, y1, x2, y2):
        ax.plot([x1, x2], [y1, y2], color="black", linewidth=.7)
        svg.append(f'<path d="M {x1:g} {y1:g} L {x2:g} {y2:g}" fill="none" stroke="black" stroke-width="0.25"/>')

    text(105, 18, "Allegro V4 LEFT - palm alignment template" if placement == "palm"
         else "FeelSight camera-to-hand calibration", 15)
    text(105, 29, f"OpenCV {dictionary} / ID {marker_id}", 12)
    text(105, 38, f"BLACK square: {length_mm:g} x {length_mm:g} mm (white margin excluded)")
    if placement == "palm":
        outline = palm_outline_mm()
        page_outline = outline * [1, -1] + [105, 65]
        closed = np.vstack([page_outline, page_outline[0]])
        ax.plot(closed[:, 0], closed[:, 1], color="black", linewidth=.7)
        svg.append('<path d="M ' + ' L '.join(f'{x:g} {y:g}' for x, y in page_outline)
                   + ' Z" fill="none" stroke="black" stroke-width="0.25"/>')
        cx, cy = np.array(MARKER_CENTER_YZ_M)*1000 * [1, -1] + [105, 65]
        x0, y0 = cx-length_mm/2, cy-length_mm/2
        text(105, 55, "A: match the straight central top edge below the middle finger", 8)
        line(105, 58, 105, 65)
        text(105, 70, "A / FINGERS", 8)
        text(76, 87, "V4 LEFT", 9)
        text(76, 94, "PALM FACE", 8)
        text(105, 155, "B / WRIST", 8)
        text(77, 127, "C: thumb cutout", 8)
        line(94, 129, 104, 129)
        text(105, 169, "B: match the straight wrist-side bottom edge", 9)
    else:
        x0, y0 = (210-length_mm)/2, 65.
    cell = length_mm/cells
    for row, column in np.argwhere(bits == 0):
        x, y = x0+column*cell, y0+row*cell
        ax.add_patch(Rectangle((x, y), cell, cell, facecolor="black", edgecolor="none"))
        svg.append(f'<rect x="{x:.9f}" y="{y:.9f}" width="{cell:.9f}" height="{cell:.9f}" fill="black"/>')
    if placement == "palm":
        details_y = 182
        text(105, details_y, "Cut around the entire palm outline, including the thumb cutout.", 9)
        text(105, details_y+9, "Place directly on the flat palm cover. Align A, B and C together.", 9)
        text(105, details_y+18, "Use one thin paper layer; secure with tape across the perimeter.", 9)
    else:
        text(105, y0-cell-5, "TOP / +Y", 9)
        details_y = max(169, y0+length_mm+cell+10)
        text(105, details_y, "Marker center = origin; +X right, +Y up, +Z toward you.")
        text(105, details_y+10, "Keep at least one white cell around every black edge.")
    # Physical-size ruler is independent of marker dimensions.
    ruler_y = details_y + (37 if placement == "palm" else 25)
    line(80, ruler_y, 130, ruler_y)
    for tick in range(6):
        x = 80+tick*10
        line(x, ruler_y-2, x, ruler_y+2)
    text(105, ruler_y+8, "50 mm scale check")
    messages = (
        "Print this PDF/SVG at Actual size / 100%. Disable Fit to page.",
        "Measure both sides of the black square after printing.",
        "Attach to a flat, rigid, matte support. Keep the marker unobstructed.",
        "Custom marker: supply the matching fixture reference JSON.",
        "Keep camera and hand base fixed after calibration.",
        "Instructions: docs/feelsight_camera_calibration.md",
    )
    if placement == "palm":
        messages = ("Print at Actual size / 100%. Disable Fit to page and mirroring.",
                    "Check the 50 mm ruler and 30 mm black square before cutting.",
                    "GUI placement: V4 left palm. The marker pose is supplied automatically.",
                    "No backing board, foam tape or stand-off under this template.",
                    "Instructions: docs/feelsight_camera_calibration.md")
    offsets = (61, 70, 79, 88, 97) if placement == "palm" else (50, 59, 68, 77, 86, 95)
    for offset, message in zip(offsets, messages):
        text(105, details_y+offset, message, 9)
    # No tight bounding box: it would change the requested physical print scale.
    figure.savefig(paths["pdf"], format="pdf")
    if placement == "palm":
        # A standalone marker lacks the placement outline: export the whole sheet.
        figure.savefig(paths["png"], dpi=150)
    svg.append("</svg>")
    paths["svg"].write_text("\n".join(svg)+"\n")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=REPO / "docs/calibration")
    parser.add_argument("--dictionary", default=DEFAULT_DICTIONARY)
    parser.add_argument("--id", type=int, default=DEFAULT_MARKER_ID)
    parser.add_argument("--placement", choices=("palm", "custom"), default="palm")
    parser.add_argument("--length-mm", type=float, help="Default: palm 30 mm, custom 40 mm")
    args = parser.parse_args()
    length = args.length_mm/1000 if args.length_mm is not None else (
        PALM_MARKER_LENGTH_M if args.placement == "palm" else DEFAULT_LENGTH_M)
    for kind, path in generate_marker_assets(args.output_dir, args.dictionary, args.id, length, placement=args.placement).items():
        print(f"{kind.upper()}: {path}")


if __name__ == "__main__":
    main()
