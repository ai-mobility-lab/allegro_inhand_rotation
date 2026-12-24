#!/usr/bin/env python3
"""Print lemon ArUco targets or check visibility in a saved FeelSight episode.

    python3 scripts/feelsight_lemon_markers.py sheet
    python3 scripts/feelsight_lemon_markers.py check data/feelsight_real/ycb_014_lemon/00

Only sheet generation needs ReportLab. Checking reads the front JPEGs and never
changes the recording. Corner observations alone do not determine object pose.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


REPO = Path(__file__).resolve().parents[1]
DICTIONARY = "DICT_4X4_50"
# Black side (mm) -> printed IDs. Reserve 0 for the palm. IDs 17, 37 and 38
# occurred as false detections in the four original, unmarked recordings.
SETS = {12: range(1, 13), 9: range(21, 33), 15: range(41, 49)}
SHEET = REPO / "output/pdf/feelsight_lemon_aruco.pdf"


def lemon_dictionary():
    if not hasattr(getattr(cv2, "aruco", None), "ArucoDetector"):
        raise RuntimeError("OpenCV with ArUco >= 4.7 required. See feelsight_gui_requirements.txt.")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))


def print_sheet(path):
    """Draw at 1:1 scale in mm, with the origin at the top left of the page."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfgen.canvas import Canvas

    dictionary = lemon_dictionary()
    path.parent.mkdir(parents=True, exist_ok=True)
    page = Canvas(str(path), pagesize=A4, invariant=1)
    page.setTitle("FeelSight | YCB 014 lemon | ArUco targets")
    page.setAuthor("FeelSight deployment")
    ink, teal, gray, rule = ("#132C3A", "#07685F", "#435963", "#AFBEC1")

    def label(x, y, value, size=9, color=ink, bold=False, align="left"):
        page.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        page.setFillColor(HexColor(color))
        draw = {"left": page.drawString, "center": page.drawCentredString,
                "right": page.drawRightString}[align]
        draw(x * mm, (297 - y) * mm, value)

    def line(x, y, u, v, color=rule, width=.18):
        page.setStrokeColor(HexColor(color))
        page.setLineWidth(width * mm)
        page.line(x * mm, (297 - y) * mm, u * mm, (297 - v) * mm)

    def marker(x, y, side, tag_id):
        # The black edge spans 6 cells. Preserve one white cell on every side.
        bits = cv2.aruco.generateImageMarker(dictionary, tag_id, 6, borderBits=1)
        cell = side / 6
        left, top = x - side / 2, y - side / 2
        page.setFillGray(0)
        page.rect(left * mm, (297 - top - side) * mm, side * mm, side * mm, fill=1, stroke=0)
        page.setFillGray(1)
        for r, c in np.argwhere(bits == 255):
            page.rect((left + c * cell) * mm, (297 - top - (r + 1) * cell) * mm,
                      cell * mm, cell * mm, fill=1, stroke=0)
        # Short trim marks are entirely outside the white quiet zone.
        for dx in (-1, 1):
            for dy in (-1, 1):
                u, v = x + dx * 4 * cell, y + dy * 4 * cell
                line(u + dx * .2, v, u + dx * 1.3, v, gray, .14)
                line(u, v + dy * .2, u, v + dy * 1.3, gray, .14)
        label(x, y + 4 * cell + 4.5, f"ID {tag_id:02d}", 8, gray, True, "center")

    label(15, 16, "FEELSIGHT     /     YCB 014 LEMON     /     " + DICTIONARY, 9, teal, True)
    label(15, 28, "Lemon tracking markers", 23, ink, True)
    label(170, 16, "50 mm scale check", 9, ink, True, "center")
    line(145, 25, 195, 25, ink, .32)
    for i in range(11):
        x = 145 + i * 5
        line(x, 25, x, 21 if i % 2 == 0 else 23, ink, .28)
    label(15, 37, "Print on matte white stock at Actual size (100%). Turn off scaling and mirroring. Check the ruler before cutting.")
    label(15, 42, "Choose one set. Cut at the corner marks and keep the white border. Check the width and height of a black square.")

    def section(y, letter, title, side):
        line(15, y - 6.5, 195, y - 6.5)
        label(15, y, letter, 12, teal, True)
        label(24, y, title, 11, ink, True)
        label(195, y, f"{side} mm black square     /     {side * 4 // 3} mm cut size", 9, gray, True, "right")

    section(55, "A", "First trial", 12)
    section(126, "B", "Compact set for higher resolution", 9)
    for side, y, pitch in [(12, 72, 28), (9, 142, 23)]:
        for i, tag_id in enumerate(SETS[side]):
            row, column = divmod(i, 6)
            marker(28 + 28 * column + 14 * row, y + row * pitch, side, tag_id)
    section(190, "C", "Large set for flatter surfaces", 15)
    for i, tag_id in enumerate(SETS[15]):
        marker(24.5 + 23 * i, 209, 15, tag_id)

    line(15, 233, 195, 233)
    # View down the long axis. Dots indicate centers in two staggered bands.
    for i in range(12):
        angle = np.deg2rad(30 * i)
        x, y = 38 + 17 * np.sin(angle), 255 - 17 * np.cos(angle)
        page.setStrokeColor(HexColor(teal))
        page.setLineWidth(.28 * mm)
        page.setFillColor(HexColor(teal if i % 2 == 0 else "#FFFFFF"))
        page.circle(x * mm, (297 - y) * mm, 3.4 * mm, stroke=1, fill=1)
        tag_id = i // 2 + (7 if i % 2 else 1)
        label(x, y + .97, f"{tag_id:02d}", 7.5, teal if i % 2 else "#FFFFFF", True, "center")
    label(38, 254, "SET A", 9, ink, True, "center")
    label(38, 259, "End view", 8, gray, align="center")
    label(66, 242, "Placement for the first trial", 12, ink, True)
    label(66, 249, "On a 69 mm lemon, start two bands about 12 mm either side of the midpoint.")
    label(66, 254, "Look along the long axis. Space IDs 01-06 evenly around the near band.")
    label(66, 259, "Offset IDs 07-12 by 30 degrees on the far band. Skip finger contact areas.")
    label(66, 267, "Keep the codes flat. Check for creases, lifting edges and slipping tags.")
    label(66, 272, "Remove the sheet from view before recording. ID 00 belongs to the palm.")
    label(15, 283, "For pose estimation, first measure each mounted tag's four black corners in the lemon frame.", 9, teal, True)
    page.save()


def visible_tags(detector, gray, allowed):
    """Exclude duplicate IDs and return the shortest projected edge per tag."""
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    counts = Counter(ids.ravel())
    result = {}
    for tag_id, points in zip(ids.ravel(), corners):
        if tag_id in allowed and counts[tag_id] == 1:
            points = points.reshape(4, 2)
            result[int(tag_id)] = float(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).min())
    return result


def check_episode(episode, side):
    folder = episode / "realsense/front/image"
    frames = sorted(folder.glob("*.jpg"), key=lambda p: int(p.stem))
    if not frames or any(int(frame.stem) != i for i, frame in enumerate(frames)):
        raise ValueError(f"Expected consecutive front images from 0.jpg in {folder}")
    dictionary = lemon_dictionary()
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 2
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    counts, per_id, edges = Counter(), Counter(), []
    for frame in frames:
        gray = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Unreadable image: {frame}")
        tags = visible_tags(detector, gray, SETS[side])
        counts[min(len(tags), 2)] += 1
        per_id.update(tags.keys())
        edges.extend(tags.values())
    print(f"{len(frames)} frames, {side} mm set. Counts measure visibility only.")
    for i, name in enumerate(["No tags", "One tag", "Two or more tags"]):
        print(f"{name}: {counts[i]} ({100 * counts[i] / len(frames):.1f}%)")
    if edges:
        print(f"Shortest edge across detections, median: {np.median(edges):.1f} px")
    print("Frames per ID:", "  ".join(f"{i:02d}={per_id[i]}" for i in SETS[side]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sheet = commands.add_parser("sheet", help="Generate the printable A4 PDF (needs reportlab)")
    sheet.add_argument("--output", type=Path, default=SHEET)
    check = commands.add_parser("check", help="Count visible markers in a recorded episode")
    check.add_argument("episode", type=Path)
    check.add_argument("--size-mm", choices=SETS, type=int, default=12, help="Black square side (default 12)")
    args = parser.parse_args()
    try:
        if args.command == "sheet":
            print_sheet(args.output)
            print(args.output)
        else:
            check_episode(args.episode, args.size_mm)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
