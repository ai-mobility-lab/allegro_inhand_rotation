"""Verify the printed marker geometry and the offline visibility check."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from scripts.feelsight_lemon_markers import SHEET, SETS, check_episode, lemon_dictionary


class LemonMarkerTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("pdftoppm"), "Sheet verification needs Poppler")
    def test_printed_ids_sizes_and_white_margins(self):
        # 304.8 dpi gives 12 pixels per mm, including the 1.5 mm white margin.
        raster = subprocess.check_output(["pdftoppm", "-singlefile", "-gray", "-r", "304.8", str(SHEET)])
        gray = cv2.imdecode(np.frombuffer(raster, np.uint8), cv2.IMREAD_GRAYSCALE)
        np.testing.assert_allclose(gray.shape, [297 * 12, 210 * 12], atol=1)
        corners, ids, _ = cv2.aruco.ArucoDetector(lemon_dictionary()).detectMarkers(gray)
        sizes = {i: side for side, group in SETS.items() for i in group}
        self.assertEqual(len(sizes), 32)
        self.assertTrue(sizes.keys().isdisjoint({0, 17, 37, 38}))
        self.assertCountEqual(ids.ravel(), sizes.keys())
        for i, quad in zip(ids.ravel(), corners):
            x, y, w, h = cv2.boundingRect(quad)
            np.testing.assert_allclose([w, h], sizes[i] * 12, atol=1)
            np.testing.assert_allclose(quad[0, 0], [x, y], atol=1)
            margin = sizes[i] * 2 - 1
            patch = gray[y-margin:y+h+margin, x-margin:x+w+margin].copy()
            patch[margin:margin+h, margin:margin+w] = 255
            self.assertGreater(patch.min(), 245, f"ID {i} has ink in its white margin")

    def test_visibility_ignores_palm_other_sets_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory)
            folder = episode / "realsense/front/image"
            folder.mkdir(parents=True)
            for i, ids in enumerate([(0, 21, 41), (0, 1, 1), (0, 1), (1, 2)]):
                frame = np.full((120, 180), 255, np.uint8)
                for j, tag_id in enumerate(ids):
                    x = 20 + j * 50
                    frame[40:64, x:x+24] = cv2.aruco.generateImageMarker(lemon_dictionary(), tag_id, 24)
                self.assertTrue(cv2.imwrite(str(folder / f"{i}.jpg"), frame))
            output = io.StringIO()
            with redirect_stdout(output):
                check_episode(episode, 12)
            self.assertIn("No tags: 2 (50.0%)", output.getvalue())
            self.assertIn("One tag: 1 (25.0%)", output.getvalue())
            self.assertIn("Two or more tags: 1 (25.0%)", output.getvalue())
            self.assertIn("01=2  02=1", output.getvalue())
            (folder / "1.jpg").unlink()
            with self.assertRaisesRegex(ValueError, "consecutive"):
                check_episode(episode, 12)
