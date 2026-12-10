"""Camera resolution settings shared by the GUI and capture workers."""
import re


DIGIT_RESOLUTIONS = {"QVGA": (320, 240), "VGA": (640, 480)}
DEFAULT_CAMERA_SETTINGS = dict(digit_resolution="QVGA", realsense_rgb_resolution="640x480",
                               realsense_depth_resolution="640x480")


def parse_resolution(value):
    """Parse native width x height, bounding allocations before starting devices."""
    match = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", str(value))
    if match is None:
        raise ValueError("Resolution must be WIDTHxHEIGHT, e.g. 640x480")
    width, height = map(int, match.groups())
    if not (16 <= width <= 3840 and 16 <= height <= 2160):
        raise ValueError("Resolution must be between 16x16 and 3840x2160; camera support is checked on connection")
    return width, height
