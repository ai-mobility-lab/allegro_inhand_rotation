"""Offline RGB-D/tactile montage and calibrated hand skeleton for hardware captures."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import pickle
import tempfile
import zipfile

import cv2
import numpy as np

from .aruco_calibration import CV_FROM_GL, camera_model, rigid_transform
from .conventions import FINGER_NAMES
from .deployment_capture import HandKinematics

ROOT = Path(__file__).resolve().parents[2]
# OpenCV BGR; shared by the skeleton and tactile panel titles.
FINGER_COLORS = [(80, 210, 255), (100, 240, 100), (255, 160, 80), (220, 100, 240)]


def playback_indices(times, fps):
    """Hold each synchronized sample until the next timestamp on a fixed-rate grid."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError("time must be a nonempty finite vector")
    if np.any(np.diff(times) <= 0):
        raise ValueError("time must be strictly increasing")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("--fps must be finite and positive")
    # Keep the final sample visible for one typical capture interval.
    tail = float(np.median(np.diff(times))) if len(times) > 1 else 1 / fps
    count = max(1, int(np.ceil((times[-1] - times[0] + tail) * fps - 1e-9)))
    # Nanosecond tolerance prevents subtraction roundoff from delaying an exact boundary.
    return np.searchsorted(times - times[0], np.arange(count) / fps + 1e-9, side="right") - 1


@contextmanager
def stream_depth(path):
    """Read one NPY frame at a time, including from compressed NPZ archives."""
    with zipfile.ZipFile(path) as archive:
        with archive.open("depth_scale.npy") as stream:
            scale = float(np.lib.format.read_array(stream, allow_pickle=False))
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("depth_scale must be finite and nonzero")
        with archive.open("depth.npy") as stream:
            version = np.lib.format.read_magic(stream)
            readers = {(1, 0): np.lib.format.read_array_header_1_0,
                       (2, 0): np.lib.format.read_array_header_2_0}
            if version not in readers:
                raise ValueError(f"Unsupported depth NPY version: {version}")
            shape, fortran, dtype = readers[version](stream)
            if len(shape) != 3 or min(shape) <= 0 or fortran or dtype.kind not in "fiu":
                raise ValueError("depth must be a nonempty C-order numeric (frames, height, width) array")
            size = shape[1] * shape[2] * dtype.itemsize

            def frames():
                for _ in range(shape[0]):
                    raw = stream.read(size)
                    if len(raw) != size:
                        raise ValueError("Truncated depth archive")
                    yield np.frombuffer(raw, dtype=dtype).reshape(shape[1:])

            yield shape, scale, frames()


def color_depth(raw, scale, near, far):
    # FeelSight stores negative camera-Z: metric distance = -encoded / scale.
    distance = -raw.astype(np.float32) / scale
    valid = np.isfinite(distance) & (distance > 0) & (distance >= near) & (distance <= far)
    encoded = np.zeros(raw.shape, dtype=np.uint8)
    encoded[valid] = np.clip((distance[valid] - near) / (far - near) * 255, 0, 255).astype(np.uint8)
    result = cv2.applyColorMap(encoded, cv2.COLORMAP_TURBO)
    result[~valid] = 0
    return result


def pose_at(poses, index, count, name):
    poses = np.asarray(poses)
    if poses.shape == (count, 4, 4):
        poses = poses[index]
    return rigid_transform(poses, name)


def project_points(points, camera_pose, base_pose, matrix, distortion):
    """Hand-local points -> world -> OpenCV camera -> native RGB pixels."""
    camera_from_base = np.linalg.inv(camera_pose @ CV_FROM_GL) @ base_pose
    points = np.asarray(points) @ camera_from_base[:3, :3].T + camera_from_base[:3, 3]
    pixels = np.full((len(points), 2), np.nan)
    valid = points[:, 2] > .01
    if valid.any():
        pixels[valid] = cv2.projectPoints(points[valid], np.zeros(3), np.zeros(3),
                                         matrix, distortion)[0].reshape(-1, 2)
    return pixels


def draw_hand(image, lines, camera_pose, base_pose, matrix, distortion):
    image = image.copy()
    for points, color in zip(lines, FINGER_COLORS):
        pixels = project_points(points, camera_pose, base_pose, matrix, distortion)
        valid = np.isfinite(pixels).all(axis=1) & (np.abs(pixels) < 100000).all(axis=1)
        rounded = np.rint(np.nan_to_num(pixels)).astype(np.int32)
        for j in range(len(points) - 1):
            if valid[j] and valid[j + 1]:
                a, b = tuple(rounded[j]), tuple(rounded[j + 1])
                cv2.line(image, a, b, (15, 15, 15), 5, cv2.LINE_AA)
                cv2.line(image, a, b, color, 2, cv2.LINE_AA)
        for point in rounded[valid]:
            cv2.circle(image, tuple(point), 4, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(image, tuple(point), 2, color, -1, cv2.LINE_AA)
    return image


def resolve_hand(data, override=None):
    capture = data.get("capture", {})
    signature = capture.get("calibration", {}).get("camera_calibration", {}).get("hand", {})
    recorded = capture.get("settings", {}).get("urdf") or signature.get("urdf")
    candidates = [Path(override).expanduser()] if override else []
    if not override and recorded:
        path = Path(recorded).expanduser()
        candidates.extend([path, ROOT / path, ROOT / "assets" / "allegro" / path.name])
    urdf = next((p.resolve() for p in candidates if p.is_file()), None)
    if urdf is None:
        raise ValueError("Recorded hand URDF cannot be found; supply --urdf PATH")
    expected = signature.get("urdf_sha256")
    if expected and hashlib.sha256(urdf.read_bytes()).hexdigest() != expected:
        raise ValueError(f"URDF differs from the recorded calibration: {urdf}")
    side = data["allegro"].get("hand_side", signature.get("hand_side"))
    if side not in ("left", "right"):
        raise ValueError("allegro.hand_side must identify the recorded left/right hand")
    if data["allegro"].get("joint_order") != "physical index, middle, ring, thumb; four joints each":
        raise ValueError("Expected hardware capture joint order: physical index, middle, ring, thumb")
    return HandKinematics(urdf, side), urdf


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    return image


def panel(canvas, image, x, y, width, height, label, color=(235, 235, 235)):
    cv2.putText(canvas, label, (x + 10, y + 22), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    y, height = y + 32, height - 32
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x, y = x + (width - w) // 2, y + (height - h) // 2
    canvas[y:y + h, x:x + w] = resized


def render_real_video(episode, output, *, camera=None, fps=20., width=1280,
                      near=.1, far=1., urdf=None, max_frames=None):
    if width < 640 or width % 8:
        raise ValueError("--width must be a multiple of 8, at least 640")
    if not (np.isfinite([near, far]).all() and 0 <= near < far):
        raise ValueError("Require finite 0 <= --depth-near < --depth-far (meters)")
    if max_frames is not None and max_frames <= 0:
        raise ValueError("--max-frames must be positive")
    # data.pkl is the collector's metadata format; read only trusted recordings.
    with (episode / "data.pkl").open("rb") as stream:
        data = pickle.load(stream)
    cameras = sorted(data["realsense"])
    if not cameras:
        raise ValueError("No recorded RealSense cameras")
    camera = camera or ("front" if "front" in cameras else cameras[0])
    if camera not in cameras:
        raise ValueError(f"Unknown camera {camera!r}; available: {', '.join(cameras)}")
    info, hand = data["realsense"][camera], data["allegro"]
    matrix, distortion = camera_model(info)
    kinematics, urdf_path = resolve_hand(data, urdf)
    times = np.asarray(data["time"], dtype=float)
    playback_indices(times, fps)  # Validate even timestamps beyond a preview selection.
    count = len(times)
    joints = np.asarray(hand["joint_state"])
    if joints.shape != (count, 16) or not np.isfinite(joints).all():
        raise ValueError(f"Expected finite joint_state of shape ({count}, 16)")
    selected = min(count, max_frames) if max_frames is not None else count
    indices = playback_indices(times[:selected], fps)
    streams = [episode / "realsense" / camera / "image"]
    streams += [episode / "allegro" / finger / "image" for finger in FINGER_NAMES]
    expected = {f"{i}.jpg" for i in range(count)}
    for stream in streams:
        if {p.name for p in stream.glob("*.jpg") if p.is_file()} != expected:
            raise ValueError(f"Expected synchronized frames 0.jpg through {count - 1}.jpg in {stream}")
    first = [read_image(stream / "0.jpg") for stream in streams]
    h, w = first[0].shape[:2]
    if (w, h) != (info["intrinsics"]["w"], info["intrinsics"]["h"]):
        raise ValueError("RGB dimensions differ from saved camera intrinsics")
    scene_h = 32 + 2 * round(width / 2 * h / w / 2)
    tactile_h = 32 + 2 * round(max(width / 4 * im.shape[0] / im.shape[1] for im in first[1:]) / 2)
    size = (width, 40 + scene_h + tactile_h + 40)
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Camera: {camera}; hand URDF: {urdf_path}", flush=True)
    print(f"Rendering {selected} samples as {len(indices)} frames at {fps:g} FPS, "
          f"{size[0]}x{size[1]} ({len(indices) / fps:.2f}s)", flush=True)
    with stream_depth(episode / "realsense" / camera / "depth.npz") as (shape, scale, depths):
        if shape != (count, h, w):
            raise ValueError(f"Depth shape {shape} does not match RGB/timestamps {(count, h, w)}")
        with tempfile.TemporaryDirectory(prefix=".real_video_", dir=output.parent) as directory:
            temporary = Path(directory) / "video.mp4"
            writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            try:
                if not writer.isOpened():
                    raise RuntimeError("Could not open MP4 encoder; OpenCV needs FFmpeg support")
                source_index, rendered_index = -1, -1
                for video_index, index in enumerate(indices):
                    while source_index < index:
                        raw_depth = next(depths)
                        source_index += 1
                    if index != rendered_index:
                        images = first if index == 0 else [read_image(s / f"{index}.jpg") for s in streams]
                        if any(im.shape != ref.shape for im, ref in zip(images, first)):
                            raise ValueError(f"Image dimensions changed at frame {index}")
                        _, lines = kinematics.evaluate(joints[index])
                        camera_pose = pose_at(info["pose"], index, count, "RealSense pose")
                        base_pose = pose_at(hand["base_pose"], index, count, "hand base pose")
                        rgb = draw_hand(images[0], lines, camera_pose, base_pose, matrix, distortion)
                        depth = color_depth(raw_depth, scale, near, far)
                        canvas = np.full((size[1], width, 3), 18, dtype=np.uint8)
                        title = f"{episode.parent.name}/{episode.name} | sample {index}/{count - 1} | t={times[index] - times[0]:.3f}s"
                        cv2.putText(canvas, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .6,
                                    (240, 240, 240), 1, cv2.LINE_AA)
                        panel(canvas, rgb, 0, 40, width // 2, scene_h, f"{camera}: RGB + hand joints / links")
                        panel(canvas, depth, width // 2, 40, width // 2, scene_h, f"{camera}: depth (m)")
                        for column, (finger, im, color) in enumerate(zip(FINGER_NAMES, images[1:], FINGER_COLORS)):
                            panel(canvas, im, column * width // 4, 40 + scene_h, width // 4,
                                  tactile_h, f"{finger}: tactile RGB", color)
                        gradient = np.linspace(0, 255, width // 3).astype(np.uint8)[None, :]
                        bar = cv2.applyColorMap(np.repeat(gradient, 12, axis=0), cv2.COLORMAP_TURBO)
                        canvas[-22:-10, 12:12 + bar.shape[1]] = bar
                        cv2.putText(canvas, f"{near:g} -> {far:g} m | black: invalid / outside range",
                                    (24 + bar.shape[1], size[1] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                                    .45, (220, 220, 220), 1, cv2.LINE_AA)
                        rendered_index = index
                    writer.write(canvas)
                    if (video_index + 1) % 200 == 0:
                        print(f"  {video_index + 1}/{len(indices)} video frames", flush=True)
            finally:
                writer.release()
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError("MP4 encoder did not produce a video")
            temporary.replace(output)
    return output
