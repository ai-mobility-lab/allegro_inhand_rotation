"""Kinematics, joint mapping and depth encoding for stock NeuralFeels loaders."""
import numpy as np
from scipy.spatial.transform import Rotation

from .conventions import NEURALFEELS_TIP_TO_CAMERA

# Kinematic chain of NeuralFeels' data/assets/allegro/allegro_digit_left_ball.urdf, copied
# verbatim (including its rounded tip yaws) so FK matches the stock loader without that repo.
# (parent, child, origin xyz, origin rpy, revolute axis or None if fixed, joint number)
ALLEGRO_JOINTS = [
    ('base_link', 'link_8.0', (0, .0435, -.001542), (-.08726646255, 0, 0), (0, 0, 1), 8),
    ('link_8.0', 'link_9.0', (0, 0, .0164), (0, 0, 0), (0, 1, 0), 9),
    ('link_9.0', 'link_10.0', (0, 0, .054), (0, 0, 0), (0, 1, 0), 10),
    ('link_10.0', 'link_11.0', (0, 0, .0384), (0, 0, 0), (0, 1, 0), 11),
    ('link_11.0', 'link_11.0_tip', (0, 0, .0147), (0, 0, -1.57), None, None),
    ('base_link', 'link_4.0', (0, 0, .0007), (0, 0, 0), (0, 0, 1), 4),
    ('link_4.0', 'link_5.0', (0, 0, .0164), (0, 0, 0), (0, 1, 0), 5),
    ('link_5.0', 'link_6.0', (0, 0, .054), (0, 0, 0), (0, 1, 0), 6),
    ('link_6.0', 'link_7.0', (0, 0, .0384), (0, 0, 0), (0, 1, 0), 7),
    ('link_7.0', 'link_7.0_tip', (0, 0, .0147), (0, 0, 0), None, None),
    ('base_link', 'link_0.0', (0, -.0435, -.001542), (.08726646255, 0, 0), (0, 0, 1), 0),
    ('link_0.0', 'link_1.0', (0, 0, .0164), (0, 0, 0), (0, 1, 0), 1),
    ('link_1.0', 'link_2.0', (0, 0, .054), (0, 0, 0), (0, 1, 0), 2),
    ('link_2.0', 'link_3.0', (0, 0, .0384), (0, 0, 0), (0, 1, 0), 3),
    ('link_3.0', 'link_3.0_tip', (0, 0, .0147), (0, 0, 1.57), None, None),
    ('base_link', 'link_12.0', (-.0182, -.019333, -.045987), (0, -1.65806278845, 1.5707963259), (1, 0, 0), 12),
    ('link_12.0', 'link_13.0', (-.027, -.005, .0399), (0, 0, 0), (0, 0, -1), 13),
    ('link_13.0', 'link_14.0', (0, 0, .0177), (0, 0, 0), (0, 1, 0), 14),
    ('link_14.0', 'link_15.0', (0, 0, .0514), (0, 0, 0), (0, 1, 0), 15),
    ('link_15.0', 'link_15.0_tip', (0, 0, .0303), (0, 0, 1.047), None, None),
]
# NeuralFeels labels the two outer fingers opposite to the simulator URDF.
SOURCE_FINGERS = {'index': 'ring', 'middle': 'middle', 'ring': 'index', 'thumb': 'thumb'}
EXPORT_JOINT_NUMBERS = [8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15]


class NeuralFeelsAllegro:
    """NumPy FK equivalent to stock Allegro.get_fk, with numeric URDF joint order.

    In the stock loader, the index/ring swap followed by torchkin's traversal map
    assigns saved q[i] to joint_i.0. Do not repeat either permutation here.
    """
    def __init__(self):
        self.joints = []
        for parent, child, xyz, rpy, axis, number in ALLEGRO_JOINTS:
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
            transform[:3, 3] = xyz
            self.joints.append((parent, child, transform, None if axis is None else np.array(axis, float), number))

    def poses(self, q, base):
        transforms = {'base_link': base}
        for parent, child, origin, axis, number in self.joints:
            motion = np.eye(4)
            if number is not None:
                motion[:3, :3] = Rotation.from_rotvec(axis * q[number]).as_matrix()
            transforms[child] = transforms[parent] @ origin @ motion
        tips = np.stack([transforms[f'link_{i}.0_tip'] for i in [3, 7, 11, 15]])
        return tips, tips @ NEURALFEELS_TIP_TO_CAMERA


def depth_encoding(frames, requested_scale):
    """Fit stock depth/scale + cam_dist to the episode, reserving zero for no contact."""
    lower, upper = np.inf, -np.inf
    for frame in frames:
        for sample in frame.values():
            depths = sample['depth'][np.isfinite(sample['depth'])]
            if len(depths):
                lower, upper = min(lower, float(depths.min())), max(upper, float(depths.max()))
    if not np.isfinite(lower):
        return requested_scale, -.022
    scale = min(requested_scale, 253.0/max(upper-lower, 1e-9))
    return scale, lower-1.0/scale


def encode_depth(depth, scale, cam_dist):
    valid = np.isfinite(depth)
    encoded = np.zeros(depth.shape, dtype=np.uint8)
    encoded[valid] = np.clip(np.rint((depth[valid]-cam_dist)*scale), 1, 255).astype(np.uint8)
    return encoded, valid.astype(np.uint8)*255
