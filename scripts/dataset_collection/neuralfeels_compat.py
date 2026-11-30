"""Simulation URDF kinematics with NeuralFeels joint, finger and depth conventions."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from .conventions import NEURALFEELS_TIP_TO_CAMERA

# NeuralFeels labels the two outer fingers opposite to the simulator URDF.
SOURCE_FINGERS = {'index': 'ring', 'middle': 'middle', 'ring': 'index', 'thumb': 'thumb'}
EXPORT_JOINT_NUMBERS = [8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15]


class NeuralFeelsAllegro:
    """FK of the simulation hand, accepting joints in saved NeuralFeels order.

    Only finger/joint ordering and the tip-local camera convention are converted.
    Geometry comes from the active URDF; no correction to stock NeuralFeels is made.
    """
    def __init__(self, urdf_path):
        root = ET.parse(urdf_path).getroot()
        by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
        joint_indices = {f'joint_{number}_0': i for i, number in enumerate(EXPORT_JOINT_NUMBERS)}
        source_tips = dict(index=3, middle=7, ring=11, thumb=15)
        self.chains = []
        for source in SOURCE_FINGERS.values():
            child = f'link_{source_tips[source]}_0_tip'
            chain = []
            visited = set()
            while child != 'base_link':
                if child in visited:
                    raise ValueError(f'Cycle in hand URDF at {child}')
                visited.add(child)
                joint = by_child[child]
                origin = joint.find('origin')
                xyz = np.fromstring(origin.get('xyz', '0 0 0') if origin is not None else '0 0 0', sep=' ')
                rpy = np.fromstring(origin.get('rpy', '0 0 0') if origin is not None else '0 0 0', sep=' ')
                transform = np.eye(4)
                transform[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
                transform[:3, 3] = xyz
                axis, index = None, None
                if joint.get('type') != 'fixed':
                    if joint.get('type') not in ('revolute', 'continuous'):
                        raise ValueError(f"Unsupported hand joint type: {joint.get('type')}")
                    axis_element = joint.find('axis')
                    axis = np.fromstring(axis_element.get('xyz') if axis_element is not None else '1 0 0', sep=' ')
                    axis = axis / np.linalg.norm(axis)
                    index = joint_indices[joint.get('name')]
                chain.append((transform, axis, index))
                child = joint.find('parent').get('link')
            self.chains.append(chain[::-1])

    def poses(self, q, base):
        tips = []
        for chain in self.chains:
            transform = np.array(base, dtype=float, copy=True)
            for origin, axis, index in chain:
                motion = np.eye(4)
                if index is not None:
                    motion[:3, :3] = Rotation.from_rotvec(axis * q[index]).as_matrix()
                transform = transform @ origin @ motion
            tips.append(transform)
        tips = np.stack(tips)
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
