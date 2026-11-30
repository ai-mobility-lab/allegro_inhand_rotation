"""Distances from DIGIT surface centers to object surfaces; no Isaac Sim imports.

Mesh queries use source triangles, which may differ from PhysX convex hulls.
Distances are unsigned and expressed in metres, including object scaling.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
import trimesh
import warp as wp


def pad_surface_centers(urdf_path, link_names):
    """Intersect the central YZ ray with each pad's exposed +X surface.

    Return one point per pad in its link frame, including collision origin/scale.
    The center is defined by the midpoint of the mesh's projected YZ bounds.
    """
    root = ET.parse(urdf_path).getroot()
    centers = []
    for name in link_names:
        collision = root.find(f"./link[@name='{name}']/collision")
        mesh_node = collision.find("geometry/mesh")
        mesh = trimesh.load(Path(urdf_path).parent / mesh_node.get("filename"), force="mesh")
        mesh.apply_scale([float(v) for v in mesh_node.get("scale", "1 1 1").split()])
        lo, hi = mesh.bounds
        ray = ((lo + hi) / 2)[None, :]
        ray[0, 0] = hi[0] + 0.001
        hits, _, faces = mesh.ray.intersects_location(ray, [[-1., 0., 0.]], multiple_hits=False)
        if len(hits) != 1 or mesh.face_normals[faces[0], 0] <= 0.5:
            raise ValueError(f"No +X-facing central elastomer surface found for {name}")
        origin = collision.find("origin")
        if origin is not None:
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
            transform = trimesh.transformations.euler_matrix(*rpy)
            transform[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            hits = trimesh.transform_points(hits, transform)
        centers.append(hits[0])
    return np.asarray(centers, dtype=np.float32)


def surface_distance_penalty(distances, tolerance, normalization):
    """Per-environment linear penalty, summed over pads; distances are metres."""
    return ((distances - tolerance).clamp_min(0) / normalization).sum(dim=-1)


@wp.kernel
def _surface_distances(
    points: wp.array(dtype=wp.vec3),
    pad_poses: wp.array3d(dtype=wp.float32),
    object_poses: wp.array2d(dtype=wp.float32),
    scales: wp.array(dtype=wp.float32),
    kinds: wp.array(dtype=wp.int32),
    params: wp.array(dtype=wp.vec3),
    mesh_ids: wp.array(dtype=wp.uint64),
    distances: wp.array2d(dtype=wp.float32),
):
    env, finger = wp.tid()
    pad_pos = wp.vec3(pad_poses[env, finger, 0], pad_poses[env, finger, 1], pad_poses[env, finger, 2])
    pad_rot = wp.quat(pad_poses[env, finger, 4], pad_poses[env, finger, 5],
                      pad_poses[env, finger, 6], pad_poses[env, finger, 3])
    obj_pos = wp.vec3(object_poses[env, 0], object_poses[env, 1], object_poses[env, 2])
    obj_rot = wp.quat(object_poses[env, 4], object_poses[env, 5], object_poses[env, 6], object_poses[env, 3])
    p = wp.quat_rotate_inv(obj_rot, pad_pos + wp.quat_rotate(pad_rot, points[finger]) - obj_pos)
    p = p / scales[env]
    param = params[env]
    d = float(0.0)
    if kinds[env] == 0:  # sphere
        d = wp.length(p) - param[0]
    elif kinds[env] == 1:  # cuboid half-extents
        q = wp.vec3(wp.abs(p[0]), wp.abs(p[1]), wp.abs(p[2])) - param
        d = wp.length(wp.max(q, wp.vec3(0.0))) + wp.min(wp.max(q[0], wp.max(q[1], q[2])), 0.0)
    elif kinds[env] == 2:  # finite cylinder, Z axis
        cylinder_q = wp.vec2(wp.length(wp.vec2(p[0], p[1])) - param[0], wp.abs(p[2]) - param[1])
        d = wp.length(wp.max(cylinder_q, wp.vec2(0.0))) + wp.min(wp.max(cylinder_q[0], cylinder_q[1]), 0.0)
    else:
        query = wp.mesh_query_point_no_sign(mesh_ids[env], p, 1.0e6)
        d = float(1.0e6)
        if query.result:
            closest = wp.mesh_eval_position(mesh_ids[env], query.face, query.u, query.v)
            d = wp.length(p - closest)
    distances[env, finger] = wp.abs(d) * scales[env]


class SurfaceDistance:
    """One closest-surface query per pad; persistent mesh BVHs, no SDF grids."""

    def __init__(self, points, shape_specs, shape_names, scales, device):
        self.device = torch.device(device)
        self.points = wp.array(points, dtype=wp.vec3, device=str(self.device))
        self.scales = scales.contiguous()
        # Keep meshes and their vertex/index buffers alive for every query.
        self.meshes = {}
        for name in sorted(set(shape_names)):
            spec = shape_specs[name]
            if spec["kind"] != "mesh":
                continue
            mesh = trimesh.load(spec["mesh_path"], force="mesh")
            mesh.apply_scale(spec["scale"])
            if len(mesh.faces) == 0:
                raise ValueError(f"Object mesh has no triangles: {name}")
            self.meshes[name] = wp.Mesh(
                points=wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device=str(self.device)),
                indices=wp.array(np.asarray(mesh.faces, dtype=np.int32).ravel(), dtype=wp.int32, device=str(self.device)),
            )
        kinds, params, mesh_ids = [], [], []
        for name in shape_names:
            spec = shape_specs[name]
            kind = spec["kind"]
            if kind == "sphere":
                kinds.append(0)
                params.append((spec["radius"], 0, 0))
            elif kind == "cuboid":
                kinds.append(1)
                params.append(tuple(v / 2 for v in spec["size"]))
            elif kind == "cylinder":
                kinds.append(2)
                params.append((spec["radius"], spec["height"] / 2, 0))
            elif kind == "mesh":
                kinds.append(3)
                params.append((0, 0, 0))
            else:
                raise ValueError(f"Unsupported surface-distance geometry: {kind}")
            mesh_ids.append(self.meshes[name].id if kind == "mesh" else 0)
        self.kinds = wp.array(kinds, dtype=wp.int32, device=str(self.device))
        self.params = wp.array(params, dtype=wp.vec3, device=str(self.device))
        self.mesh_ids = wp.array(mesh_ids, dtype=wp.uint64, device=str(self.device))
        self.distances = torch.empty((len(shape_names), len(points)), device=self.device)

    def compute(self, pad_poses, object_poses):
        """Return unsigned distances (env, finger), in a reusable buffer.

        Poses are link-frame positions and wxyz quaternions, NOT COM poses.
        Recompute after resets: observations must not reuse terminal distances.
        """
        pad_poses = pad_poses.contiguous()
        object_poses = object_poses.contiguous()
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        wp.launch(
            _surface_distances, dim=tuple(self.distances.shape),
            inputs=[self.points, wp.from_torch(pad_poses), wp.from_torch(object_poses),
                    wp.from_torch(self.scales), self.kinds, self.params, self.mesh_ids],
            outputs=[wp.from_torch(self.distances)], device=str(self.device), stream=stream,
        )
        return self.distances
