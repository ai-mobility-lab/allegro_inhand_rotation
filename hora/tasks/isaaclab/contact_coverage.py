"""Camera-free contact footprint estimates; no Isaac Sim imports.

Samples the +X face of the DIGIT collision mesh. Mesh objects use their source
surface (as does MeshConverter), which may differ from PhysX's convex hulls.
Distances are negative inside, in metres after all object scaling.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
import trimesh
import warp as wp


def sample_pad_surface(urdf_path, link_names, resolution, margin):
    """Regular YZ rays with surface-area weights, excluding sides/back/housing."""
    root = ET.parse(urdf_path).getroot()
    all_points, all_weights = [], []
    for name in link_names:
        collision = root.find(f"./link[@name='{name}']/collision")
        mesh_node = collision.find("geometry/mesh")
        mesh = trimesh.load(Path(urdf_path).parent / mesh_node.get("filename"), force="mesh")
        mesh.apply_scale([float(v) for v in mesh_node.get("scale", "1 1 1").split()])
        lo, hi = mesh.bounds
        if np.any(hi[1:] - lo[1:] <= 2 * margin):
            raise ValueError("Coverage margin leaves no active pad surface")
        axes = [lo[k] + margin + (np.arange(resolution) + 0.5) *
                (hi[k] - lo[k] - 2 * margin) / resolution for k in (1, 2)]
        yz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
        rays = np.column_stack((np.full(len(yz), hi[0] + 0.001), yz))
        hits, ray_ids, faces = mesh.ray.intersects_location(
            rays, np.tile([-1.0, 0.0, 0.0], (len(rays), 1)), multiple_hits=False
        )
        normal_x = mesh.face_normals[faces, 0]
        active = normal_x > 0.5
        points = np.zeros((len(rays), 3), dtype=np.float32)
        weights = np.zeros(len(rays), dtype=np.float32)
        points[ray_ids[active]] = hits[active]
        # Equal projected cells represent dA = dY*dZ / normal_x of surface area.
        weights[ray_ids[active]] = 1.0 / normal_x[active]
        if not weights.any():
            raise ValueError(f"No +X-facing active elastomer surface found for {name}")
        origin = collision.find("origin")
        if origin is not None:
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
            transform = trimesh.transformations.euler_matrix(*rpy)
            transform[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            points = trimesh.transform_points(points, transform).astype(np.float32)
        all_points.append(points)
        all_weights.append(weights / weights.sum())
    return np.stack(all_points), np.stack(all_weights)


@wp.kernel
def _build_mesh_sdf(mesh: wp.uint64, lower: wp.vec3, step: wp.vec3, resolution: int,
                    offset: int, values: wp.array(dtype=wp.float32)):
    x, y, z = wp.tid()
    p = lower + wp.cw_mul(step, wp.vec3(float(x), float(y), float(z)))
    query = wp.mesh_query_point_sign_winding_number(mesh, p, 1.0e6, 2.0, 0.5)
    d = float(1.0e6)
    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        d = query.sign * wp.length(p - closest)
    values[offset + (x * resolution + y) * resolution + z] = d


@wp.func
def _sample_mesh_sdf(p: wp.vec3, lower: wp.vec3, step: wp.vec3, resolution: int,
                     offset: int, values: wp.array(dtype=wp.float32)):
    coordinate = wp.cw_div(p - lower, step)
    coordinate = wp.min(wp.max(coordinate, wp.vec3(0.0)), wp.vec3(float(resolution - 1)))
    x = wp.min(int(wp.floor(coordinate[0])), resolution - 2)
    y = wp.min(int(wp.floor(coordinate[1])), resolution - 2)
    z = wp.min(int(wp.floor(coordinate[2])), resolution - 2)
    fraction = coordinate - wp.vec3(float(x), float(y), float(z))
    d = float(0.0)
    for dx in range(2):
        for dy in range(2):
            for dz in range(2):
                weight = (1.0 - fraction[0]) if dx == 0 else fraction[0]
                weight = weight * ((1.0 - fraction[1]) if dy == 0 else fraction[1])
                weight = weight * ((1.0 - fraction[2]) if dz == 0 else fraction[2])
                d += weight * values[offset + ((x + dx) * resolution + y + dy) * resolution + z + dz]
    # Outside the padded grid, preserve a positive distance instead of treating
    # out-of-bounds samples as zero/contact. Only the near-surface band matters.
    upper = lower + step * float(resolution - 1)
    outside = wp.length(wp.max(lower - p, wp.vec3(0.0)) + wp.max(p - upper, wp.vec3(0.0)))
    if outside > 0.0:
        d = wp.max(d, 0.0) + outside
    return d


@wp.kernel
def _surface_distances(
    points: wp.array2d(dtype=wp.vec3),
    pad_poses: wp.array3d(dtype=wp.float32),
    object_poses: wp.array2d(dtype=wp.float32),
    scales: wp.array(dtype=wp.float32),
    kinds: wp.array(dtype=wp.int32),
    params: wp.array(dtype=wp.vec3),
    grid_offsets: wp.array(dtype=wp.int32),
    grid_lowers: wp.array(dtype=wp.vec3),
    grid_steps: wp.array(dtype=wp.vec3),
    grid_resolution: int,
    grid_values: wp.array(dtype=wp.float32),
    distances: wp.array3d(dtype=wp.float32),
):
    env, finger, sample = wp.tid()
    pad_pos = wp.vec3(pad_poses[env, finger, 0], pad_poses[env, finger, 1], pad_poses[env, finger, 2])
    pad_rot = wp.quat(pad_poses[env, finger, 4], pad_poses[env, finger, 5],
                      pad_poses[env, finger, 6], pad_poses[env, finger, 3])
    obj_pos = wp.vec3(object_poses[env, 0], object_poses[env, 1], object_poses[env, 2])
    obj_rot = wp.quat(object_poses[env, 4], object_poses[env, 5], object_poses[env, 6], object_poses[env, 3])
    p = wp.quat_rotate_inv(obj_rot, pad_pos + wp.quat_rotate(pad_rot, points[finger, sample]) - obj_pos)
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
        d = _sample_mesh_sdf(p, grid_lowers[env], grid_steps[env], grid_resolution, grid_offsets[env], grid_values)
    distances[env, finger, sample] = d * scales[env]


class ContactCoverage:
    """Persistent geometry on the training device; one fused distance kernel per call."""

    def __init__(self, points, weights, shape_specs, shape_names, scales, device, mesh_grid_resolution=128):
        self.device = torch.device(device)
        self.points = wp.array(points, dtype=wp.vec3, device=str(self.device))
        self.weights = torch.as_tensor(weights, device=self.device)
        self.scales = scales.contiguous()
        self.grid_resolution = mesh_grid_resolution
        if self.grid_resolution < 4:
            raise ValueError("Mesh SDF grid resolution must be at least 4")
        mesh_refs = []  # Keep meshes alive until the startup kernels finish.
        grids = {}
        mesh_names = sorted(name for name in set(shape_names) if shape_specs[name]["kind"] == "mesh")
        self.grid_values = wp.empty(max(1, len(mesh_names) * self.grid_resolution ** 3),
                                    dtype=wp.float32, device=str(self.device))
        for grid_index, name in enumerate(mesh_names):
            spec = shape_specs[name]
            mesh = trimesh.load(spec["mesh_path"], force="mesh")
            mesh.apply_scale(spec["scale"])
            mesh.merge_vertices(merge_tex=True, merge_norm=True)
            # Generalized winding numbers tolerate small holes in YCB scans.
            if not mesh.is_winding_consistent:
                trimesh.repair.fix_normals(mesh, multibody=True)
            if mesh.volume < 0:
                mesh.invert()
            wm = wp.Mesh(
                points=wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device=str(self.device)),
                indices=wp.array(np.asarray(mesh.faces, dtype=np.int32).ravel(), dtype=wp.int32, device=str(self.device)),
                support_winding_number=True,
            )
            mesh_refs.append(wm)
            padding = float(np.max(mesh.extents)) * 0.1
            lower = mesh.bounds[0] - padding
            step = (mesh.extents + 2 * padding) / (self.grid_resolution - 1)
            offset = grid_index * self.grid_resolution ** 3
            grids[name] = (offset, lower, step)
            wp.launch(_build_mesh_sdf, dim=(self.grid_resolution,) * 3,
                      inputs=[wm.id, wp.vec3(*lower), wp.vec3(*step), self.grid_resolution, offset],
                      outputs=[self.grid_values], device=str(self.device))
        wp.synchronize_device(str(self.device))
        kinds, params, offsets, lowers, steps = [], [], [], [], []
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
                raise ValueError(f"Unsupported coverage geometry: {kind}")
            offset, lower, step = grids.get(name, (0, (0, 0, 0), (1, 1, 1)))
            offsets.append(offset)
            lowers.append(lower)
            steps.append(step)
        self.kinds = wp.array(kinds, dtype=wp.int32, device=str(self.device))
        self.params = wp.array(params, dtype=wp.vec3, device=str(self.device))
        self.grid_offsets = wp.array(offsets, dtype=wp.int32, device=str(self.device))
        self.grid_lowers = wp.array(lowers, dtype=wp.vec3, device=str(self.device))
        self.grid_steps = wp.array(steps, dtype=wp.vec3, device=str(self.device))
        self.distances = torch.empty((len(shape_names), *weights.shape), device=self.device)

    def compute(self, pad_poses, object_poses, tolerance, max_depth):
        """Return (coverage, normalized excess penetration), both shaped (env, finger).

        Poses are link-frame positions and wxyz quaternions, NOT COM poses.
        No timestamp cache: rewards precede resets; observations may follow resets.
        """
        pad_poses = pad_poses.contiguous()
        object_poses = object_poses.contiguous()
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        wp.launch(
            _surface_distances, dim=tuple(self.distances.shape),
            inputs=[self.points, wp.from_torch(pad_poses), wp.from_torch(object_poses),
                    wp.from_torch(self.scales), self.kinds, self.params, self.grid_offsets,
                    self.grid_lowers, self.grid_steps, self.grid_resolution, self.grid_values],
            outputs=[wp.from_torch(self.distances)], device=str(self.device), stream=stream,
        )
        coverage = ((self.distances <= tolerance).float() * self.weights).sum(-1)
        excess = ((-self.distances - max_depth).clamp_min(0) / max_depth * self.weights).sum(-1)
        return coverage.clamp(0, 1), excess
