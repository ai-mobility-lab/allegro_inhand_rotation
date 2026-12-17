"""Object COM containment in paired friction cones without simulator dependencies."""

import math

import torch


def com_friction_cone_penalty(
    positions: torch.Tensor,
    normal_forces: torch.Tensor,
    center_of_mass: torch.Tensor,
    friction_coefficients: torch.Tensor,
    distance_scale: float = 0.02,
    min_contact_force: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a continuous cost in [0, 1] and COM containment flags per pair.

    Positions and normal forces are (env, 4, 3), ordered index, middle, ring,
    thumb; COM is (env, 3). All inputs use the same frame, with positions in
    meters. Forces act ON THE FINGERS, so their negatives give the inward cone
    axes. Each cone starts at the pad's average contact position and has
    half-angle atan(mu), where friction_coefficients is (env, 4) and contains
    the effective static friction coefficient at each pad/object contact.

    Compute the Euclidean distance from COM to each solid, infinite cone.
    The larger endpoint distance determines each pair's violation; the smaller
    pair violation determines the environment cost, divided by distance_scale
    and clipped to [0, 1]. This is zero exactly inside either intersection,
    including its boundary/apices. It is not the Euclidean distance to the
    intersection itself. Pair order is thumb-middle, index-ring.

    Missing/non-finite contacts, forces at or below min_contact_force,
    non-finite COMs, or invalid coefficients give pair cost one. These validity
    gates are discrete; for valid contacts the cost is continuous in COM and
    contact geometry.
    """
    if not math.isfinite(distance_scale) or distance_scale <= 0:
        raise ValueError("distance_scale must be finite/positive")
    if not math.isfinite(min_contact_force) or min_contact_force < 0:
        raise ValueError("min_contact_force must be finite/non-negative")

    finite = torch.isfinite(positions).all(dim=-1) & torch.isfinite(normal_forces).all(dim=-1)
    finite_com = torch.isfinite(center_of_mass).all(dim=-1)
    positions = torch.where(finite.unsqueeze(-1), positions, 0.0)
    forces = torch.where(finite.unsqueeze(-1), normal_forces, 0.0)
    center_of_mass = torch.where(finite_com.unsqueeze(-1), center_of_mass, 0.0)
    valid_friction = torch.isfinite(friction_coefficients) & (friction_coefficients >= 0)
    mu = torch.where(valid_friction, friction_coefficients, 0.0)
    magnitudes = forces.norm(dim=-1)
    active = finite & valid_friction & (magnitudes > min_contact_force)
    inward_normals = -forces / magnitudes.clamp_min(1e-12).unsqueeze(-1)

    relative = center_of_mass[:, None] - positions
    axial = (relative * inward_normals).sum(dim=-1)
    radial = (relative - axial.unsqueeze(-1) * inward_normals).norm(dim=-1)
    cos_angle = torch.hypot(torch.ones_like(mu), mu).reciprocal()
    sin_angle = mu * cos_angle
    # Project onto the cone side in the axial/radial plane. If that projection
    # lies behind the apex, the apex is the nearest point of the solid cone.
    side_projection = axial * cos_angle + radial * sin_angle
    side_distance = (radial * cos_angle - axial * sin_angle).clamp_min(0.0)
    cone_distance = torch.where(side_projection < 0.0, relative.norm(dim=-1), side_distance)

    first, second = [3, 0], [1, 2]
    valid_pairs = active[:, first] & active[:, second] & finite_com[:, None]
    pair_distance = torch.maximum(cone_distance[:, first], cone_distance[:, second])
    pairs_satisfied = valid_pairs & (pair_distance == 0.0)
    pair_cost = (pair_distance / distance_scale).clamp(0.0, 1.0)
    pair_cost = torch.where(valid_pairs, pair_cost, 1.0)
    return pair_cost.min(dim=-1).values, pairs_satisfied
