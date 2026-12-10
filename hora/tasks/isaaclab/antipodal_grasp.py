"""Antipodal contact checks without simulator dependencies."""

import torch


def antipodal_grasp_penalty(
    positions: torch.Tensor,
    normal_forces: torch.Tensor,
    cos_tolerance: float,
    min_contact_force: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a continuous cost in [0, 1] and strict success flags per pair.

    Inputs are (env, 4, 3), ordered index, middle, ring, thumb, in one common
    frame. Forces act ON THE FINGERS (IsaacLab's convention), so their negatives
    estimate inward object normals. Each pad is represented by its average
    contact position and resultant normal force, not its individual contacts.

    Pair order is thumb-middle, index-ring. Both contacts must exceed the force
    threshold and both inward normals must align with the joining line within
    the supplied cosine tolerance. For valid contacts, each pair's cost is
    clamp(1 - min(alignment_a, alignment_b) / cos_tolerance, 0, 1).
    The worse-aligned endpoint determines pair cost; the better pair determines
    environment cost. Cost is zero within tolerance and rises continuously to
    one at 90 degrees. Invalid, weak, or coincident contacts have cost one.
    Success flags remain binary diagnostics and do not determine the cost.
    """
    finite = torch.isfinite(positions).all(dim=-1) & torch.isfinite(normal_forces).all(dim=-1)
    positions = torch.where(finite.unsqueeze(-1), positions, 0.0)
    forces = torch.where(finite.unsqueeze(-1), normal_forces, 0.0)
    magnitudes = forces.norm(dim=-1)
    active = finite & (magnitudes > min_contact_force)
    inward_normals = -forces / magnitudes.clamp_min(1e-12).unsqueeze(-1)

    first, second = [3, 0], [1, 2]
    line = positions[:, second] - positions[:, first]
    distance = line.norm(dim=-1)
    direction = line / distance.clamp_min(1e-12).unsqueeze(-1)
    first_alignment = (inward_normals[:, first] * direction).sum(dim=-1)
    second_alignment = -(inward_normals[:, second] * direction).sum(dim=-1)
    valid_pairs = (
        active[:, first] & active[:, second]
        & (distance > 1e-6)
    )
    alignment = torch.minimum(first_alignment, second_alignment)
    pairs_satisfied = valid_pairs & (alignment >= cos_tolerance)
    pair_cost = ((cos_tolerance - alignment) / cos_tolerance).clamp(0.0, 1.0)
    pair_cost = torch.where(valid_pairs, pair_cost, 1.0)
    penalty = pair_cost.min(dim=-1).values
    return penalty, pairs_satisfied
