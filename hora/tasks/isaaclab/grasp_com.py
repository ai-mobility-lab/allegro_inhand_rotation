"""COM-to-grasp-line geometry without simulator dependencies."""

import torch
import torch.nn.functional as F


def grasp_com_penalty(
    positions: torch.Tensor,
    object_com: torch.Tensor,
    object_radius: torch.Tensor,
    projected: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a cost in [0, 1] and an (env,) geometry validity mask.

    Fingertip positions are (env, 4, 3), ordered index, middle, ring, thumb;
    COM is (env, 3), and radius is (env,). Positions and COM use the world
    frame and the same length unit. No contact forces or contact-validity
    gates are required.

    For nonparallel pair lines, project their COM-to-line vectors onto the
    common unit normal n. The cost is clamp(s0 * s1 / radius**2, 0, 1), where
    si is the signed projection onto n. Only same-side projections incur cost;
    this does not test containment within the fingertip polygon or along the lines.

    When |u0 x u1| <= 0.2, the common normal is poorly determined. Fall back
    to world Z, so si = midpoint_i.z - COM.z. This penalizes COM heights above
    both pair midpoints or below both, independently of lateral displacement.
    World Z need not be perpendicular to either line: the fallback measures
    midpoint height offsets, not shortest COM-to-line distances. The branch
    at 0.2 is hard. projected=False uses the unprojected dot product of the
    two shortest COM-to-line vectors for every sample.

    All positions/COM/radii must be finite, radius positive, and both lines
    longer than 1e-6. Invalid samples return zero cost.
    """
    first, second = [3, 0], [1, 2]
    finite = torch.isfinite(positions).all(dim=-1)
    finite_com = torch.isfinite(object_com).all(dim=-1)
    valid_radius = torch.isfinite(object_radius) & (object_radius > 0)
    p = torch.where(finite.unsqueeze(-1), positions, 0.0)
    com = torch.where(finite_com.unsqueeze(-1), object_com, 0.0)
    radius = torch.where(valid_radius, object_radius, 1.0)

    line = p[:, second] - p[:, first]
    length = line.norm(dim=-1)
    u = F.normalize(line, dim=-1, eps=1e-8)
    # Midpoints make the calculation symmetric under swapping pair endpoints.
    relative = 0.5 * (p[:, first] + p[:, second]) - com[:, None, :]
    if projected:
        cross = torch.cross(u[:, 0], u[:, 1], dim=-1)
        cross_norm = cross.norm(dim=-1, keepdim=True)
        n = F.normalize(cross, dim=-1, eps=1e-8)
        fallback = torch.zeros_like(n)
        fallback[:, 2] = 1.0
        n = torch.where(cross_norm > 0.2, n, fallback)
        # Use midpoint offsets so the world-Z fallback measures vertical escape.
        s = (relative * n[:, None, :]).sum(dim=-1)
        score = s[:, 0] * s[:, 1]
    else:
        v = relative - (relative * u).sum(dim=-1, keepdim=True) * u
        score = (v[:, 0] * v[:, 1]).sum(dim=-1)

    cost = (score / radius.square().clamp_min(1e-12)).clamp(0.0, 1.0)
    valid = (
        finite.all(dim=-1)
        & finite_com
        & valid_radius
        & (length > 1e-6).all(dim=-1)
    )
    return torch.where(valid, cost, 0.0), valid
