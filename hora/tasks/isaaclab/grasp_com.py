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

    World-frame contact points are (env, 4, 3), ordered index, middle, ring,
    thumb, with NaNs for missing contacts. COM is (env, 3) in the same frame
    and radius is (env,). A thumb-middle or index-ring line requires two
    finite contacts separated by more than 1e-6.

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
    two shortest COM-to-line vectors when both pairs are available.

    With one line, the cost is clamp(v.z / radius, 0, 1)**2, where
    v points from COM to the closest point on the infinite line. With no
    line, cost is one and validity is false. Invalid COM or radius makes
    geometry invalid and gives zero cost when a line is available.
    """
    first, second = [3, 0], [1, 2]
    finite = torch.isfinite(positions).all(dim=-1)
    finite_com = torch.isfinite(object_com).all(dim=-1)
    valid_radius = torch.isfinite(object_radius) & (object_radius > 0)
    p = torch.where(finite.unsqueeze(-1), positions, 0.0)
    com = torch.where(finite_com.unsqueeze(-1), object_com, 0.0)
    radius = torch.where(valid_radius, object_radius, 1.0)

    start, end = p[:, first], p[:, second]
    line = end - start
    length = line.norm(dim=-1)
    pairs = finite[:, first] & finite[:, second] & (length > 1e-6)
    u = line / length.clamp_min(1e-8).unsqueeze(-1)
    # Midpoints make the calculation symmetric under swapping pair endpoints.
    relative = 0.5 * (start + end) - com[:, None, :]
    v = relative - (relative * u).sum(dim=-1, keepdim=True) * u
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
        score = (v[:, 0] * v[:, 1]).sum(dim=-1)

    two_pair_cost = score / radius.square().clamp_min(1e-12)
    # Only the height above the COM contributes to the quadratic penalty.
    height = torch.where(pairs[:, 0], v[:, 0, 2], v[:, 1, 2])
    one_pair_cost = (height / radius).clamp_min(0.0).square()
    cost = torch.where(pairs.all(dim=-1), two_pair_cost, one_pair_cost).clamp(0.0, 1.0)
    has_pair = pairs.any(dim=-1)
    valid = has_pair & finite_com & valid_radius
    cost = torch.where(valid, cost, 1.0)
    return torch.where(has_pair, cost, 1.0), valid
