"""Grasp-quality prior from arXiv:2607.12105, Eqs. (1)-(3), (13)-(14)."""

import torch


def grasp_quality(relative_positions: torch.Tensor, contact_mask: torch.Tensor) -> torch.Tensor:
    """Minimum eigenvalue of GG^T for active point contacts, in meters.

    Positions have shape (env, fingertip, 3), relative to the object CoM in
    a common orthonormal frame. Each active contact contributes [I; skew(r)].
    Inactive contacts contribute zero columns, including their identity block.
    This is a geometric proxy, not a friction-cone/force-closure test.
    """
    active = contact_mask & torch.isfinite(relative_positions).all(dim=-1)
    positions = torch.where(active.unsqueeze(-1), relative_positions, 0.0)
    x, y, z = positions.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    skew = skew.reshape(*positions.shape[:-1], 3, 3)
    identity = torch.eye(3, dtype=positions.dtype, device=positions.device).expand_as(skew)
    blocks = torch.cat((identity, skew), dim=-2) * active[..., None, None]
    grasp_map = blocks.transpose(1, 2).reshape(positions.shape[0], 6, -1)
    gramian = grasp_map @ grasp_map.transpose(-1, -2)
    quality = torch.linalg.eigvalsh(gramian)[..., 0].clamp_min(0.0)
    # Fewer than three point contacts cannot span all six wrench directions.
    return torch.where(active.sum(dim=-1) >= 3, quality, 0.0)


def shape_grasp_quality(
    quality: torch.Tensor,
    magnitude_ema: torch.Tensor,
    epsilon: float = 1e-4,
    reward_max: float = 0.5,
    target_magnitude: float = 0.1,
    ema_decay: float = 0.97,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Paper's bounded shaping with one batch-mean EMA shared across envs.

    The caller keeps the returned scalar EMA across steps and episode resets.
    """
    centered = quality - epsilon
    updated_ema = ema_decay * magnitude_ema + (1.0 - ema_decay) * centered.abs().mean()
    scale = (target_magnitude / (1e-6 + updated_ema)).clamp(0.1, 20.0)
    shaped = (scale * centered).clamp(-reward_max, reward_max)
    return shaped, updated_ema, scale
