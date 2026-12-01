"""Shared convention for training rewards and evaluation rotation metrics."""


def validate_rotation_direction(direction):
    """Return the world-Z sign: -1 clockwise, +1 counterclockwise from above."""
    if isinstance(direction, bool) or direction not in (-1, 1):
        raise ValueError("rotationDirection must be -1 (clockwise) or 1 (counterclockwise), "
                         "viewed from +Z toward the origin")
    return int(direction)
