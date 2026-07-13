"""Utilities for H36M 22-joint input occlusion experiments."""

from __future__ import annotations

H36M_22_OCCLUSION_PARTS = {
    "none": (),
    "right_leg": (0, 1, 2, 3),
    "left_leg": (4, 5, 6, 7),
    "left_hand": (13, 14, 15, 16),
    "right_hand": (18, 19, 20, 21),
}

H36M_OCCLUSION_CHOICES = tuple(H36M_22_OCCLUSION_PARTS.keys())


def validate_occlusion_part(part: str | None) -> str:
    if part is None:
        return "none"
    normalized = part.strip().lower()
    if normalized not in H36M_22_OCCLUSION_PARTS:
        choices = ", ".join(H36M_OCCLUSION_CHOICES)
        raise ValueError(f"Unknown H36M occlusion part '{part}'. Choices: {choices}")
    return normalized


def occlusion_nodes(part: str | None) -> tuple[int, ...]:
    return H36M_22_OCCLUSION_PARTS[validate_occlusion_part(part)]


def apply_h36m_22_input_occlusion(motion, part: str | None, value: float = 0.0):
    """Zero selected H36M 22-joint coordinates in-place.

    `motion` is expected to have shape [T, 66] or [B, T, 66].
    The function works for both numpy arrays and torch tensors.
    """

    nodes = occlusion_nodes(part)
    if not nodes:
        return motion

    for node in nodes:
        start = node * 3
        motion[..., start : start + 3] = value
    return motion
