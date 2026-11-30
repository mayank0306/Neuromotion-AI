"""
Joint-angle feature extraction for Kaggle Yoga images.

Reuses the shared angle definitions and computation from src/features/angles.py
without duplicating any angle configuration.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from src.features.angles import ANGLE_CONFIG, compute_joint_angles


def compute_yoga_angles(world_landmarks: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """
    Compute joint angles for a single yoga pose from (33, 3) world_landmarks.

    Reuses `compute_joint_angles` and `ANGLE_CONFIG` from `src.features.angles`.

    Args:
        world_landmarks: Float array of shape (33, 3) or (1, 33, 3).

    Returns:
        Tuple of (1D float32 angle vector of shape (num_angles,), list of angle names).
    """
    if world_landmarks.ndim == 2:
        seq = world_landmarks[np.newaxis, :, :]
    elif world_landmarks.ndim == 3:
        seq = world_landmarks
    else:
        raise ValueError(f"Expected (33, 3) or (1, 33, 3) world_landmarks, got {world_landmarks.shape}")

    angles_seq, angle_names = compute_joint_angles(seq, config=ANGLE_CONFIG)
    return angles_seq[0], angle_names
