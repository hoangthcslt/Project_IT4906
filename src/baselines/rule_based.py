"""
Baseline B4 — Heuristic Rule-Based Controller
===============================================
Simple if-then reflexive obstacle avoidance. No learning involved.

Reference: overview.md §6.2 (B4)
"""

from __future__ import annotations

import numpy as np


from src.env.kinematics import ARENA_DIAGONAL, LIDAR_MAX_RANGE


class RuleBasedController:
    """Reactive controller: steer toward goal, swerve away from obstacles."""

    def __init__(self, danger_threshold: float = 0.65):
        self.danger_threshold = danger_threshold

    def activate(self, obs: list[float]) -> list[float]:
        """
        obs[0:12]  = LiDAR proximity (0=safe, 1=close)
        obs[12]    = normalised distance to goal
        obs[13]    = sin(phi) — heading-to-goal angle
        obs[14]    = cos(phi)
        """
        proximity = np.array(obs[:12])
        goal_dist = float(obs[12]) * ARENA_DIAGONAL
        sin_phi = obs[13]
        cos_phi = obs[14]

        # Default: steer toward goal
        # In differential drive: omega = (vR - vL) / L, oL = speed - 0.8*turn,
        # oR = speed + 0.8*turn -> turn > 0 rotates CCW (left), turn < 0 rotates CW (right).
        phi = float(np.arctan2(sin_phi, cos_phi))
        turn = float(np.clip(phi, -1.0, 1.0))
        speed = 0.8 if cos_phi > 0.0 else 0.1

        # Front 5-ray arc: 0°, ±30°, ±60° (rays 0, 1, 2, 10, 11)
        front_arc = [proximity[0], proximity[1], proximity[11], 0.85 * proximity[2], 0.85 * proximity[10]]
        front_danger = float(max(front_arc))
        front_dist = (1.0 - max(proximity[0], proximity[1], proximity[11])) * LIDAR_MAX_RANGE

        # Swerve only if an obstacle is within danger range AND closer than the goal
        if front_danger > self.danger_threshold and front_dist < goal_dist:
            # Rays 1..5 = left (+30°..+150°), rays 7..11 = right (+210°..+330°)
            left_sum = float(np.sum(proximity[1:6]))
            right_sum = float(np.sum(proximity[7:12]))
            diff = right_sum - left_sum  # > 0 means left is clearer
            if abs(diff) < 0.05:
                # Near-symmetric obstacle: break tie toward goal side
                turn = 1.0 if phi >= 0.0 else -1.0
            elif diff > 0:
                turn = 1.0   # left is clearer → turn left (CCW, omega > 0)
            else:
                turn = -1.0  # right is clearer → turn right (CW, omega < 0)

            if max(proximity[0], proximity[1], proximity[11]) > 0.86:
                speed = -0.05  # critical proximity (<0.42 m): pivot/back slightly
            else:
                speed = 0.35

        oL = np.clip(speed - turn * 0.8, -1.0, 1.0)
        oR = np.clip(speed + turn * 0.8, -1.0, 1.0)
        return [float(oL), float(oR)]
