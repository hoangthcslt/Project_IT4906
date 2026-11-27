"""
RobotNavEnv — Gymnasium Environment for 2-D Robot Navigation
==============================================================
A differential-drive robot must navigate from *start* to *goal*
inside a 10 m × 10 m arena cluttered with static obstacles,
using only local LiDAR readings and relative goal bearing.

Supports:
- Default robot (r = 0.25 m, 12 point rays, 500 steps) — bit-exact with src/batch
- TurtleBot3 Waffle Pi (NEAT_ROBOT=waffle, NEAT_LIDAR_MODE=sector, 1000 steps)
- Analytical Sector LiDAR (NEAT_LIDAR_MODE=sector, NEAT_LIDAR_N=N, NEAT_SECTOR_LAYOUT=e32)
- Optional discrete sub-ray pooling (lidar_subrays > 1) & Sim-to-Real noise
  (lidar_noise_std, wheel_slip_std — default 0.0 for deterministic bit-exact mode)
"""

from __future__ import annotations

from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.env.kinematics import (
    ROBOT_RADIUS, WHEEL_BASE, V_MAX, DT, MAX_STEPS,
    GOAL_RADIUS, LIDAR_MAX_RANGE, LIDAR_NUM_RAYS, LIDAR_MODE,
    ARENA_DIAGONAL, step_kinematics, is_spinning,
    ROBOT, SECTOR_LAYOUT, COLL_RADIUS, BODY_OFFSET, waffle_step,
)
from src.env.lidar import FastLiDAR2D
from src.env.collision import check_collision
from src.env.renderer import Renderer


class RobotNavEnv(gym.Env):
    """2-D differential-drive robot navigation environment."""

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }

    def __init__(
        self,
        map_data: dict,
        render_mode: Optional[str] = None,
        geodesic=None,
        lidar_subrays: int = 1,
        lidar_noise_std: float = 0.0,
        wheel_slip_std: float = 0.0,
    ):
        super().__init__()

        # ── Map data ──────────────────────────────────────────────────
        self.map_data = map_data
        self.segments: np.ndarray = np.array(
            map_data["segments"], dtype=np.float64
        )
        self.start_pos: np.ndarray = np.array(
            map_data["start"], dtype=np.float64
        )
        self.goal_pos: np.ndarray = np.array(
            map_data["goal"], dtype=np.float64
        )
        # Hướng xuất phát của bản đồ (BARN đặt pi/2, quay mặt về đích); mặc định 0 như cũ
        self.start_heading: float = float(map_data.get("start_heading", 0.0))
        self._geo = geodesic
        self.g0: float | None = None
        self.g_min: float | None = None

        # ── Optional Sim-to-Real noise & sub-ray pooling (default OFF) ─
        self.lidar_subrays: int = max(1, int(lidar_subrays))
        self.lidar_noise_std: float = max(0.0, float(lidar_noise_std))
        self.wheel_slip_std: float = max(0.0, float(wheel_slip_std))
        self._noise_rng: np.random.Generator = np.random.default_rng()

        # ── Spaces ────────────────────────────────────────────────────
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(LIDAR_NUM_RAYS + 3,), dtype=np.float32,
        )

        # ── Internals ────────────────────────────────────────────────
        self._lidar = FastLiDAR2D(
            LIDAR_NUM_RAYS, LIDAR_MAX_RANGE, LIDAR_MODE, SECTOR_LAYOUT,
            subrays_per_sector=self.lidar_subrays,
        )
        self._renderer = Renderer(render_mode)
        self.render_mode = render_mode

        # Episode state (initialised in reset)
        self.pos: np.ndarray = np.zeros(2)
        self.theta: float = 0.0
        self.step_count: int = 0
        self.spin_count: int = 0
        self.d0: float = 0.0
        self.d_min: float = 0.0
        self.trajectory: list[np.ndarray] = []
        self._last_proximity: np.ndarray | None = None

    # ================================================================== #
    #  Gymnasium API                                                       #
    # ================================================================== #

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if self.lidar_noise_std > 0.0 or self.wheel_slip_std > 0.0:
            self._noise_rng = np.random.default_rng(seed)

        self.pos = self.start_pos.copy()
        self.theta = self.start_heading
        self.step_count = 0
        self.spin_count = 0
        self.trajectory = [self.pos.copy()]

        self.d0 = float(np.linalg.norm(self.pos - self.goal_pos))
        self.d_min = self.d0
        if self._geo is not None:
            self.g0 = self._geo.at(self.pos[0], self.pos[1])
            self.g_min = self.g0

        obs = self._get_obs()
        return obs, {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.step_count += 1
        if self.wheel_slip_std > 0.0:
            slip = 1.0 + self._noise_rng.normal(0.0, self.wheel_slip_std, size=2)
            action = np.clip(np.asarray(action, dtype=np.float32) * slip.astype(np.float32), -1.0, 1.0)

        if ROBOT == "waffle":
            # Waffle: động học (v, w) + kẹp bánh, va chạm ở tâm thân (r = COLL_RADIUS)
            collided = self._move_waffle(action)
        else:
            oL, oR = np.clip(action, -1.0, 1.0)

            # ── Kinematics ────────────────────────────────────────────────
            vL = V_MAX * oL
            vR = V_MAX * oR

            if is_spinning(vL, vR):
                self.spin_count += 1

            x_new, y_new, theta_new = step_kinematics(
                self.pos[0], self.pos[1], self.theta, oL, oR,
            )
            self.pos = np.array([x_new, y_new])
            self.theta = theta_new
            self.trajectory.append(self.pos.copy())

            # ── Collision & goal check ────────────────────────────────────
            collided = check_collision(self.pos, self.segments, ROBOT_RADIUS)

        dist_to_goal = float(np.linalg.norm(self.pos - self.goal_pos))
        self.d_min = min(self.d_min, dist_to_goal)
        reached_goal = dist_to_goal <= GOAL_RADIUS
        if self._geo is not None:
            self.g_min = min(self.g_min, self._geo.at(self.pos[0], self.pos[1]))

        terminated = collided or reached_goal
        truncated = (self.step_count >= MAX_STEPS) and (not terminated)
        # L20: bước vừa tới đích vừa chạm vật cản tính là tới đích, không đếm thêm va chạm
        is_collision = collided and not reached_goal

        # ── Observation ───────────────────────────────────────────────
        obs = self._get_obs()

        # ── Info dict (consumed by NEAT evaluator & Novelty module) ───
        info: dict[str, Any] = {
            "is_success": reached_goal,
            "is_collision": is_collision,
            "steps": self.step_count,
            "final_pos": (float(self.pos[0]), float(self.pos[1])),
            "trajectory": self.trajectory,
            "spin_steps": self.spin_count,
            "dist_to_goal": dist_to_goal,
            "min_distance_to_goal": self.d_min,
            "d0": self.d0,
        }
        if self._geo is not None:
            info["g0"] = self.g0
            info["g_min"] = self.g_min

        reward = 0.0
        return obs, reward, terminated, truncated, info

    # ================================================================== #
    #  Waffle (NEAT_ROBOT=waffle)                                          #
    # ================================================================== #

    def body_center(self) -> np.ndarray:
        """Tâm thân: lùi BODY_OFFSET sau tâm quay theo hướng thân."""
        th = float(self.theta)
        return np.array([self.pos[0] - BODY_OFFSET * np.cos(th), self.pos[1] - BODY_OFFSET * np.sin(th)])

    def _move_waffle(self, action) -> bool:
        """Một bước Waffle bằng kinematics.waffle_step với lô 1 lượt; trả cờ va chạm ở tư thế mới."""
        a32 = np.asarray(action, dtype=np.float32).reshape(1, 2)
        th32 = np.array([self.theta], dtype=np.float32)
        xn, yn, th, spin = waffle_step(np, np.cos, np.sin, np.array([self.pos[0]]), np.array([self.pos[1]]),
                                       th32, a32)
        if spin[0]:
            self.spin_count += 1
        self.pos = np.array([xn[0], yn[0]])
        self.theta = th[0]
        self.trajectory.append(self.pos.copy())
        return check_collision(self.body_center(), self.segments, COLL_RADIUS)

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None

        lidar_angles = self.theta + self._lidar.ray_angles

        return self._renderer.render(
            segments=self.segments,
            robot_pos=self.pos,
            robot_theta=self.theta,
            goal_pos=self.goal_pos,
            trajectory=self.trajectory,
            lidar_hits=self._last_proximity,
            lidar_angles=lidar_angles,
            lidar_max_range=LIDAR_MAX_RANGE,
        )

    def close(self):
        self._renderer.close()

    # ================================================================== #
    #  Observation builder                                                 #
    # ================================================================== #

    def _get_obs(self) -> np.ndarray:
        """Build the (N + 3)-D observation vector."""
        origin = self.body_center() if ROBOT == "waffle" else self.pos
        proximity = self._lidar.scan(
            origin, self.theta, self.segments,
        )
        if self.lidar_noise_std > 0.0:
            noise = self._noise_rng.normal(0.0, self.lidar_noise_std, size=proximity.shape)
            proximity = np.clip(proximity + noise, 0.0, 1.0).astype(np.float32)
        self._last_proximity = proximity

        diff = self.goal_pos - self.pos
        dist = float(np.linalg.norm(diff))
        rho = np.clip(dist / ARENA_DIAGONAL, 0.0, 1.0)

        phi = np.arctan2(diff[1], diff[0]) - self.theta
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)

        obs = np.concatenate([
            proximity,
            np.array([rho, sin_phi, cos_phi], dtype=np.float32),
        ])
        return obs.astype(np.float32)
