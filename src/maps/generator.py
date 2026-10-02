"""
Procedural Map Generator — 4 Difficulty Levels
================================================
Generates random 2-D maps with obstacles, validates them via A*,
and exports to JSON for reproducible training.

Reference
---------
- brainstorm/01_env/map_generator.md  (Decisions #4, #5)
- overview.md §5.1–5.2

Level definitions
-----------------
Level 1 — Empty:     walls only, τ ≈ 1.00
Level 2 — Sparse:    5–8 scattered blocks/cylinders, τ ∈ [1.05, 1.25]
Level 3 — Corridors: zig-zag walls with narrow gaps, τ ∈ (1.25, 1.60]
Level 4 — U-Traps:   1–2 oriented U-traps + scattered, τ > 1.60
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from src.env.kinematics import ARENA_W, ARENA_H, ROBOT_RADIUS
from src.env.lidar import arena_wall_segments, circle_to_segments
from src.maps.utrap import generate_u_trap
from src.maps.validator import validate_map


# ── Tortuosity thresholds per level ──────────────────────────────────────
_TAU_RANGES: dict[int, tuple[float, float]] = {
    1: (0.99, 1.01),     # essentially straight line
    2: (1.05, 1.25),
    3: (1.25, 1.60),
    4: (1.60, 5.00),     # upper bound generous for U-traps
}

_MIN_SG_DIST: float = 5.0   # minimum Start–Goal Euclidean distance


class MapGenerator:
    """Procedural map factory with seeded RNG for reproducibility."""

    def __init__(self, arena_w: float = ARENA_W, arena_h: float = ARENA_H):
        self.arena_w = arena_w
        self.arena_h = arena_h
        self.wall_segs = arena_wall_segments(arena_w, arena_h)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def generate(
        self,
        level: int,
        seed: int,
        max_retries: int = 50,
    ) -> Optional[dict]:
        """Generate and validate a single map.

        Returns None if no valid map could be produced within *max_retries*.
        """
        for attempt in range(max_retries):
            rng = np.random.default_rng(seed + attempt * 100_000)
            result = self._try_generate(level, rng, seed)
            if result is not None:
                return result
        return None

    def generate_dataset(
        self,
        level: int,
        seeds: range,
        out_dir: str | Path,
    ) -> list[str]:
        """Batch-generate maps, saving each to ``out_dir/map_{seed}.json``.

        Returns list of file paths written.
        """
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        written = []

        for seed in seeds:
            data = self.generate(level, seed)
            if data is None:
                continue
            fp = out_path / f"map_{seed:06d}.json"
            with open(fp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            written.append(str(fp))

        return written

    # ------------------------------------------------------------------ #
    #  Internal — level-specific generation                                #
    # ------------------------------------------------------------------ #

    def _try_generate(
        self, level: int, rng: np.random.Generator, seed: int,
    ) -> Optional[dict]:
        """Attempt a single generation + validation pass."""

        obstacle_segs: list[list[list[float]]] = []

        if level == 1:
            pass  # Empty arena — no internal obstacles
        elif level == 2:
            obstacle_segs = self._gen_sparse(rng)
        elif level == 3:
            obstacle_segs = self._gen_corridors(rng)
        elif level == 4:
            obstacle_segs = self._gen_utraps(rng)
        else:
            raise ValueError(f"Unknown level: {level}")

        # Merge wall segments + obstacle segments
        obs_arr = (
            np.array(obstacle_segs, dtype=np.float64)
            if obstacle_segs
            else np.empty((0, 2, 2), dtype=np.float64)
        )
        all_segs = np.concatenate([self.wall_segs, obs_arr], axis=0)

        # Generate Start / Goal
        start, goal = self._place_start_goal(rng, all_segs)
        if start is None:
            return None

        # Validate with A*
        val = validate_map(all_segs, start, goal)
        if not val["valid"]:
            return None

        tau = val["tortuosity"]
        lo, hi = _TAU_RANGES[level]
        if not (lo <= tau <= hi):
            return None

        # Build output dict
        return {
            "map_id": f"lvl{level}_seed_{seed:06d}",
            "difficulty_level": level,
            "seed": seed,
            "bounds": [self.arena_w, self.arena_h],
            "start": start.tolist(),
            "goal": goal.tolist(),
            "robot_radius": ROBOT_RADIUS,
            "metrics": {
                "euclidean_distance": val["euclid"],
                "optimal_path_length": val["length"],
                "tortuosity": tau,
            },
            "segments": all_segs.tolist(),
        }

    # ── Level 2: Sparse ──────────────────────────────────────────────

    def _gen_sparse(self, rng: np.random.Generator) -> list:
        segs = []
        n_obstacles = rng.integers(5, 9)
        for _ in range(n_obstacles):
            if rng.random() < 0.5:
                # Rectangle
                cx = rng.uniform(1.5, self.arena_w - 1.5)
                cy = rng.uniform(1.5, self.arena_h - 1.5)
                hw = rng.uniform(0.3, 0.8)
                hh = rng.uniform(0.3, 0.8)
                segs.extend(self._rect_segments(cx, cy, hw, hh))
            else:
                # Circle → octagon
                cx = rng.uniform(1.5, self.arena_w - 1.5)
                cy = rng.uniform(1.5, self.arena_h - 1.5)
                r = rng.uniform(0.3, 0.6)
                oct = circle_to_segments(np.array([cx, cy]), r, num_sides=8)
                segs.extend(oct.tolist())
        return segs

    # ── Level 3: Corridors ───────────────────────────────────────────

    def _gen_corridors(self, rng: np.random.Generator) -> list:
        segs = []
        n_walls = rng.integers(3, 6)
        for i in range(n_walls):
            # Alternating horizontal walls from left/right
            if i % 2 == 0:
                x1 = 0.5
                x2 = rng.uniform(5.0, 8.5)
            else:
                x1 = rng.uniform(1.5, 5.0)
                x2 = self.arena_w - 0.5
            y = rng.uniform(1.5, self.arena_h - 1.5)
            segs.append([[x1, y], [x2, y]])
        return segs

    # ── Level 4: U-Traps ─────────────────────────────────────────────

    def _gen_utraps(self, rng: np.random.Generator) -> list:
        segs = []
        # Use a temporary S/G to orient the trap
        s_tmp = np.array([1.5, 1.5])
        g_tmp = np.array([8.5, 8.5])

        n_traps = rng.integers(1, 3)
        for i in range(n_traps):
            ratio = rng.uniform(0.35, 0.65)
            width = rng.uniform(1.5, 2.5)
            depth = rng.uniform(1.5, 2.5)
            trap = generate_u_trap(
                s_tmp, g_tmp,
                trap_width=width, trap_depth=depth,
                position_ratio=ratio,
            )
            segs.extend(trap)

        # Add some scattered obstacles too
        segs.extend(self._gen_sparse(rng)[:3])
        return segs

    # ── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _rect_segments(
        cx: float, cy: float, hw: float, hh: float,
    ) -> list[list[list[float]]]:
        """Axis-aligned rectangle → 4 edge segments."""
        tl = [cx - hw, cy + hh]
        tr = [cx + hw, cy + hh]
        br = [cx + hw, cy - hh]
        bl = [cx - hw, cy - hh]
        return [[tl, tr], [tr, br], [br, bl], [bl, tl]]

    def _place_start_goal(
        self,
        rng: np.random.Generator,
        segments: np.ndarray,
        max_tries: int = 100,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Sample S and G such that d(S,G) ≥ 5 m and both are obstacle-free."""
        margin = ROBOT_RADIUS + 0.2
        for _ in range(max_tries):
            s = rng.uniform(margin, [self.arena_w - margin, self.arena_h - margin])
            g = rng.uniform(margin, [self.arena_w - margin, self.arena_h - margin])
            if np.linalg.norm(s - g) < _MIN_SG_DIST:
                continue
            from src.env.collision import check_collision
            if check_collision(s, segments, ROBOT_RADIUS):
                continue
            if check_collision(g, segments, ROBOT_RADIUS):
                continue
            return s, g
        return None, None
