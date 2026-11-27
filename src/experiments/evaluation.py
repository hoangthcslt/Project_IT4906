"""
Test-set Evaluation Helpers (sửa lỗi L04)
==========================================
Chấm một bộ điều khiển (champion NEAT, vector trọng số GA, Rule B4, APF B5) trên các
tập test và tính SR, CR, TC, tỉ lệ hết giờ, SPL, MTT cho từng tập. Dùng chung cho
scripts/evaluate.py, scripts/run_baselines.py, scripts/robustness_test.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src.neat_engine.parallel import ParallelEvaluator, make_evaluator, resolve_backend, summarize

DEFAULT_SETS = ("test/level_1", "test/level_2", "test/level_3", "test/level_4", "test_barn", "test_lehman")


def find_sets(data_dir: str | Path, names=DEFAULT_SETS) -> dict[str, list[str]]:
    """Tên tập -> danh sách đường dẫn bản đồ (bỏ qua tập không có)."""
    out = {}
    for name in names:
        paths = [str(p.resolve()) for p in sorted((Path(data_dir) / name).glob("*.json"))]
        if paths:
            out[name] = paths
    if not out:
        raise FileNotFoundError(f"Không thấy tập test nào trong {Path(data_dir).resolve()}")
    return out


def evaluate_sets(
    spec: dict,
    sets: dict[str, list[str]],
    evaluator: Optional[ParallelEvaluator] = None,
    workers: int = 4,
    backend: Optional[str] = None,
    backend_options: Optional[dict] = None,
    lidar_subrays: int = 1,
    lidar_noise_std: float = 0.0,
    wheel_slip_std: float = 0.0,
    env_seed: Optional[int] = None,
) -> dict:
    """Chấm `spec` trên mọi tập. Mỗi bản đồ là một tác vụ để chia đều cho các worker."""
    use_cpu_only = (
        int(lidar_subrays) > 1
        or float(lidar_noise_std) > 0.0
        or float(wheel_slip_std) > 0.0
        or spec.get("kind") == "rule"
    )
    if use_cpu_only and evaluator is None and resolve_backend(backend) != "cpu":
        raise ValueError(
            "lidar_subrays > 1, nhiễu Sim-to-Real hoặc Rule B4 chỉ hỗ trợ trên backend='cpu'."
        )
    own = evaluator is None
    ev = evaluator or make_evaluator(workers, backend, **(backend_options or {}))
    opts: dict = {"progress": "euclid"}
    if int(lidar_subrays) > 1:
        opts["lidar_subrays"] = int(lidar_subrays)
    if float(lidar_noise_std) > 0.0:
        opts["lidar_noise_std"] = float(lidar_noise_std)
    if float(wheel_slip_std) > 0.0:
        opts["wheel_slip_std"] = float(wheel_slip_std)
    try:
        tasks, owners = [], []
        idx = 0
        for name, paths in sets.items():
            for p in paths:
                ep_opts = dict(opts)
                if env_seed is not None:
                    ep_opts["env_seed"] = int(env_seed) + idx
                tasks.append((spec, [p], ep_opts))
                owners.append(name)
                idx += 1
        flat = [res[0] for res in ev.map(tasks)]
    finally:
        if own:
            ev.close()
    report: dict = {}
    for name in sets:
        rows = [r for r, o in zip(flat, owners) if o == name]
        s = summarize(rows)
        s.pop("mean_fitness", None)
        report[name] = s
    levels = [k for k in report if k.startswith("test/level_")]
    if levels:
        level_rows = [r for r, o in zip(flat, owners) if o in levels]
        report["mean_levels_1_4"] = {
            "SR": round(float(np.mean([report[k]["SR"] for k in levels])), 4),
            "CR": round(float(np.mean([report[k]["CR"] for k in levels])), 4),
            "TC": int(sum(report[k]["TC"] for k in levels)),
            "MTT": summarize(level_rows).get("MTT"),
        }
    return report


def total_collisions(s: dict) -> Optional[int]:
    """TC của một tập; kết quả cũ (trước khi có TC) thì suy từ CR × n."""
    if s.get("TC") is not None:
        return int(s["TC"])
    if s.get("CR") is not None and s.get("n") is not None:
        return int(round(s["CR"] * s["n"]))
    return None


def format_report(report: dict) -> str:
    lines = [f"{'tập':<16}{'n':>5}{'SR':>8}{'CR':>8}{'TC':>6}{'hết giờ':>9}{'SPL':>8}{'MTT (s)':>9}"]
    for name, s in report.items():
        mtt = f"{s['MTT']:.1f}" if s.get("MTT") is not None else "-"
        tc = total_collisions(s)
        tc_txt = str(tc) if tc is not None else "-"
        if "n" not in s:
            lines.append(f"{name:<16}{'':>5}{s['SR']:>8.2f}{s['CR']:>8.2f}{tc_txt:>6}{'':>9}{'':>8}{mtt:>9}")
            continue
        lines.append(
            f"{name:<16}{s['n']:>5}{s['SR']:>8.2f}{s['CR']:>8.2f}{tc_txt:>6}{s['timeout']:>9.2f}"
            f"{s['SPL']:>8.2f}{mtt:>9}"
        )
    return "\n".join(lines)
