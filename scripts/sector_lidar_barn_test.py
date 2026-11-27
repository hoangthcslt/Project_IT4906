"""
Sector Min-Pooling LiDAR Benchmark (BARN & Levels 1–4)
======================================================
So sánh cảm biến LiDAR 12 tia điểm gốc (subrays=1, cách 30°) với
Sector Min-Pooling 12 vùng × 7 tia con = 84 tia (subrays=7, cách 4.3°,
vẫn giữ đúng 15 đầu vào cho mạng NEAT):
  1. Zero-shot: đánh giá các bộ điều khiển sẵn có (NEAT M6, NEAT R0, GA B1, Rule B4, APF B5)
     khi chuyển từ subrays=1 sang subrays=7 trên 50 bản đồ BARN & 200 bản đồ Cấp 1–4.
  2. Huấn luyện trực tiếp với Sector LiDAR (50 thế hệ = 60.000 lượt, seed=0, R0 Geodesic)
     đối chứng trực tiếp với R0_geodesic (subrays=1, cùng seed & ngân sách).

Usage:
    venv/Scripts/python.exe scripts/sector_lidar_barn_test.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.robustness_test import discover_controllers, load_neat_spec  # noqa: E402
from src.console import utf8_stdout  # noqa: E402
from src.experiments.evaluation import evaluate_sets, find_sets  # noqa: E402
from src.neat_engine.parallel import ParallelEvaluator  # noqa: E402

EVAL_SETS = ("test/level_1", "test/level_2", "test/level_3", "test/level_4", "test_barn")


def plot_sector_comparison(zero_shot: dict, trained_cmp: dict | None, out_path: Path):
    names = list(zero_shot.keys())
    sr1 = [zero_shot[n]["subrays_1"]["test_barn"]["SR"] * 100.0 for n in names]
    sr7 = [zero_shot[n]["subrays_7"]["test_barn"]["SR"] * 100.0 for n in names]
    cr1 = [zero_shot[n]["subrays_1"]["test_barn"]["CR"] * 100.0 for n in names]
    cr7 = [zero_shot[n]["subrays_7"]["test_barn"]["CR"] * 100.0 for n in names]

    if trained_cmp:
        names.append("NEAT R0\n(train 50g)")
        sr1.append(trained_cmp["point_subrays_1"]["test_barn"]["SR"] * 100.0)
        sr7.append(trained_cmp["sector_subrays_7"]["test_barn"]["SR"] * 100.0)
        cr1.append(trained_cmp["point_subrays_1"]["test_barn"]["CR"] * 100.0)
        cr7.append(trained_cmp["sector_subrays_7"]["test_barn"]["CR"] * 100.0)

    x = np.arange(len(names))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)

    for ax, v1, v7, ylabel, title in (
        (axes[0], sr1, sr7, "SR trên BARN (%)", "Tỉ lệ thành công BARN (cao hơn là tốt hơn)"),
        (axes[1], cr1, cr7, "CR trên BARN (%)", "Tỉ lệ va chạm BARN (thấp hơn là tốt hơn)"),
    ):
        b1 = ax.bar(x - w / 2, v1, w, label="12 tia điểm (30°, gốc)", color="#8a94a6")
        b7 = ax.bar(x + w / 2, v7, w, label="Sector LiDAR 12×7 = 84 tia (4.3°)", color="#1baf7a")
        for bars in (b1, b7):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.0f}%", (bar.get_x() + bar.get_width() / 2, h),
                            textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8.5, rotation=15, ha="right")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("So sánh LiDAR 12 tia điểm vs Sector Min-Pooling (12×7 = 84 tia) trên BARN (50 bản đồ)",
                 fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Đánh giá Sector Min-Pooling LiDAR cho BARN")
    ap.add_argument("--data-dir", default="data/maps")
    ap.add_argument("--subrays", type=int, default=7, help="số tia con mỗi vùng góc (7 = 84 tia)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--train-gens", type=int, default=50, help="số thế hệ huấn luyện đối chứng R0 Sector (0 để bỏ)")
    ap.add_argument("--out-dir", default="docs/benchmark")
    args = ap.parse_args()

    t0 = time.time()
    sets = find_sets(ROOT / args.data_dir, EVAL_SETS)
    controllers = discover_controllers() + [("APF B5", {"kind": "apf"})]
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Zero-shot comparison: subrays=1 vs subrays=7
    zero_shot: dict = {}
    with ParallelEvaluator(args.workers) as ev:
        for name, spec in controllers:
            r1 = evaluate_sets(spec, sets, evaluator=ev, lidar_subrays=1)
            r7 = evaluate_sets(spec, sets, evaluator=ev, lidar_subrays=args.subrays)
            zero_shot[name] = {"subrays_1": r1, f"subrays_{args.subrays}": r7}
            print(
                f"[Zero-shot] {name:<18} | BARN SR: {r1['test_barn']['SR']*100:4.0f}% -> {r7['test_barn']['SR']*100:4.0f}%  "
                f"CR: {r1['test_barn']['CR']*100:4.0f}% -> {r7['test_barn']['CR']*100:4.0f}% | "
                f"TB 1-4 SR: {r1['mean_levels_1_4']['SR']*100:4.1f}% -> {r7['mean_levels_1_4']['SR']*100:4.1f}%",
                flush=True,
            )
        ev.close()

    # 2. Head-to-head training comparison: R0 Geodesic 50 gens seed=0 (subrays=1 vs subrays=7)
    trained_cmp = None
    if args.train_gens > 0:
        sec_run_dir = ROOT / "output" / "compare_sector" / f"R0_sector{args.subrays}"
        if not (sec_run_dir / "summary.json").exists():
            print(f"\n[Train] Huấn luyện R0 Geodesic với Sector LiDAR (subrays={args.subrays}, {args.train_gens} gens, seed=0)...", flush=True)
            cmd = [
                sys.executable, str(ROOT / "scripts" / "train_neat.py"),
                "--config", str(ROOT / "configs" / "neat_recurrent.ini"),
                "--no-novelty", "--no-curriculum", "--progress", "geodesic",
                "--lidar-subrays", str(args.subrays),
                "--generations", str(args.train_gens),
                "--maps-per-eval", "8", "--seed", "0",
                "--workers", str(args.workers),
                "--output-dir", str(sec_run_dir),
                "--no-visual",
            ]
            subprocess.run(cmd, cwd=str(ROOT), check=True)

        # Evaluate trained Sector R0 on subrays=7
        sec_spec = load_neat_spec(sec_run_dir / "champion_genome.pkl", sec_run_dir / "neat_config.ini")
        sec_summary = json.loads((sec_run_dir / "summary.json").read_text(encoding="utf-8"))

        # Load or train baseline point-ray R0 (same 50 gens, seed=0)
        base_run_dir = ROOT / "output" / "compare_l26" / "R0_geodesic"
        if not (base_run_dir / "champion_genome.pkl").exists():
            base_run_dir = ROOT / "output" / "compare_sector" / "R0_point1"
            if not (base_run_dir / "summary.json").exists():
                cmd = [
                    sys.executable, str(ROOT / "scripts" / "train_neat.py"),
                    "--config", str(ROOT / "configs" / "neat_recurrent.ini"),
                    "--no-novelty", "--no-curriculum", "--progress", "geodesic",
                    "--lidar-subrays", "1",
                    "--generations", str(args.train_gens),
                    "--maps-per-eval", "8", "--seed", "0",
                    "--workers", str(args.workers),
                    "--output-dir", str(base_run_dir),
                    "--no-visual",
                ]
                subprocess.run(cmd, cwd=str(ROOT), check=True)
        base_spec = load_neat_spec(base_run_dir / "champion_genome.pkl", base_run_dir / "neat_config.ini")
        base_summary = json.loads((base_run_dir / "summary.json").read_text(encoding="utf-8"))

        with ParallelEvaluator(args.workers) as ev:
            rep_base = evaluate_sets(base_spec, sets, evaluator=ev, lidar_subrays=1)
            rep_sec = evaluate_sets(sec_spec, sets, evaluator=ev, lidar_subrays=args.subrays)
            ev.close()

        trained_cmp = {
            "generations": args.train_gens,
            "seed": 0,
            "point_subrays_1": rep_base,
            "point_wall_seconds": base_summary.get("wall_seconds"),
            "sector_subrays_7": rep_sec,
            "sector_wall_seconds": sec_summary.get("wall_seconds"),
        }
        print(
            f"\n[Trained {args.train_gens}g, seed=0] R0 Point (12 tia) vs R0 Sector ({12*args.subrays} tia):\n"
            f"  BARN   SR: {rep_base['test_barn']['SR']*100:.1f}% -> {rep_sec['test_barn']['SR']*100:.1f}%  |  "
            f"CR: {rep_base['test_barn']['CR']*100:.1f}% -> {rep_sec['test_barn']['CR']*100:.1f}%\n"
            f"  TB 1-4 SR: {rep_base['mean_levels_1_4']['SR']*100:.1f}% -> {rep_sec['mean_levels_1_4']['SR']*100:.1f}%  |  "
            f"L3: {rep_base['test/level_3']['SR']*100:.0f}% -> {rep_sec['test/level_3']['SR']*100:.0f}%  "
            f"L4: {rep_base['test/level_4']['SR']*100:.0f}% -> {rep_sec['test/level_4']['SR']*100:.0f}%\n"
            f"  Wall time: {base_summary.get('wall_seconds')}s vs {sec_summary.get('wall_seconds')}s",
            flush=True,
        )

    out_payload = {"subrays": args.subrays, "zero_shot": zero_shot, "trained_comparison": trained_cmp}
    (out_dir / "sector_lidar_results.json").write_text(
        json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    plot_sector_comparison(zero_shot, trained_cmp, out_dir / "sector_lidar_barn_chart.png")

    md = [
        f"# Kết quả thử nghiệm Sector Min-Pooling LiDAR (12 vùng × {args.subrays} tia = {12*args.subrays} tia)",
        "",
        f"Mỗi vùng góc $30^\\circ$ quét **{args.subrays} tia con** (cách nhau ${360/(12*args.subrays):.2f}^\\circ$, khe hở ở $1\\text{{ m}}$ chỉ $0{{,}}075\\text{{ m}} < 0{{,}}15\\text{{ m}}$ đường kính trụ BARN) rồi lấy `max(proximity)` (khoảng cách gần nhất). Số đầu vào mạng NEAT **vẫn giữ nguyên 15-D**.",
        "",
        "## 1. Đánh giá Zero-Shot (bộ điều khiển sẵn có chuyển sang Sector LiDAR)",
        "",
        "| Bộ điều khiển | BARN SR (12 tia → 84 tia) | BARN CR (12 tia → 84 tia) | TB Cấp 1–4 SR (12 tia → 84 tia) |",
        "|:--|--:|--:|--:|",
    ]
    for name, d in zero_shot.items():
        r1, r7 = d["subrays_1"], d[f"subrays_{args.subrays}"]
        md.append(
            f"| **{name}** | {r1['test_barn']['SR']*100:.0f}% → **{r7['test_barn']['SR']*100:.0f}%** | "
            f"{r1['test_barn']['CR']*100:.0f}% → **{r7['test_barn']['CR']*100:.0f}%** | "
            f"{r1['mean_levels_1_4']['SR']*100:.1f}% → {r7['mean_levels_1_4']['SR']*100:.1f}% |"
        )

    if trained_cmp:
        rb, rs = trained_cmp["point_subrays_1"], trained_cmp["sector_subrays_7"]
        md += [
            "",
            f"## 2. Huấn luyện đối chứng trực tiếp với Sector LiDAR (R0 Geodesic, {args.train_gens} thế hệ = 60.000 lượt, `seed=0`)",
            "",
            "| Cấu hình (60k evals, `seed=0`) | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | **BARN SR** | **BARN CR** | **TB Cấp 1–4** | Thời gian |",
            "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
            f"| **R0 Point (12 tia gốc)** | {rb['test/level_1']['SR']*100:.0f}% | {rb['test/level_2']['SR']*100:.0f}% | "
            f"{rb['test/level_3']['SR']*100:.0f}% | {rb['test/level_4']['SR']*100:.0f}% | "
            f"{rb['test_barn']['SR']*100:.0f}% | {rb['test_barn']['CR']*100:.0f}% | "
            f"{rb['mean_levels_1_4']['SR']*100:.1f}% | {trained_cmp['point_wall_seconds']} s |",
            f"| **R0 Sector (12×{args.subrays} = {12*args.subrays} tia)** | {rs['test/level_1']['SR']*100:.0f}% | {rs['test/level_2']['SR']*100:.0f}% | "
            f"{rs['test/level_3']['SR']*100:.0f}% | {rs['test/level_4']['SR']*100:.0f}% | "
            f"**{rs['test_barn']['SR']*100:.0f}%** | **{rs['test_barn']['CR']*100:.0f}%** | "
            f"**{rs['mean_levels_1_4']['SR']*100:.1f}%** | {trained_cmp['sector_wall_seconds']} s |",
        ]

    md.append("")
    md.append("![So sánh Sector LiDAR trên BARN](sector_lidar_barn_chart.png)")
    (out_dir / "sector_lidar_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nHoàn tất trong {time.time() - t0:.1f}s. Đã ghi {out_dir / 'sector_lidar_report.md'} & sector_lidar_barn_chart.png")


if __name__ == "__main__":
    main()
