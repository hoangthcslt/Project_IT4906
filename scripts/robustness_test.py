"""
Sim-to-Real Robustness Test (Decision #31)
==========================================
Đánh giá độ bền của các bộ điều khiển đã huấn luyện khi thêm nhiễu cảm biến
LiDAR (Gaussian) và nhiễu trượt bánh xe (Actuator Slip) lúc kiểm thử:
  - Clean     : 0% LiDAR, 0% slip
  - Mild      : 2.5% LiDAR, 1% slip
  - Standard  : 5.0% LiDAR, 2% slip  (Decision #31)
  - Harsh     : 10.0% LiDAR, 5% slip

Mỗi mức nhiễu > 0 được lặp `--trials` lần (mặc định 5 lần với seed khác nhau)
trên toàn bộ 250 bản đồ test (Cấp 1–4 + BARN) để có kết quả ổn định.

Usage:
    venv/Scripts/python.exe scripts/robustness_test.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import neat  # noqa: E402
import numpy as np  # noqa: E402

from src.console import utf8_stdout  # noqa: E402
from src.experiments.evaluation import evaluate_sets, find_sets  # noqa: E402
from src.neat_engine.parallel import ParallelEvaluator, mlp_spec, neat_spec  # noqa: E402

NOISE_LEVELS = (
    ("Clean (0% / 0%)", 0.00, 0.00),
    ("Mild (2.5% / 1%)", 0.025, 0.01),
    ("Decision #31 (5% / 2%)", 0.05, 0.02),
    ("Harsh (10% / 5%)", 0.10, 0.05),
)

EVAL_SETS = ("test/level_1", "test/level_2", "test/level_3", "test/level_4", "test_barn")


def load_neat_spec(genome_path: Path, config_path: Path) -> dict:
    with open(genome_path, "rb") as f:
        genome = pickle.load(f)
    cfg = neat.Config(
        neat.DefaultGenome, neat.DefaultReproduction,
        neat.DefaultSpeciesSet, neat.DefaultStagnation,
        str(config_path),
    )
    return neat_spec(genome, str(config_path.resolve()), not bool(cfg.genome_config.feed_forward))


def load_mlp_spec(npz_path: Path) -> dict:
    z = np.load(npz_path)
    return mlp_spec(z["params"], [int(x) for x in z["layers"]])


def discover_controllers() -> list[tuple[str, dict]]:
    controllers: list[tuple[str, dict]] = [
        ("NEAT M6 (demo)", load_neat_spec(ROOT / "demo/champion_genome.pkl", ROOT / "demo/neat_config.ini")),
    ]
    # Chọn seed tốt nhất hiện có của R0, M6 (10-seed), GA B1 trong output/bench_10seeds/
    candidates = [
        ("NEAT R0 (seed 7)", "neat", ROOT / "output/bench_10seeds/R0/seed_7"),
        ("NEAT M6 (seed 7)", "neat", ROOT / "output/bench_10seeds/M6/seed_7"),
        ("GA B1 (seed 9)", "mlp", ROOT / "output/bench_10seeds/GA_B1/seed_9"),
    ]
    for label, kind, folder in candidates:
        if kind == "neat" and (folder / "champion_genome.pkl").exists():
            cfg_p = folder / "neat_config.ini"
            controllers.append((label, load_neat_spec(folder / "champion_genome.pkl", cfg_p)))
        elif kind == "mlp" and (folder / "champion_params.npz").exists():
            controllers.append((label, load_mlp_spec(folder / "champion_params.npz")))
    controllers.append(("Rule B4", {"kind": "rule"}))
    return controllers


def plot_robustness(results: dict, out_path: Path):
    labels = [lv[0] for lv in NOISE_LEVELS]
    x = np.arange(len(labels))
    colors = ["#6250d6", "#2a78d6", "#1baf7a", "#e34948", "#eb6834"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    for ax, metric_key, title in (
        (axes[0], "mean_levels_1_4", "TB Cấp 1–4 (200 bản đồ test)"),
        (axes[1], "test_barn", "BARN Zero-Shot (50 bản đồ)"),
    ):
        for idx, (ctrl_name, per_noise) in enumerate(results.items()):
            means = [per_noise[lv]["sets"][metric_key]["SR_mean"] * 100.0 for lv in labels]
            stds = [per_noise[lv]["sets"][metric_key]["SR_std"] * 100.0 for lv in labels]
            col = colors[idx % len(colors)]
            ax.errorbar(x, means, yerr=stds, marker="o", lw=2.0, capsize=4, label=ctrl_name, color=col)
            for xi, yi in zip(x, means):
                ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 6),
                            ha="center", fontsize=8, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Tỉ lệ thành công SR (%)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 82)
        ax.grid(True, linestyle="--", alpha=0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=len(results), frameon=False, fontsize=9.5)
    fig.suptitle("Kiểm thử Độ bền Sim-to-Real (Nhiễu LiDAR / Trượt bánh xe — Decision #31)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Chạy kiểm thử độ bền nhiễu Sim-to-Real (Decision #31)")
    ap.add_argument("--data-dir", default="data/maps")
    ap.add_argument("--trials", type=int, default=5, help="số lần lặp mỗi mức nhiễu > 0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-dir", default="docs/benchmark")
    args = ap.parse_args()

    t0 = time.time()
    sets = find_sets(ROOT / args.data_dir, EVAL_SETS)
    controllers = discover_controllers()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict = {}
    with ParallelEvaluator(args.workers) as ev:
        for ctrl_name, spec in controllers:
            print(f"\n=== Robustness: {ctrl_name} ===", flush=True)
            all_results[ctrl_name] = {}
            for lv_name, l_std, w_std in NOISE_LEVELS:
                n_trials = 1 if (l_std == 0.0 and w_std == 0.0) else args.trials
                trial_reports = []
                for tr in range(n_trials):
                    rep = evaluate_sets(
                        spec, sets, evaluator=ev,
                        lidar_noise_std=l_std,
                        wheel_slip_std=w_std,
                        env_seed=1000 * tr if n_trials > 1 else None,
                    )
                    trial_reports.append(rep)

                agg_sets = {}
                for s_key in list(EVAL_SETS) + ["mean_levels_1_4"]:
                    srs = np.array([r[s_key]["SR"] for r in trial_reports], dtype=float)
                    crs = np.array([r[s_key]["CR"] for r in trial_reports], dtype=float)
                    agg_sets[s_key] = {
                        "SR_mean": round(float(srs.mean()), 4),
                        "SR_std": round(float(srs.std(ddof=1)) if len(srs) > 1 else 0.0, 4),
                        "CR_mean": round(float(crs.mean()), 4),
                    }
                all_results[ctrl_name][lv_name] = {
                    "lidar_noise_std": l_std,
                    "wheel_slip_std": w_std,
                    "n_trials": n_trials,
                    "sets": agg_sets,
                }
                tb = agg_sets["mean_levels_1_4"]
                barn = agg_sets["test_barn"]
                l4 = agg_sets["test/level_4"]
                print(
                    f"  {lv_name:<24} | TB 1-4: {tb['SR_mean']*100:5.1f}% (±{tb['SR_std']*100:.1f})  "
                    f"L4: {l4['SR_mean']*100:5.1f}%  BARN: {barn['SR_mean']*100:5.1f}%  CR_TB: {tb['CR_mean']*100:4.1f}%",
                    flush=True,
                )
        ev.close()

    # Lưu JSON + biểu đồ + báo cáo markdown
    (out_dir / "robustness_results.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    plot_robustness(all_results, out_dir / "robustness_chart.png")

    md = [
        "# Kết quả Kiểm thử Độ bền Sim-to-Real (Decision #31)",
        "",
        f"Mỗi mức nhiễu > 0 được lặp **{args.trials} lần** trên toàn bộ 250 bản đồ test (Cấp 1–4 + BARN).",
        "",
        "## 1. Tỉ lệ thành công TB Cấp 1–4 (%) và Mức suy giảm tại ngưỡng chuẩn (5% LiDAR / 2% trượt bánh)",
        "",
        "| Bộ điều khiển | Clean (0%/0%) | Mild (2.5%/1%) | **Decision #31 (5%/2%)** | Harsh (10%/5%) | Δ (Clean → 5%/2%) | Độ giữ hiệu năng |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for ctrl_name, per_noise in all_results.items():
        vals = [per_noise[lv[0]]["sets"]["mean_levels_1_4"]["SR_mean"] * 100.0 for lv in NOISE_LEVELS]
        delta = vals[2] - vals[0]
        retain = (vals[2] / vals[0] * 100.0) if vals[0] > 0 else 0.0
        md.append(
            f"| **{ctrl_name}** | {vals[0]:.1f}% | {vals[1]:.1f}% | **{vals[2]:.1f}%** | {vals[3]:.1f}% | {delta:+.1f} pp | **{retain:.1f}%** |"
        )

    md += [
        "",
        "## 2. Tỉ lệ thành công trên BARN Zero-Shot (%) theo mức nhiễu",
        "",
        "| Bộ điều khiển | Clean (0%/0%) | Mild (2.5%/1%) | **Decision #31 (5%/2%)** | Harsh (10%/5%) | Δ (Clean → 5%/2%) |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for ctrl_name, per_noise in all_results.items():
        vals = [per_noise[lv[0]]["sets"]["test_barn"]["SR_mean"] * 100.0 for lv in NOISE_LEVELS]
        md.append(
            f"| **{ctrl_name}** | {vals[0]:.1f}% | {vals[1]:.1f}% | **{vals[2]:.1f}%** | {vals[3]:.1f}% | {vals[2] - vals[0]:+.1f} pp |"
        )

    md.append("")
    md.append("![Biểu đồ kiểm thử độ bền Sim-to-Real](robustness_chart.png)")
    (out_dir / "robustness_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nHoàn tất trong {time.time() - t0:.1f}s. Đã ghi {out_dir / 'robustness_report.md'} & robustness_chart.png")


if __name__ == "__main__":
    main()
