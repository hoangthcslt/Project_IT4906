"""
Failure Mode Analysis — Trích xuất 3 ca lỗi điển hình & thống kê thất bại
==========================================================================
Chạy champion (mặc định demo/champion_genome.pkl) trên 250 bản đồ test
(Cấp 1–4 + BARN), thống kê phân loại thất bại (VA CHẠM vs HẾT GIỜ), so sánh
chỉ số độ khó giữa bản đồ thành công và thất bại, và vẽ hình 3 cột minh họa
3 ca lỗi điển hình cho báo cáo & Slide bảo vệ (Decision #30).

Usage:
    venv/Scripts/python.exe scripts/failure_analysis.py
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
import neat  # noqa: E402
import numpy as np  # noqa: E402

from src.console import utf8_stdout  # noqa: E402
from src.env.kinematics import GOAL_RADIUS, LIDAR_MAX_RANGE, ROBOT_RADIUS  # noqa: E402
from src.env.robot_env import RobotNavEnv  # noqa: E402


def run_trace(net, map_data: dict, is_recurrent: bool) -> dict:
    env = RobotNavEnv(map_data=map_data)
    obs, _ = env.reset()
    if is_recurrent and hasattr(net, "reset"):
        net.reset()
    done = False
    info: dict = {}
    while not done:
        action = np.asarray(net.activate(obs.tolist()), dtype=np.float32)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc

    lidar_prox = env._last_proximity.copy() if env._last_proximity is not None else None
    lidar_angles = env.theta + env._lidar.ray_angles
    outcome = "goal" if info["is_success"] else ("collision" if info["is_collision"] else "timeout")
    traj = [p.copy() for p in env.trajectory]
    final_pos = env.pos.copy()
    final_theta = float(env.theta)
    env.close()
    return {
        "map_id": map_data["map_id"],
        "outcome": outcome,
        "steps": int(info["steps"]),
        "dist_to_goal": float(info["dist_to_goal"]),
        "d_min": float(info["min_distance_to_goal"]),
        "d0": float(info["d0"]),
        "trajectory": traj,
        "final_pos": final_pos,
        "final_theta": final_theta,
        "lidar_prox": lidar_prox,
        "lidar_angles": lidar_angles,
        "metrics": map_data.get("metrics", {}),
        "map_data": map_data,
    }


def draw_case(ax, trace: dict, title: str, subtitle: str, show_lidar: bool = False):
    m = trace["map_data"]
    segs = np.asarray(m["segments"], dtype=np.float64)
    for seg in segs:
        ax.plot([seg[0, 0], seg[1, 0]], [seg[0, 1], seg[1, 1]], color="#22262e", lw=1.2, zorder=2)

    # Optimal A* path (dashed grey)
    opt = m.get("optimal_path")
    if opt:
        opt_arr = np.asarray(opt)
        ax.plot(opt_arr[:, 0], opt_arr[:, 1], "--", color="#8c96a5", lw=1.1, label="Đường A* tối ưu", zorder=3)

    # Actual robot trajectory
    traj = np.asarray(trace["trajectory"])
    color = "#d63b3b" if trace["outcome"] == "collision" else "#e0841a"
    ax.plot(traj[:, 0], traj[:, 1], color=color, lw=2.0, alpha=0.92, label="Quỹ đạo robot", zorder=4)

    # Start & Goal
    sx, sy = m["start"]
    gx, gy = m["goal"]
    ax.scatter([sx], [sy], s=55, color="#2a78d6", edgecolors="white", linewidths=0.8, zorder=6, label="Xuất phát (S)")
    ax.add_patch(Circle((gx, gy), GOAL_RADIUS, facecolor="#20a868", edgecolor="#126e42", alpha=0.35, lw=1.5, zorder=5))
    ax.scatter([gx], [gy], s=40, marker="*", color="#126e42", zorder=6, label="Đích (G)")

    # Final robot pose + optional LiDAR rays
    fx, fy = trace["final_pos"]
    ax.add_patch(Circle((fx, fy), ROBOT_RADIUS, facecolor=color, edgecolor="white", alpha=0.85, lw=1.2, zorder=7))
    if show_lidar and trace["lidar_prox"] is not None:
        for prox, ang in zip(trace["lidar_prox"], trace["lidar_angles"]):
            dist = (1.0 - float(prox)) * LIDAR_MAX_RANGE
            ax.plot([fx, fx + dist * np.cos(ang)], [fy, fy + dist * np.sin(ang)],
                    color="#f2b705", lw=0.75, alpha=0.65, zorder=3)

    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.2, 10.2)
    ax.set_aspect("equal")
    ax.set_facecolor("#fafaf7")
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.tick_params(labelsize=8, colors="#555")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"{title}\n{subtitle}", fontsize=9.5, fontweight="bold", color="#1a1d24", pad=8)


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Phân tích 3 ca thất bại điển hình cho báo cáo & slide")
    ap.add_argument("--genome", default="demo/champion_genome.pkl")
    ap.add_argument("--config", default="demo/neat_config.ini")
    ap.add_argument("--data-dir", default="data/maps")
    ap.add_argument("--out-fig", default="docs/benchmark/failure_analysis_3_cases.png")
    ap.add_argument("--out-json", default="docs/benchmark/failure_analysis_summary.json")
    args = ap.parse_args()

    cfg = neat.Config(
        neat.DefaultGenome, neat.DefaultReproduction,
        neat.DefaultSpeciesSet, neat.DefaultStagnation,
        str(ROOT / args.config),
    )
    is_rec = not bool(cfg.genome_config.feed_forward)
    with open(ROOT / args.genome, "rb") as f:
        genome = pickle.load(f)
    net = neat.nn.RecurrentNetwork.create(genome, cfg) if is_rec else neat.nn.FeedForwardNetwork.create(genome, cfg)

    data_dir = ROOT / args.data_dir
    sets = ("test/level_1", "test/level_2", "test/level_3", "test/level_4", "test_barn")
    traces_by_set: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}

    for s_name in sets:
        files = sorted((data_dir / s_name).glob("*.json"))
        traces = [run_trace(net, json.loads(fp.read_text(encoding="utf-8")), is_rec) for fp in files]
        traces_by_set[s_name] = traces

        n = len(traces)
        n_goal = sum(1 for t in traces if t["outcome"] == "goal")
        n_col = sum(1 for t in traces if t["outcome"] == "collision")
        n_to = sum(1 for t in traces if t["outcome"] == "timeout")

        def _med(subset, key):
            vals = [t["metrics"].get(key) for t in subset if key in t["metrics"]]
            return round(float(np.median(vals)), 3) if vals else None

        ok_tr = [t for t in traces if t["outcome"] == "goal"]
        fail_tr = [t for t in traces if t["outcome"] != "goal"]
        summary[s_name] = {
            "n": n,
            "goal": n_goal,
            "collision": n_col,
            "timeout": n_to,
            "SR": round(n_goal / n, 4),
            "CR": round(n_col / n, 4),
            "timeout_rate": round(n_to / n, 4),
            "ok_median_trap_depth": _med(ok_tr, "trap_depth"),
            "fail_median_trap_depth": _med(fail_tr, "trap_depth"),
            "ok_median_bottleneck": _med(ok_tr, "bottleneck_clearance"),
            "fail_median_bottleneck": _med(fail_tr, "bottleneck_clearance"),
            "ok_median_tau": _med(ok_tr, "tortuosity"),
            "fail_median_tau": _med(fail_tr, "tortuosity"),
        }
        print(
            f"{s_name:<14} n={n:2d} | GOAL={n_goal:2d} ({n_goal/n:5.1%})  "
            f"COL={n_col:2d} ({n_col/n:5.1%})  TIMEOUT={n_to:2d} ({n_to/n:5.1%}) | "
            f"trap_depth ok/fail={summary[s_name]['ok_median_trap_depth']}/{summary[s_name]['fail_median_trap_depth']}  "
            f"bottleneck ok/fail={summary[s_name]['ok_median_bottleneck']}/{summary[s_name]['fail_median_bottleneck']}"
        )

    # Chọn 3 ca lỗi điển hình rõ ràng nhất:
    # Ca 1: BARN collision (đi sâu vào vùng trụ rồi va chạm do điểm mù tia 30 độ)
    barn_cols = [t for t in traces_by_set["test_barn"] if t["outcome"] == "collision" and t["steps"] >= 80]
    barn_cols.sort(key=lambda t: t["steps"], reverse=True)
    case_barn = barn_cols[len(barn_cols) // 3] if barn_cols else traces_by_set["test_barn"][0]

    # Ca 2: Level 3 timeout (kẹt hành lang dài, không va chạm, tiến được 1 đoạn rồi hết 500 bước)
    l3_tos = [t for t in traces_by_set["test/level_3"] if t["outcome"] == "timeout"]
    l3_tos.sort(key=lambda t: t["metrics"].get("trap_depth", 0.0), reverse=True)
    case_l3 = l3_tos[len(l3_tos) // 4] if l3_tos else traces_by_set["test/level_3"][0]

    # Ca 3: Level 4 timeout (kẹt bẫy chữ U sâu, hết 500 bước)
    l4_tos = [t for t in traces_by_set["test/level_4"] if t["outcome"] == "timeout"]
    l4_tos.sort(key=lambda t: t["metrics"].get("trap_depth", 0.0), reverse=True)
    case_l4 = l4_tos[len(l4_tos) // 4] if l4_tos else traces_by_set["test/level_4"][0]

    # Vẽ hình 3 panel
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=160)
    draw_case(
        axes[0], case_barn,
        f"Ca 1: Điểm mù LiDAR 30° trên BARN ({case_barn['map_id']})",
        f"VA CHẠM tại bước {case_barn['steps']} | khe hẹp {case_barn['metrics'].get('bottleneck_clearance', 0):.2f} m",
        show_lidar=True,
    )
    draw_case(
        axes[1], case_l3,
        f"Ca 2: Hết giờ kẹt hành lang Cấp 3 ({case_l3['map_id']})",
        f"HẾT GIỜ 500 bước | τ={case_l3['metrics'].get('tortuosity', 0):.2f}, sâu bẫy {case_l3['metrics'].get('trap_depth', 0):.2f} m",
        show_lidar=False,
    )
    draw_case(
        axes[2], case_l4,
        f"Ca 3: Kẹt bẫy chữ U sâu Cấp 4 ({case_l4['map_id']})",
        f"HẾT GIỜ 500 bước | τ={case_l4['metrics'].get('tortuosity', 0):.2f}, sâu bẫy {case_l4['metrics'].get('trap_depth', 0):.2f} m",
        show_lidar=False,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Phân tích 3 dạng thất bại điển hình — Champion NEAT M6 (demo/champion_genome.pkl)",
        fontsize=12, fontweight="bold", color="#111", y=0.98,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.93])

    out_fig = ROOT / args.out_fig
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=160)
    plt.close(fig)

    out_data = {
        "champion": args.genome,
        "by_set": summary,
        "selected_cases": {
            "case_1_barn_collision": {
                "map_id": case_barn["map_id"], "steps": case_barn["steps"],
                "dist_to_goal": round(case_barn["dist_to_goal"], 2),
                "bottleneck_clearance": case_barn["metrics"].get("bottleneck_clearance"),
            },
            "case_2_level3_timeout": {
                "map_id": case_l3["map_id"], "steps": case_l3["steps"],
                "dist_to_goal": round(case_l3["dist_to_goal"], 2),
                "tortuosity": case_l3["metrics"].get("tortuosity"),
                "trap_depth": case_l3["metrics"].get("trap_depth"),
            },
            "case_3_level4_timeout": {
                "map_id": case_l4["map_id"], "steps": case_l4["steps"],
                "dist_to_goal": round(case_l4["dist_to_goal"], 2),
                "tortuosity": case_l4["metrics"].get("tortuosity"),
                "trap_depth": case_l4["metrics"].get("trap_depth"),
            },
        },
    }
    out_json = ROOT / args.out_json
    out_json.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã ghi hình: {out_fig.relative_to(ROOT)}")
    print(f"Đã ghi JSON: {out_json.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
