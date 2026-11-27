"""
Evaluate — chấm một bộ điều khiển trên các tập test (sửa lỗi L04)
====================================================================
Trước đây repo không có script kiểm thử: compute_all_metrics, SimpleGA không được gọi ở đâu.

Usage
-----
    # champion NEAT của một lượt huấn luyện (đọc champion_genome.pkl, neat_config.ini, summary.json)
    python scripts/evaluate.py --run-dir output/train

    # genome bất kỳ
    python scripts/evaluate.py --genome path/to/genome.pkl --config configs/neat_recurrent.ini

    # champion GA của scripts/run_baselines.py
    python scripts/evaluate.py --mlp-params output/baselines/ga_b1/seed_0/champion_params.npz


Kết quả in ra màn hình và ghi JSON (mặc định <run-dir>/test_results.json). Có file JSON
thì ghi thêm, cạnh nó: <tên>_bang.png (ảnh bảng), <tên>_bieu_do.png (ảnh biểu đồ TỚI ĐÍCH /
VA CHẠM / HẾT GIỜ từng tập) và <tên>.html (một trang mở bằng trình duyệt, ảnh nhúng sẵn);
--no-visual để bỏ. Đường dẫn các file in ở cuối terminal.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import neat  # noqa: E402
import numpy as np  # noqa: E402

from src.experiments.evaluation import DEFAULT_SETS, evaluate_sets, find_sets, format_report  # noqa: E402
from src.neat_engine.parallel import mlp_spec, neat_spec  # noqa: E402


def build_spec(args) -> tuple[dict, str]:
    if args.run_dir:
        run = Path(args.run_dir)
        cfg = run / "neat_config.ini"
        if not cfg.exists():
            cfg = Path(json.load(open(run / "summary.json", encoding="utf-8"))["config"])
        with open(run / "champion_genome.pkl", "rb") as f:
            genome = pickle.load(f)
        return _neat(genome, cfg, args.recurrent), f"NEAT champion {run}"
    if args.genome:
        with open(args.genome, "rb") as f:
            genome = pickle.load(f)
        return _neat(genome, Path(args.config), args.recurrent), f"NEAT genome {args.genome}"
    if args.mlp_params:
        z = np.load(args.mlp_params)
        return mlp_spec(z["params"], [int(x) for x in z["layers"]]), f"MLP {args.mlp_params}"
    if args.controller:
        return {"kind": args.controller}, f"controller {args.controller}"
    raise SystemExit("Cần một trong: --run-dir, --genome, --mlp-params, --controller")


def display_name(args, spec: dict) -> str:
    """Tên bộ điều khiển ghi trên ảnh và trang HTML (NEAT, GA hoặc baseline phản xạ)."""
    from src.visual_report import short_path
    if spec["kind"] == "neat":
        kind = "hồi quy" if spec.get("recurrent") else "truyền thẳng"
        src = args.run_dir if args.run_dir else args.genome
        return f"NEAT {kind} · {short_path(src)}"
    if spec["kind"] == "mlp":
        layers = "-".join(str(x) for x in spec.get("layers") or [])
        return f"GA, mạng cố định {layers} (baseline) · {short_path(args.mlp_params)}"
    if spec["kind"] == "rule":
        return "Rule-Based Heuristic (baseline B4)"
    if spec["kind"] == "apf":
        return "Artificial Potential Field (baseline B5)"
    return spec["kind"]


def _neat(genome, cfg_path: Path, recurrent):
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                      neat.DefaultStagnation, str(cfg_path))
    if recurrent is None:
        recurrent = not cfg.genome_config.feed_forward
    return neat_spec(genome, str(cfg_path.resolve()), recurrent)


def main():
    from src.console import utf8_stdout
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Chấm bộ điều khiển trên các tập test")
    ap.add_argument("--run-dir", type=str, default=None)
    ap.add_argument("--genome", type=str, default=None)
    ap.add_argument("--config", type=str, default="configs/neat_recurrent.ini")
    ap.add_argument("--mlp-params", type=str, default=None)
    ap.add_argument("--controller", choices=["apf", "rule"], default=None)
    ap.add_argument("--recurrent", dest="recurrent", action="store_true", default=None)
    ap.add_argument("--no-recurrent", dest="recurrent", action="store_false")
    ap.add_argument("--data-dir", type=str, default="data/maps")
    ap.add_argument("--sets", type=str, default=",".join(DEFAULT_SETS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lidar-subrays", type=int, default=None,
                    help="số tia con mỗi vùng góc LiDAR (1 = tia điểm, 7 = 84 tia Sector Min-Pooling; mặc định đọc từ summary.json nếu dùng --run-dir)")
    ap.add_argument("--lidar-noise", type=float, default=0.0,
                    help="độ lệch chuẩn nhiễu Gauss cho LiDAR (Decision #31: 0.05)")
    ap.add_argument("--wheel-slip", type=float, default=0.0,
                    help="độ lệch chuẩn nhiễu trượt bánh xe (Decision #31: 0.02)")
    ap.add_argument("--noise-seed", type=int, default=0, help="seed cho nhiễu môi trường")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--no-visual", action="store_true",
                    help="không ghi ảnh bảng, ảnh biểu đồ và trang HTML cạnh file JSON")
    args = ap.parse_args()

    lidar_subrays = args.lidar_subrays
    if lidar_subrays is None:
        lidar_subrays = 1
        if args.run_dir:
            sp = Path(args.run_dir) / "summary.json"
            if sp.exists():
                lidar_subrays = int(json.loads(sp.read_text(encoding="utf-8")).get("lidar_subrays", 1))

    spec, label = build_spec(args)
    sets = find_sets(args.data_dir, args.sets.split(","))
    report = evaluate_sets(
        spec, sets, workers=args.workers,
        lidar_subrays=lidar_subrays,
        lidar_noise_std=args.lidar_noise,
        wheel_slip_std=args.wheel_slip,
        env_seed=args.noise_seed if (args.lidar_noise > 0 or args.wheel_slip > 0) else None,
    )
    print(label)
    print(format_report(report))

    out = args.out or (str(Path(args.run_dir) / "test_results.json") if args.run_dir else None)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"policy": label, "results": report}, f, indent=2, ensure_ascii=False)
        print(f"\nĐã ghi {out}")
        if not args.no_visual:
            from src.visual_report import eval_report, print_written, short_path, warn_failed
            try:
                print_written(eval_report(report, display_name(args, spec), Path(out).with_suffix(""),
                                          source=f"{short_path(out)} (scripts/evaluate.py)"))
            except Exception as e:  # noqa: BLE001  (ảnh là phần thêm: lỗi vẽ không làm mất file JSON)
                warn_failed("ảnh và trang HTML", e)


if __name__ == "__main__":
    main()
