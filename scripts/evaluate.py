"""
Evaluate — chấm một bộ điều khiển trên các tập test (sửa lỗi L04)
====================================================================
Hỗ trợ NEAT champion/genome, GA MLP params, Rule B4, APF B5; hỗ trợ kiểm tra
cảm biến/robot (NEAT_ROBOT, NEAT_LIDAR_MODE, NEAT_LIDAR_N, NEAT_SECTOR_LAYOUT),
backend cpu/batch/gpu, và tùy chọn nhiễu Sim-to-Real / sub-ray pooling.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import neat  # noqa: E402
import numpy as np  # noqa: E402

from src.env.kinematics import DT, MAX_STEPS, sensor_summary  # noqa: E402
from src.experiments.evaluation import DEFAULT_SETS, evaluate_sets, find_sets, format_report  # noqa: E402
from src.neat_engine.parallel import (EVAL_BACKENDS, backend_label, make_evaluator, mlp_spec, neat_spec,  # noqa: E402
                                      resolve_backend)


def check_sensor(summary_path: Path) -> dict:
    """Kiểm tra khớp robot/cảm biến với summary.json và trả về dict summary (rỗng nếu không tồn tại)."""
    if not summary_path.exists():
        return {}
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    have = sensor_summary()

    def name(s):
        if s is None:
            return "robot old, 12 tia điểm (mặc định)"
        return (f"robot {s.get('robot', 'old')}, {s['mode']}, N = {s['n']}"
                + (f", bố cục {s['layout']}" if s.get("layout") else ""))

    if "sensor" in summary and summary["sensor"] != have:
        run, now = name(summary["sensor"]), name(have)
        extra = " (khác ở các hằng của robot: lượt chạy từ bản mã khác)" if run == now else ""
        raise SystemExit(f"{summary_path}: lượt chạy dùng {run}, tiến trình này dùng {now}{extra}. Đặt NEAT_ROBOT, "
                         f"NEAT_LIDAR_MODE, NEAT_LIDAR_N, NEAT_SECTOR_LAYOUT theo \"sensor\" rồi chạy lại.")
    if "sensor" not in summary and have is not None:
        if have.get("robot") == "waffle":
            raise SystemExit(f"{summary_path} không ghi \"sensor\": lượt chạy dùng robot cũ, 12 tia điểm (mặc định), "
                             f"tiến trình này dùng {name(have)}. Bỏ cả bốn biến NEAT_ROBOT, NEAT_LIDAR_MODE, "
                             f"NEAT_LIDAR_N, NEAT_SECTOR_LAYOUT rồi chạy lại.")
        print(f"Cảnh báo: {summary_path} không ghi \"sensor\" (lượt chạy 12 tia điểm mặc định?), "
              f"tiến trình này dùng {name(have)}.")
    return summary


def build_spec(args) -> tuple[dict, str, int]:
    """Trả về (policy_spec, label, default_lidar_subrays)."""
    if args.run_dir:
        run = Path(args.run_dir)
        summary = check_sensor(run / "summary.json")
        cfg = run / "neat_config.ini"
        if not cfg.exists():
            cfg = Path(summary["config"])
        with open(run / "champion_genome.pkl", "rb") as f:
            genome = pickle.load(f)
        subrays = int(summary.get("lidar_subrays", 1))
        return _neat(genome, cfg, args.recurrent), f"NEAT champion {run}", subrays
    if args.genome:
        with open(args.genome, "rb") as f:
            genome = pickle.load(f)
        return _neat(genome, Path(args.config), args.recurrent), f"NEAT genome {args.genome}", 1
    if args.mlp_params:
        summary = check_sensor(Path(args.mlp_params).parent / "summary.json")
        z = np.load(args.mlp_params)
        subrays = int(summary.get("lidar_subrays", 1))
        return mlp_spec(z["params"], [int(x) for x in z["layers"]]), f"MLP {args.mlp_params}", subrays
    if args.controller:
        return {"kind": args.controller}, f"controller {args.controller}", 1
    raise SystemExit("Cần một trong: --run-dir, --genome, --mlp-params, --controller")


def display_name(args, spec: dict) -> str:
    """Tên bộ điều khiển ghi trên ảnh và trang HTML (NEAT; GA, Rule và APF ghi nhãn baseline)."""
    from src.visual_report import short_path
    if spec["kind"] == "neat":
        kind = "hồi quy" if spec.get("recurrent") else "truyền thẳng"
        src = args.run_dir if args.run_dir else args.genome
        return f"NEAT {kind} · {short_path(src)}"
    if spec["kind"] == "mlp":
        layers = "-".join(str(x) for x in spec.get("layers") or [])
        return f"GA, mạng cố định {layers} (baseline) · {short_path(args.mlp_params)}"
    if spec["kind"] == "apf":
        return "APF, trường thế nhân tạo (baseline B5, không học)"
    if spec["kind"] == "rule":
        return "Rule-Based, luật phản xạ (baseline B4, không học)"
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
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--lidar-subrays", type=int, default=None,
                    help="số tia con mỗi vùng 30° (mặc định tự đọc từ summary.json hoặc 1)")
    ap.add_argument("--lidar-noise", type=float, default=0.0,
                    help="độ lệch chuẩn nhiễu Gauss LiDAR (mặc định 0.0; chỉ dùng trên cpu)")
    ap.add_argument("--wheel-slip", type=float, default=0.0,
                    help="độ lệch chuẩn trượt bánh nhân tính (mặc định 0.0; chỉ dùng trên cpu)")
    ap.add_argument("--env-seed", type=int, default=None, help="seed nhiễu môi trường khi test robustness")
    ap.add_argument("--no-visual", action="store_true",
                    help="không ghi ảnh bảng, ảnh biểu đồ và trang HTML cạnh file JSON")
    ap.add_argument("--backend", choices=list(EVAL_BACKENDS), default=None,
                    help="cách đánh giá: cpu (mặc định), batch (NumPy theo lô), gpu (CuPy trùng từng bit)")
    ap.add_argument("--inexact", action="store_true",
                    help="chỉ với --backend gpu: hàm siêu việt trên GPU, KHÔNG trùng bit; không dùng cho benchmark")
    args = ap.parse_args()
    if args.inexact and resolve_backend(args.backend) != "gpu":
        ap.error("--inexact chỉ dùng với --backend gpu")

    spec, label, default_subrays = build_spec(args)
    subrays = args.lidar_subrays if args.lidar_subrays is not None else default_subrays
    if (subrays > 1 or args.lidar_noise > 0.0 or args.wheel_slip > 0.0 or spec["kind"] == "rule") and resolve_backend(args.backend) != "cpu":
        ap.error("--lidar-subrays > 1, nhiễu Sim-to-Real hoặc controller=rule chỉ chạy trên backend cpu")

    sets = find_sets(args.data_dir, args.sets.split(","))
    with make_evaluator(args.workers, args.backend, **({"exact": False} if args.inexact else {})) as ev:
        backend = backend_label(ev)
        if backend != "cpu":
            print(f"Backend đánh giá thực dùng: {backend}", flush=True)
        report = evaluate_sets(
            spec, sets, evaluator=ev,
            lidar_subrays=subrays,
            lidar_noise_std=args.lidar_noise,
            wheel_slip_std=args.wheel_slip,
            env_seed=args.env_seed,
        )
        ev.close()
    print(label)
    print(format_report(report))

    out = args.out or (str(Path(args.run_dir) / "test_results.json") if args.run_dir else None)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        result = {"policy": label, "results": report}
        if backend != "cpu":
            result["backend"] = backend
        if subrays > 1:
            result["lidar_subrays"] = subrays
        if args.lidar_noise > 0.0 or args.wheel_slip > 0.0:
            result["lidar_noise_std"] = args.lidar_noise
            result["wheel_slip_std"] = args.wheel_slip
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nĐã ghi {out}")
        if not args.no_visual:
            from src.visual_report import eval_report, print_written, short_path, warn_failed
            try:
                print_written(eval_report(report, display_name(args, spec), Path(out).with_suffix(""),
                                          source=f"{short_path(out)} (scripts/evaluate.py)",
                                          max_steps=MAX_STEPS, dt=DT))
            except Exception as e:  # noqa: BLE001
                warn_failed("ảnh và trang HTML", e)


if __name__ == "__main__":
    main()
