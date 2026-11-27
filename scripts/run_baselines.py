"""
Run Baselines — B1, B2 (GA mạng cố định), B3 (Random Search), B4 (Rule), B5 (APF)
===================================================================================
Huấn luyện và chấm các baseline theo CÙNG giao thức với NEATRunner (Q1 công bằng):
  - cùng lịch học (--schedule uniform|curriculum, L34),
  - cùng số bản đồ mỗi thế hệ, dùng chung cho cả quần thể,
  - cùng fitness (tiến độ geodesic, L26), cùng ngân sách pop × thế hệ × bản đồ,
  - champion chọn trên val (top-5 theo fitness, mỗi --val-every thế hệ),
  - hỗ trợ cảm biến hình quạt / TurtleBot3 Waffle Pi (NEAT_ROBOT, NEAT_LIDAR_MODE, NEAT_LIDAR_N),
  - hỗ trợ --backend cpu | batch | gpu (trùng từng bit).
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.baselines.fixed_ga import SimpleGA  # noqa: E402
from src.env.geodesic import DEFAULT_CACHE_DIR  # noqa: E402
from src.env.kinematics import OBS_DIM, sensor_summary  # noqa: E402
from src.experiments.evaluation import evaluate_sets, find_sets, format_report  # noqa: E402
from src.neat_engine.curriculum import CurriculumManager, UniformSchedule  # noqa: E402
from src.neat_engine.parallel import (EVAL_BACKENDS, ParallelEvaluator, backend_label, make_evaluator,  # noqa: E402
                                      mlp_spec, resolve_backend)

LAYERS = {"ga_b1": [OBS_DIM, 8, 2], "ga_b2": [OBS_DIM, 16, 8, 2], "random": [OBS_DIM, 8, 2]}


def train(args, ev: ParallelEvaluator, out_dir: Path) -> tuple[np.ndarray, list[int], dict]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    layers = LAYERS[args.baseline]
    lv = {"levels": tuple(int(x) for x in args.levels.split(","))} if args.levels else {}
    if args.schedule == "curriculum":
        schedule = CurriculumManager(args.data_dir, rng=rng, max_gens_per_level=max(10, math.ceil(args.generations / 5)), **lv)
    else:
        schedule = UniformSchedule(args.data_dir, rng=rng, **lv)
    val = schedule.all_val_maps()
    val_paths = [p for lvl in sorted(val) for p in val[lvl]]
    val_levels = np.array([lvl for lvl in sorted(val) for _ in val[lvl]])

    ga = SimpleGA(layers, pop_size=args.pop, rng=rng)

    opts: dict = {"progress": args.progress, "geo_cache": args.geo_cache or DEFAULT_CACHE_DIR}
    if args.lidar_subrays > 1:
        opts["lidar_subrays"] = args.lidar_subrays
    if args.lidar_noise > 0.0:
        opts["lidar_noise_std"] = args.lidar_noise
    if args.wheel_slip > 0.0:
        opts["wheel_slip_std"] = args.wheel_slip

    champion, champion_key, champion_gen, champion_val = None, None, None, None
    history, episodes, t_start = [], 0, time.time()
    for gen in range(1, args.generations + 1):
        t0 = time.time()
        if args.baseline == "random" and gen > 1:
            ga.population = rng.standard_normal(ga.population.shape) * 0.2
        maps = schedule.get_train_maps(args.maps_per_eval)
        schedule.tick()
        pop = ga.population
        res = ev.map([(mlp_spec(p, layers), maps, opts) for p in pop])
        fit = np.array([np.mean([r["fitness"] for r in rr]) for rr in res])
        solved = np.array([np.mean([r["success"] for r in rr]) for rr in res])
        ga.fitnesses = fit
        episodes += len(pop) * len(maps)

        promotion = None
        if isinstance(schedule, CurriculumManager) and schedule.should_evaluate(gen) and not schedule.is_max_level:
            top = np.argsort(-fit, kind="stable")[:5]
            rr = ev.map([(mlp_spec(pop[i], layers), schedule.get_val_maps(), opts) for i in top])
            promotion = schedule.check_promotion(max(np.mean([r["success"] for r in x]) for x in rr), generation=gen)

        check = None
        if gen % args.val_every == 0 or gen == args.generations:
            top = np.argsort(-fit, kind="stable")[:5]
            rr = ev.map([(mlp_spec(pop[i], layers), val_paths, opts) for i in top])
            best_here = -1.0
            for i, x in zip(top, rr):
                succ = np.array([r["success"] for r in x], dtype=float)
                if args.val_key == "per_level":
                    sr = float(np.mean([succ[val_levels == l].mean() for l in sorted(set(val_levels.tolist()))]))
                else:
                    sr = float(succ.mean())
                key = (sr, float(np.mean([r["fitness"] for r in x])))
                best_here = max(best_here, key[0])
                if champion_key is None or key > champion_key:
                    champion, champion_key, champion_gen = pop[i].copy(), key, gen
                    champion_val = {int(l): round(float(succ[val_levels == l].mean()), 4) for l in sorted(set(val_levels.tolist()))}
            check = round(best_here, 4)

        history.append({"generation": gen, "level": schedule.current_level, "best_fitness": float(fit.max()),
                        "mean_fitness": float(fit.mean()), "best_solved": float(solved.max()),
                        "promotion": promotion, "val_check": check, "seconds": round(time.time() - t0, 2)})
        print(f"  Gen {gen:4d} | L{schedule.current_level} | best={fit.max():.2f} mean={fit.mean():.2f} "
              f"solved={solved.max():.2f}" + (f"  PROMOTED ({promotion})" if promotion else "")
              + (f"  val_SR={check:.2f}" if check is not None else "") + f" | {time.time() - t0:.1f}s", flush=True)
        if args.baseline != "random":
            ga.evolve()

    np.savez(out_dir / "champion_params.npz", params=champion, layers=np.array(layers))
    summary = {"baseline": args.baseline, "layers": layers, "seed": args.seed, "schedule": schedule.name,
               "pop": args.pop, "generations": args.generations, "maps_per_eval": args.maps_per_eval,
               "train_episodes": episodes, "highest_level_trained": schedule.highest_level,
               "promotions": schedule.promotions, "champion_generation": champion_gen,
               "champion_val": champion_val, "champion_val_mean": champion_key[0] if champion_key else None,
               "wall_seconds": round(time.time() - t_start, 1)}
    if args.val_key != "pooled":
        summary["val_key"] = args.val_key
    if args.levels:
        summary["levels"] = [int(x) for x in args.levels.split(",")]
    with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return champion, layers, summary


def main():
    from src.console import utf8_stdout
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Huấn luyện và chấm các baseline B1–B5")
    ap.add_argument("--baseline", required=True, choices=["ga_b1", "ga_b2", "random", "rule", "apf"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=150)
    ap.add_argument("--pop", type=int, default=150)
    ap.add_argument("--maps-per-eval", type=int, default=8)
    ap.add_argument("--schedule", choices=["uniform", "curriculum"], default="uniform")
    ap.add_argument("--progress", choices=["geodesic", "euclid"], default="geodesic")
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-dir", default="data/maps")
    ap.add_argument("--geo-cache", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--levels", type=str, default=None,
                    help="các ô cấp trong --data-dir, ví dụ 1 (chỉ một bộ) hoặc 1,2,3,4,5,6 (mặc định 1,2,3,4)")
    ap.add_argument("--val-key", choices=["pooled", "per_level"], default="pooled",
                    help="khóa chọn champion: SR gộp mọi bản đồ val (mặc định) hoặc trung bình SR từng cấp")
    ap.add_argument("--lidar-subrays", type=int, default=1, help="số tia con mỗi vùng (chỉ dùng trên cpu)")
    ap.add_argument("--lidar-noise", type=float, default=0.0, help="nhiễu Gauss LiDAR (chỉ dùng trên cpu)")
    ap.add_argument("--wheel-slip", type=float, default=0.0, help="trượt bánh nhân tính (chỉ dùng trên cpu)")
    ap.add_argument("--backend", choices=list(EVAL_BACKENDS), default=None,
                    help="cách đánh giá: cpu (mặc định), batch (NumPy theo lô), gpu (CuPy trùng từng bit)")
    ap.add_argument("--inexact", action="store_true",
                    help="chỉ với --backend gpu: hàm siêu việt trên GPU, KHÔNG trùng bit; không dùng cho benchmark")
    args = ap.parse_args()
    if args.inexact and resolve_backend(args.backend) != "gpu":
        ap.error("--inexact chỉ dùng với --backend gpu")
    if (args.lidar_subrays > 1 or args.lidar_noise > 0.0 or args.wheel_slip > 0.0 or args.baseline == "rule") and resolve_backend(args.backend) != "cpu":
        ap.error("--lidar-subrays > 1, nhiễu Sim-to-Real hoặc baseline=rule chỉ chạy trên backend cpu")

    trained = args.baseline in LAYERS
    out_dir = Path(args.output_dir or (f"output/baselines/{args.baseline}" + (f"/seed_{args.seed}" if trained else "")))
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = find_sets(args.data_dir)

    with make_evaluator(args.workers, args.backend, **({"exact": False} if args.inexact else {})) as ev:
        backend = backend_label(ev)
        if backend != "cpu":
            print(f"Backend đánh giá thực dùng: {backend}", flush=True)
        if trained:
            params, layers, summary = train(args, ev, out_dir)
            spec = mlp_spec(params, layers)
        else:
            spec, summary = {"kind": args.baseline}, {"baseline": args.baseline}
        report = evaluate_sets(
            spec, sets, evaluator=ev,
            lidar_subrays=args.lidar_subrays,
            lidar_noise_std=args.lidar_noise,
            wheel_slip_std=args.wheel_slip,
        )
        ev.close()

    sensor = sensor_summary()
    if sensor is not None:
        summary["sensor"] = sensor
    if args.lidar_subrays > 1:
        summary["lidar_subrays"] = args.lidar_subrays
    if backend != "cpu":
        summary["backend"] = backend
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    result = {"policy": args.baseline, "results": report}
    if backend != "cpu":
        result["backend"] = backend
    with open(out_dir / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n{args.baseline} (seed {args.seed})")
    print(format_report(report))
    print(f"\nĐã ghi {out_dir}")


if __name__ == "__main__":
    main()
