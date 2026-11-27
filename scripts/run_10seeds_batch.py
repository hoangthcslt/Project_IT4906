"""
Batch Runner — Priority 1 (10-Seed Core Statistical Benchmark)
===============================================================
Chạy bổ sung các seed còn thiếu để đủ 10 seeds (0..9) theo đúng giao thức đợt 5
(150 thế hệ × 150 cá thể × 8 map = 180.000 lượt, geodesic, val_every=10):
  - R0    : seeds 4..9 (ghép với seeds 0..3 đã có trong docs/benchmark/benchmark_results.json)
  - GA B1 : seeds 3..9 (ghép với seeds 0..2 đã có)
  - M6    : seeds 3..9 (ghép với seeds 0..2 đã có)
  - B4 (rule) & B5 (apf): chạy chấm test và lưu output/baselines/{rule,apf}/

Tính năng:
  - Prefetch song song toàn bộ 1.100 bản đồ train+val vào output/geo_cache/ trước khi chạy.
  - Chạy song song `--parallel-jobs` tiến trình huấn luyện (mặc định 2 jobs × 8 workers = 16 luồng).
  - Resumable: tự bỏ qua các lượt đã có `test_results.json`.

Usage:
    venv/Scripts/python.exe scripts/run_10seeds_batch.py
    venv/Scripts/python.exe scripts/run_10seeds_batch.py --parallel-jobs 2 --workers-per-job 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.console import utf8_stdout  # noqa: E402
from src.env.geodesic import DEFAULT_CACHE_DIR, ensure_cached  # noqa: E402


def _prefetch_one(path_str: str) -> bool:
    with open(path_str, "r", encoding="utf-8") as f:
        m = json.load(f)
    ensure_cached(m, DEFAULT_CACHE_DIR)
    return True


def prefetch_all_maps(data_dir: Path, workers: int = 12) -> None:
    """Tính sẵn toàn bộ trường geodesic cho 1.000 map train + 100 map val."""
    paths: list[str] = []
    for split in ("train", "val"):
        for lvl in (1, 2, 3, 4):
            folder = data_dir / split / f"level_{lvl}"
            paths.extend(str(p.resolve()) for p in sorted(folder.glob("*.json")))

    t0 = time.time()
    print(f"[Prefetch] Đảm bảo geodesic cache cho {len(paths)} bản đồ train+val ({workers} workers)...", flush=True)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_prefetch_one, paths, chunksize=8))
    print(f"[Prefetch] Xong {len(paths)} bản đồ trong {time.time() - t0:.1f}s.", flush=True)


def run_non_learning_baselines(python_exe: str, workers: int) -> None:
    """Chạy B4 (rule) và B5 (apf) nếu chưa có test_results.json."""
    for name in ("rule", "apf"):
        out_dir = ROOT / "output" / "baselines" / name
        res_file = out_dir / "test_results.json"
        if res_file.exists():
            print(f"[Baseline {name}] Đã có {res_file.relative_to(ROOT)}, bỏ qua.", flush=True)
            continue
        print(f"[Baseline {name}] Đang chấm trên các tập test...", flush=True)
        cmd = [
            python_exe, str(ROOT / "scripts" / "run_baselines.py"),
            "--baseline", name,
            "--workers", str(workers),
            "--output-dir", str(out_dir),
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"Baseline {name} thất bại:\n{proc.stderr}\n{proc.stdout}")
        rep = json.loads(res_file.read_text(encoding="utf-8"))["results"]
        print(
            f"[Baseline {name}] Xong: TB_1_4={rep['mean_levels_1_4']['SR']:.1%} "
            f"(L1={rep['test/level_1']['SR']:.0%}, L2={rep['test/level_2']['SR']:.0%}, "
            f"L3={rep['test/level_3']['SR']:.0%}, L4={rep['test/level_4']['SR']:.0%}, "
            f"BARN={rep['test_barn']['SR']:.0%})",
            flush=True,
        )


def build_jobs(out_root: Path, generations: int, maps_per_eval: int, workers_per_job: int, methods: list[str]) -> list[dict]:
    """Tạo danh sách job các seed còn thiếu (ưu tiên R0 & GA B1 nhanh trước, rồi M6)."""
    plan = {
        "R0": list(range(4, 10)),       # 6 seeds (0..3 đã có)
        "GA_B1": list(range(3, 10)),    # 7 seeds (0..2 đã có)
        "M6": list(range(3, 10)),       # 7 seeds (0..2 đã có)
    }
    jobs: list[dict] = []
    for method in methods:
        for seed in plan[method]:
            run_dir = out_root / method / f"seed_{seed}"
            jobs.append({
                "method": method,
                "seed": seed,
                "run_dir": run_dir,
                "generations": generations,
                "maps_per_eval": maps_per_eval,
                "workers": workers_per_job,
            })
    return jobs


def execute_job(job: dict, python_exe: str) -> dict:
    method = job["method"]
    seed = job["seed"]
    run_dir: Path = job["run_dir"]
    test_json = run_dir / "test_results.json"
    summary_json = run_dir / "summary.json"
    t0 = time.time()

    if test_json.exists():
        rep = json.loads(test_json.read_text(encoding="utf-8"))["results"]
        return {"method": method, "seed": seed, "status": "skipped", "seconds": 0.0, "results": rep}

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"

    if method == "GA_B1":
        cmd = [
            python_exe, str(ROOT / "scripts" / "run_baselines.py"),
            "--baseline", "ga_b1",
            "--seed", str(seed),
            "--generations", str(job["generations"]),
            "--pop", "150",
            "--maps-per-eval", str(job["maps_per_eval"]),
            "--schedule", "uniform",
            "--progress", "geodesic",
            "--val-every", "10",
            "--workers", str(job["workers"]),
            "--output-dir", str(run_dir),
        ]
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            return {"method": method, "seed": seed, "status": "failed", "seconds": time.time() - t0, "log": str(log_path)}
    else:
        # Train NEAT (R0 hoặc M6) nếu chưa có summary.json
        if not summary_json.exists():
            cmd_train = [
                python_exe, str(ROOT / "scripts" / "train_neat.py"),
                "--config", str(ROOT / "configs" / "neat_recurrent.ini"),
                "--progress", "geodesic",
                "--generations", str(job["generations"]),
                "--maps-per-eval", str(job["maps_per_eval"]),
                "--seed", str(seed),
                "--workers", str(job["workers"]),
                "--val-every", "10",
                "--output-dir", str(run_dir),
                "--no-visual",
            ]
            if method == "R0":
                cmd_train += ["--no-novelty", "--no-curriculum"]
            elif method == "M6":
                cmd_train += ["--novelty", "--curriculum"]
            else:
                raise ValueError(f"Unknown method: {method}")

            with open(log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.run(cmd_train, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                return {"method": method, "seed": seed, "status": "failed", "seconds": time.time() - t0, "log": str(log_path)}

        # Chấm champion trên toàn bộ tập test
        cmd_eval = [
            python_exe, str(ROOT / "scripts" / "evaluate.py"),
            "--run-dir", str(run_dir),
            "--workers", str(job["workers"]),
            "--no-visual",
        ]
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write("\n=== EVALUATE ===\n")
            proc = subprocess.run(cmd_eval, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            return {"method": method, "seed": seed, "status": "failed", "seconds": time.time() - t0, "log": str(log_path)}

    rep = json.loads(test_json.read_text(encoding="utf-8"))["results"]
    return {"method": method, "seed": seed, "status": "done", "seconds": time.time() - t0, "results": rep}


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Chạy bổ sung đủ 10 seeds cho R0, GA B1, M6 + B4/B5")
    ap.add_argument("--output-root", default="output/bench_10seeds")
    ap.add_argument("--data-dir", default="data/maps")
    ap.add_argument("--generations", type=int, default=150)
    ap.add_argument("--maps-per-eval", type=int, default=8)
    ap.add_argument("--parallel-jobs", type=int, default=2, help="số run chạy đồng thời")
    ap.add_argument("--workers-per-job", type=int, default=8, help="số worker CPU cho mỗi run")
    ap.add_argument("--methods", default="R0,GA_B1,M6", help="danh sách phương pháp cách nhau dấu phẩy")
    ap.add_argument("--skip-prefetch", action="store_true")
    ap.add_argument("--skip-baselines", action="store_true")
    args = ap.parse_args()

    python_exe = sys.executable
    out_root = ROOT / args.output_root
    out_root.mkdir(parents=True, exist_ok=True)
    methods = [] if args.methods.strip().lower() in ("", "none") else [m.strip() for m in args.methods.split(",") if m.strip()]

    t_all = time.time()
    if not args.skip_prefetch:
        prefetch_all_maps(ROOT / args.data_dir, workers=min(16, os.cpu_count() or 8))

    if not args.skip_baselines:
        run_non_learning_baselines(python_exe, workers=args.workers_per_job)

    jobs = build_jobs(out_root, args.generations, args.maps_per_eval, args.workers_per_job, methods)
    pending = [j for j in jobs if not (j["run_dir"] / "test_results.json").exists()]
    print(
        f"\n[Batch] Tổng {len(jobs)} jobs ({len(jobs) - len(pending)} đã có sẵn, {len(pending)} cần chạy) | "
        f"{args.parallel_jobs} jobs song song × {args.workers_per_job} workers.",
        flush=True,
    )

    completed = 0
    failures: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel_jobs) as pool:
        future_map = {pool.submit(execute_job, j, python_exe): j for j in jobs}
        for fut in concurrent.futures.as_completed(future_map):
            res = fut.result()
            completed += 1
            m, s, st = res["method"], res["seed"], res["status"]
            if st == "failed":
                failures.append(res)
                print(f"[{completed:2d}/{len(jobs)}] FAILED  {m:<6} seed_{s} ({res['seconds']/60:.1f} min) -> xem {res['log']}", flush=True)
            else:
                rep = res["results"]
                tag = "SKIP" if st == "skipped" else f"{res['seconds']/60:.1f} min"
                print(
                    f"[{completed:2d}/{len(jobs)}] DONE    {m:<6} seed_{s} ({tag}) | "
                    f"TB={rep['mean_levels_1_4']['SR']:.1%} "
                    f"(L1={rep['test/level_1']['SR']:.0%}, L2={rep['test/level_2']['SR']:.0%}, "
                    f"L3={rep['test/level_3']['SR']:.0%}, L4={rep['test/level_4']['SR']:.0%}, "
                    f"BARN={rep['test_barn']['SR']:.0%})",
                    flush=True,
                )

    print(f"\n[Batch] Hoàn tất sau {(time.time() - t_all)/60:.1f} phút. Số lỗi: {len(failures)}.", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
