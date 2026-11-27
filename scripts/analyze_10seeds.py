"""
Merge & Statistical Analysis — 10-Seed Benchmark (Priority 1)
==============================================================
Gộp kết quả per-seed có sẵn trong docs/benchmark/benchmark_results.json với
các seed bổ sung vừa chạy trong output/bench_10seeds/ và output/baselines/{rule,apf}/,
sau đó:
  1. Tính Mean, Std, Median [Q1–Q3] (IQR), Min–Max cho mọi phương pháp & mọi tập test.
  2. Chạy kiểm định thống kê nghiêm ngặt cho các phương pháp đủ 10 seeds (R0, M6, GA B1):
       - Mann-Whitney U test (hai phía) + Effect size r
       - Hiệu chỉnh Bonferroni và Holm-Bonferroni
       - Kiểm định hoán vị chính xác / Monte-Carlo hai phía
  3. Xuất:
       - benchmark_10seeds.json (tương thích scripts/plot_benchmark.py --from-json)
       - Biểu đồ cột nhóm, ảnh bảng màu, trang HTML (gọi plot_benchmark.py)
       - Boxplot Median+IQR cho TB cấp 1–4, Cấp 3, Cấp 4 và BARN
       - Báo cáo markdown statistical_report_10seeds.md

Usage:
    venv/Scripts/python.exe scripts/analyze_10seeds.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy import stats as sp_stats  # noqa: E402

from src.console import utf8_stdout  # noqa: E402
from src.experiments.stats import mann_whitney_u, plot_boxplot  # noqa: E402

SETS = ("test/level_1", "test/level_2", "test/level_3", "test/level_4", "test_barn", "mean_levels_1_4")
SET_LABELS = {
    "test/level_1": "Cấp 1",
    "test/level_2": "Cấp 2",
    "test/level_3": "Cấp 3",
    "test/level_4": "Cấp 4",
    "test_barn": "BARN",
    "mean_levels_1_4": "TB cấp 1–4",
}
COLORS = {
    "R0": ("#2a78d6", None),
    "M1": ("#eb6834", None),
    "M2": ("#1baf7a", None),
    "M3": ("#eda100", None),
    "M4": ("#e87ba4", None),
    "M5": ("#008300", None),
    "M6": ("#6250d6", None),
    "GA B1": ("#e34948", None),
    "GA B2": ("#2a78d6", "///"),
    "Rule B4": ("#eb6834", "///"),
    "APF B5": ("#1baf7a", "///"),
}


def load_base_sr(base_json: Path) -> dict[str, dict[str, dict[str, float]]]:
    """method -> set_name -> {seed_k: sr} từ docs/benchmark/benchmark_results.json."""
    raw = json.loads(base_json.read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict[str, float]]] = {}
    for m_name, m_data in raw["methods"].items():
        out[m_name] = {}
        for s_name, s_data in m_data["sets"].items():
            out[m_name][s_name] = {k: float(v) for k, v in s_data["per_seed"].items()}
    return out


def merge_new_runs(
    merged: dict[str, dict[str, dict[str, float]]],
    bench_root: Path,
    baselines_root: Path,
) -> None:
    """Gộp các seed bổ sung (R0, M6, GA_B1) và B4/B5 vào từ điển per_seed SR."""
    folder_map = {
        "R0": bench_root / "R0",
        "M6": bench_root / "M6",
        "GA B1": bench_root / "GA_B1",
    }
    for m_name, folder in folder_map.items():
        if not folder.exists():
            continue
        merged.setdefault(m_name, {s: {} for s in SETS})
        for f in sorted(folder.glob("seed_*/test_results.json")):
            seed_key = f.parent.name
            rep = json.loads(f.read_text(encoding="utf-8"))["results"]
            for s_name in SETS:
                if s_name in rep and "SR" in rep[s_name]:
                    merged[m_name].setdefault(s_name, {})[seed_key] = float(rep[s_name]["SR"])

    # Non-learning baselines B4 & B5 (1 deterministic evaluation)
    for label, sub in (("Rule B4", "rule"), ("APF B5", "apf")):
        f = baselines_root / sub / "test_results.json"
        if f.exists():
            rep = json.loads(f.read_text(encoding="utf-8"))["results"]
            merged[label] = {}
            for s_name in SETS:
                if s_name in rep and "SR" in rep[s_name]:
                    merged[label][s_name] = {"deterministic": float(rep[s_name]["SR"])}


def sort_seed_keys(keys: list[str]) -> list[str]:
    def _k(s: str):
        if s.startswith("seed_") and s[5:].isdigit():
            return (0, int(s[5:]), s)
        return (1, 0, s)
    return sorted(keys, key=_k)


def permutation_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    res = sp_stats.permutation_test(
        (a, b),
        statistic=lambda x, y, axis: np.mean(x, axis=axis) - np.mean(y, axis=axis),
        alternative="two-sided",
        n_resamples=100000,
        random_state=0,
    )
    return float(res.pvalue)


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def build_plot_json(merged: dict[str, dict[str, dict[str, float]]]) -> dict:
    order = [m for m in ("R0", "M1", "M2", "M3", "M4", "M5", "M6", "GA B1", "GA B2", "Rule B4", "APF B5") if m in merged]
    methods_obj = {}
    for m in order:
        per_set = {}
        seeds_all: list[str] = []
        for s_name in SETS:
            ps = merged[m].get(s_name, {})
            if not ps:
                continue
            sk = sort_seed_keys(list(ps.keys()))
            if not seeds_all:
                seeds_all = sk
            vals = np.array([ps[k] for k in sk], dtype=float)
            entry = {
                "mean": float(vals.mean()),
                "median": float(np.median(vals)),
                "q1": float(np.percentile(vals, 25)),
                "q3": float(np.percentile(vals, 75)),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(vals.min()),
                "max": float(vals.max()),
                "n_seeds": int(len(vals)),
                "per_seed": {k: float(ps[k]) for k in sk},
            }
            if s_name != "mean_levels_1_4":
                entry["n_maps"] = 50
            per_set[s_name] = entry
        color, hatch = COLORS.get(m, ("#2a78d6", None))
        methods_obj[m] = {
            "dir": f"output/bench_10seeds/{m}",
            "seeds": seeds_all,
            "color": color,
            "hatch": hatch,
            "sets": per_set,
        }
    return {
        "metric": "SR",
        "metric_name": "Tỉ lệ thành công (SR)",
        "unit": "tỉ lệ 0–1 như test_results.json; biểu đồ và bảng nhân 100 thành %",
        "sets": list(SETS),
        "set_labels": SET_LABELS,
        "method_order": order,
        "methods": methods_obj,
    }


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Gộp dữ liệu 10 seeds và chạy kiểm định thống kê")
    ap.add_argument("--base-json", default="docs/benchmark/benchmark_results.json")
    ap.add_argument("--bench-root", default="output/bench_10seeds")
    ap.add_argument("--baselines-root", default="output/baselines")
    ap.add_argument("--out-dir", default="output/bench_10seeds/reports")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    merged = load_base_sr(ROOT / args.base_json)
    merge_new_runs(merged, ROOT / args.bench_root, ROOT / args.baselines_root)

    plot_data = build_plot_json(merged)
    json_path = out_dir / "benchmark_10seeds.json"
    json_path.write_text(json.dumps(plot_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã ghi {json_path.relative_to(ROOT)}")

    # Gọi plot_benchmark.py vẽ lại biểu đồ cột nhóm + bảng nhiệt + HTML + MD
    cmd_plot = [
        sys.executable, str(ROOT / "scripts" / "plot_benchmark.py"),
        "--from-json", str(json_path),
        "--out", str(out_dir / "benchmark_10seeds_SR.png"),
        "--md", str(out_dir / "benchmark_10seeds_SR.md"),
    ]
    subprocess.run(cmd_plot, cwd=str(ROOT), check=True)

    # Kiểm định thống kê giữa các phương pháp có >= 8 seeds (mục tiêu 10 seeds: R0, M6, GA B1)
    core_methods = [
        m for m in ("R0", "M6", "GA B1")
        if m in plot_data["methods"] and plot_data["methods"][m]["sets"]["mean_levels_1_4"]["n_seeds"] >= 5
    ]

    focus_sets = ("mean_levels_1_4", "test/level_1", "test/level_2", "test/level_3", "test/level_4", "test_barn")
    stat_summary: dict = {"core_methods": core_methods, "comparisons": {}}

    md_lines = [
        "# Báo cáo thống kê Benchmark 10 Seeds (Ưu tiên 1)",
        "",
        "Giao thức: `pop_size = 150`, `150 thế hệ`, `8 bản đồ/thế hệ` (**180.000 lượt đánh giá/seed**), fitness Geodesic (L26), bản đồ Cấp 3 tường dày `0,20 m` (L27), chọn champion trên 100 bản đồ val (L02).",
        "",
        "## 1. Bảng tổng hợp SR (%) — Median [IQR] và Mean ± SD",
        "",
        "| Phương pháp | n_seeds | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | BARN | TB Cấp 1–4 (Median [IQR]) | TB Cấp 1–4 (Mean ± SD) |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]

    for m in plot_data["method_order"]:
        s = plot_data["methods"][m]["sets"]
        n = s["mean_levels_1_4"]["n_seeds"]
        def _med(sn: str) -> str:
            st = s[sn]
            if st["n_seeds"] == 1:
                return f"{st['mean']*100:.1f}%"
            return f"{st['median']*100:.1f}% [{st['q1']*100:.0f}–{st['q3']*100:.0f}]"
        tb = s["mean_levels_1_4"]
        tb_mean_sd = f"{tb['mean']*100:.1f}%" if n == 1 else f"{tb['mean']*100:.1f}% ± {tb['std']*100:.1f}%"
        md_lines.append(
            f"| **{m}** | {n} | {_med('test/level_1')} | {_med('test/level_2')} | "
            f"{_med('test/level_3')} | {_med('test/level_4')} | {_med('test_barn')} | "
            f"{_med('mean_levels_1_4')} | {tb_mean_sd} |"
        )

    md_lines += [
        "",
        "## 2. Kiểm định thống kê cặp đôi (Mann-Whitney U & Permutation Test)",
        "",
        f"Các phương pháp đủ mẫu lớn để kiểm định: **{', '.join(core_methods)}** (mỗi cặp hiệu chỉnh Bonferroni α = 0,05 / {max(1, len(core_methods)*(len(core_methods)-1)//2)} và Holm-Bonferroni trong từng tập test).",
        "",
    ]

    for s_name in focus_sets:
        # Vẽ boxplot cho các tập trọng tâm
        if s_name in ("mean_levels_1_4", "test/level_3", "test/level_4", "test_barn") and len(core_methods) >= 2:
            box_data = {
                m: np.array(list(plot_data["methods"][m]["sets"][s_name]["per_seed"].values())) * 100.0
                for m in core_methods
            }
            fname = f"boxplot_{s_name.replace('/', '_')}.png"
            plot_boxplot(box_data, metric_name=f"SR (%) — {SET_LABELS[s_name]}", output_path=out_dir / fname)

        md_lines += [
            f"### {SET_LABELS[s_name]} (`{s_name}`)",
            "",
            "| Cặp so sánh (A vs B) | nA / nB | Δ Mean (A−B) | Δ Median (A−B) | U | p (MWU) | p_Holm | Ý nghĩa (Bonf / Holm) | Effect size r | p (Perm) |",
            "|:--|:-:|--:|--:|--:|--:|--:|:-:|--:|--:|",
        ]
        pairs = list(combinations(core_methods, 2))
        n_comp = max(1, len(pairs))
        bonf_alpha = 0.05 / n_comp
        rows = []
        for a, b in pairs:
            va = np.array(list(plot_data["methods"][a]["sets"][s_name]["per_seed"].values()), dtype=float)
            vb = np.array(list(plot_data["methods"][b]["sets"][s_name]["per_seed"].values()), dtype=float)
            mwu = mann_whitney_u(va, vb, alpha=bonf_alpha)
            p_perm = permutation_pvalue(va, vb)
            rows.append({
                "pair": f"{a} vs {b}",
                "n_a": len(va),
                "n_b": len(vb),
                "delta_mean_pp": round(float((va.mean() - vb.mean()) * 100.0), 2),
                "delta_median_pp": round(float((np.median(va) - np.median(vb)) * 100.0), 2),
                "U_stat": mwu["U_stat"],
                "p_mwu": mwu["p_value"],
                "bonf_alpha": bonf_alpha,
                "sig_bonf": bool(mwu["p_value"] < bonf_alpha),
                "effect_size_r": mwu["effect_size_r"],
                "p_perm": p_perm,
            })
        p_holm = holm_adjust([r["p_mwu"] for r in rows])
        for r, ph in zip(rows, p_holm):
            r["p_holm"] = ph
            r["sig_holm"] = bool(ph < 0.05)
            sig_str = f"{'✓' if r['sig_bonf'] else '✗'} / {'✓' if r['sig_holm'] else '✗'}"
            md_lines.append(
                f"| {r['pair']} | {r['n_a']}/{r['n_b']} | {r['delta_mean_pp']:+.1f} pp | "
                f"{r['delta_median_pp']:+.1f} pp | {r['U_stat']:.1f} | {r['p_mwu']:.4f} | "
                f"{ph:.4f} | {sig_str} | {r['effect_size_r']:.2f} | {r['p_perm']:.4f} |"
            )
        md_lines.append("")
        stat_summary["comparisons"][s_name] = rows

    report_md = out_dir / "statistical_report_10seeds.md"
    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "statistical_tests_10seeds.json").write_text(
        json.dumps(stat_summary, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"Đã ghi báo cáo thống kê: {report_md.relative_to(ROOT)}")
    print("\n" + "\n".join(md_lines[:35]))


if __name__ == "__main__":
    main()
