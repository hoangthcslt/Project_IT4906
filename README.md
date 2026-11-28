# 🤖 NEAT-Based Autonomous Robot Navigation

> **Học phần**: Tính toán tiến hóa (Evolutionary Computation) — IT4906  
> **Đề tài**: Điều hướng robot tự hành trong môi trường có vật cản bằng Neuroevolution (NEAT)  
> **Nhóm 3**: Nguyễn Đình Hoàng, Nguyễn Quốc Anh, Nguyễn Hoàng Duy, Lương Xuân Tú

---

## 📋 Mô tả dự án

Dự án sử dụng thuật toán **NEAT (NeuroEvolution of Augmenting Topologies)** để tiến hóa đồng thời cấu trúc mạng nơ-ron (topology) và trọng số (weights) cho bộ điều khiển robot vi sai 2 bánh, điều hướng tự động trong không gian 2D $10\text{ m} \times 10\text{ m}$ có vật cản tĩnh chỉ từ cảm biến LiDAR cục bộ 12 tia và hướng tương đối tới đích.

### Đặc điểm nổi bật
- **Tiến hóa cấu trúc tối giản (NEAT)** với `neat-python==2.0.0`, hỗ trợ cả Feedforward & Recurrent.
- **Geodesic Fitness Shaping (L26):** đo tiến độ theo khoảng cách đường đi thật (Dijkstra trên lưới 5 cm, lưu đệm `.npy`), kèm cờ `--progress euclid` để đối chứng bẫy đánh lừa.
- **Novelty Search lai ghép thích nghi (L03, L06–L09):** descriptor $2K$ chiều trên tập probe cố định, thang chuẩn hóa cố định, cửa sổ stagnation 5 thế hệ + chế độ Pure Novelty ($\lambda = 0$).
- **Curriculum Learning & Lịch học đều (L05, L10, L34):** trộn 50% cấp cũ chống quên, giới hạn thế hệ/cấp để chắc chắn lên Cấp 4, cùng lịch `UniformSchedule` dùng chung cho NEAT và GA.
- **Đánh giá song song & tái lập 100% (L13, L14):** `multiprocessing.Pool` (spawn trên Windows) + seed thống nhất.
- **Kiểm định thống kê 10 seeds:** Mann-Whitney U + Bonferroni + Holm-Bonferroni + Permutation Test + Boxplots.
- **Cảm biến hình quạt giải tích (`NEAT_LIDAR_MODE=sector`) & Robot thực tế TurtleBot3 Waffle Pi (`NEAT_ROBOT=waffle`):** 12 quạt đều (15-D) hoặc bố cục `e32` (32 quạt = 35-D), động học $(v, \omega)$ kẹp trần bánh OpenCR, LiDAR LDS-01 $3{,}5\text{ m}$, thêm chỉ số `TC` (Total Collisions) và tái hiện độc lập `lehman_maze/` (20 seeds).
- **Tăng tốc Batch CPU (NumPy) & CUDA GPU (CuPy) trùng từng bit (`--backend batch | gpu`):** nhanh hơn tới ~50× trên BARN với kernel `--fmad=false` (cần Python ≥ 3.12 cho tổng bù Neumaier trùng bit).
- **Kiểm thử độ bền Sim-to-Real & Failure Mode Analysis:** nhiễu 5% LiDAR + 2% trượt bánh (giữ >98% SR) và phân tích định lượng 3 dạng thất bại điển hình.

---

## 🏗️ Cấu trúc dự án

```
Project_IT4906/
├── configs/                        # Cấu hình NEAT (15-D gốc + *_n24/n32/n36 + neat_lehman_ref*.ini)
├── data/maps/                      # 1.602 bản đồ chuẩn (tường Cấp 3 dày 0.20 m + manifest.csv)
│   ├── train/ val/ test/           #   1.300 bản đồ tự sinh (4 cấp độ khó)
│   ├── barn_all/ test_barn/        #   300 bản đồ BARN (50 bản đồ zero-shot test)
│   └── test_lehman/                #   2 mê cung Lehman & Stanley
├── data/maps_barn/                 # Bộ học trực tiếp BARN (P1: 150 train / 50 val / 100 test)
├── demo/                           # Champion NEAT M6 dựng sẵn + config cho demo trực tiếp
├── lehman_maze/                    # Tái hiện độc lập thí nghiệm Lehman & Stanley 2011 (20 seeds)
├── src/
│   ├── console.py                  # Đảm bảo stdout UTF-8 trên Windows
│   ├── visual_report.py            # Xuất ảnh bảng, biểu đồ và trang HTML báo cáo (SR/CR/TC/MTT)
│   ├── batch/                      # Tăng tốc theo lô NumPy (CPU) & CuPy (GPU), trùng từng bit
│   ├── env/                        # Môi trường Gymnasium 2D (robot gốc + TurtleBot3 Waffle Pi)
│   │   ├── kinematics.py           #   Động học vi sai 2 bánh + Waffle (v, ω) kẹp bánh OpenCR
│   │   ├── lidar.py                #   LiDAR tia điểm, sub-rays min-pooling & hình quạt giải tích (e32)
│   │   ├── collision.py            #   Va chạm point-to-segment
│   │   ├── geodesic.py             #   Trường khoảng cách đường đi thật Dijkstra + cache
│   │   ├── renderer.py             #   Pygame renderer (human + rgb_array)
│   │   └── robot_env.py            #   RobotNavEnv chuẩn Gymnasium (L20, L26, Waffle, noise)
│   ├── maps/                       # Sinh bản đồ, kiểm định A*, chỉ số độ khó, BARN/Lehman
│   ├── neat_engine/                # Engine tiến hóa NEAT
│   │   ├── evaluator.py            #   Fitness geodesic / euclid
│   │   ├── novelty.py              #   NoveltyArchive + AdaptiveHybridManager + LehmanArchive
│   │   ├── curriculum.py           #   CurriculumManager + UniformSchedule
│   │   ├── neat_fixes.py           #   unify_initial_hidden_keys, ValidationChampion
│   │   ├── parallel.py             #   ParallelEvaluator + make_evaluator (cpu / batch / gpu)
│   │   └── runner.py               #   NEATRunner (val champion, LNS, levels, val_key, backend)
│   ├── baselines/                  # B1/B2 (FixedMLP+GA), B3 (Random), B4 (Rule), B5 (APF)
│   └── experiments/                # evaluation.py, metrics.py, stats.py, run_ablation.py
├── scripts/
│   ├── demo.py                     # Demo trực quan tương tác trên Pygame
│   ├── train_neat.py               # Huấn luyện NEAT (cpu/batch/gpu, Geodesic, LNS, levels)
│   ├── evaluate.py                 # Chấm NEAT / GA / Rule / APF trên tập test + HTML/PNG (SR/TC/MTT)
│   ├── run_baselines.py            # Huấn luyện & chấm B1–B5 theo cùng giao thức NEAT
│   ├── make_sensor_configs.py      # Sinh configs/neat_*_n{N}.ini cho cảm biến N hướng
│   ├── summarize_results.py        # Gộp nhiều seed, Mann-Whitney U & Boxplot
│   ├── plot_benchmark.py           # Vẽ biểu đồ cột nhóm, bảng nhiệt PNG & HTML
│   ├── run_10seeds_batch.py        # Batch chạy bổ sung 10 seeds (hỗ trợ resume)
│   ├── analyze_10seeds.py          # Tổng hợp & kiểm định thống kê 10 seeds
│   ├── robustness_test.py          # Kiểm thử độ bền nhiễu Sim-to-Real (Decision #31)
│   ├── failure_analysis.py         # Phân tích 3 dạng thất bại điển hình
│   ├── sector_lidar_barn_test.py   # Đối chứng Sector Min-Pooling (12×7 tia) trên BARN
│   ├── visualize.py                # Replay 1 genome trên 1 bản đồ
│   └── download_public_data.py / pregenerate_maps.py / preprocess_data.py
├── tests/                          # test_fixes (20), test_reproducible, test_waffle (40), test_batch_backend (16)
├── docs/                           # Báo cáo hợp nhất, Slide HUST (.pptx), benchmark 10s & Waffle
├── reports/data/                   # Thống kê & 5 biểu đồ phân bố bộ dữ liệu bản đồ (1.602 map)
└── brainstorm/                     # 35 quyết định thiết kế ban đầu
```

---

## 🚀 Hướng dẫn cài đặt & chạy

### 1. Tạo môi trường ảo & cài đặt
```bash
python -m venv venv

# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Chạy kiểm thử tự động & Demo trực quan ngay
```bash
# Kiểm thử lỗi L01–L34, cảm biến hình quạt, Lehman, TC, nhiễu Sim-to-Real (20/20)
python tests/test_fixes.py
python tests/test_reproducible.py

# Kiểm thử tăng tốc Batch/GPU trùng từng bit & TurtleBot3 Waffle Pi (cần Python >= 3.12)
python tests/test_batch_backend.py --pool
python tests/test_waffle.py

# Demo trực quan champion NEAT M6 dựng sẵn
python scripts/demo.py
```

### 3. Huấn luyện với TurtleBot3 Waffle Pi & Backend Batch / GPU
```powershell
# PowerShell: Robot TurtleBot3 Waffle Pi + 12 quạt giải tích (15-D), học trực tiếp BARN (P1)
$env:NEAT_ROBOT = "waffle"; $env:NEAT_LIDAR_MODE = "sector"; $env:NEAT_LIDAR_N = "12"
python scripts/train_neat.py --config configs/neat_recurrent.ini --data-dir data/maps_barn --levels 1 `
    --generations 150 --no-novelty --no-curriculum --seed 0 --backend batch --workers 4 --output-dir output/waffle_c
python scripts/evaluate.py --run-dir output/waffle_c --data-dir data/maps_barn --sets test_barn,test_barn2,test_lehman --backend batch --workers 4
# Xóa biến môi trường sau khi chạy để trở về robot mặc định:
Remove-Item Env:NEAT_ROBOT, Env:NEAT_LIDAR_MODE, Env:NEAT_LIDAR_N, Env:NEAT_SECTOR_LAYOUT -ErrorAction SilentlyContinue
```

### 4. Huấn luyện & Đánh giá NEAT (Robot mặc định)
```bash
# Mô hình đầy đủ (M6): Recurrent + Hybrid Novelty + Curriculum (180.000 lượt)
python scripts/train_neat.py \
    --config configs/neat_recurrent.ini \
    --novelty --curriculum \
    --generations 150 --maps-per-eval 8 --seed 0 --workers 8

# Mốc chuẩn R0 (Recurrent + Geodesic + Học đều 4 cấp, không Novelty)
python scripts/train_neat.py \
    --config configs/neat_recurrent.ini \
    --no-novelty --no-curriculum \
    --generations 150 --maps-per-eval 8 --seed 0 --workers 8

# Đối chứng hàm fitness Euclid (--progress euclid)
python scripts/train_neat.py \
    --config configs/neat_recurrent.ini \
    --no-novelty --no-curriculum --progress euclid \
    --generations 150 --seed 0 --workers 8

# Chấm champion trên toàn bộ 6 tập test (252 bản đồ) + xuất bảng PNG/HTML
python scripts/evaluate.py --run-dir output/train --workers 8
```

### 5. Chạy Baselines (B1–B5), Ablation (M1–M6) & Thống kê 10 seeds
```bash
# Baselines học (GA B1, GA B2, Random B3) và không học (Rule B4, APF B5)
python scripts/run_baselines.py --baseline ga_b1 --seed 0 --generations 150 --workers 8
python scripts/run_baselines.py --baseline rule --workers 8
python scripts/run_baselines.py --baseline apf --workers 8

# Ablation Study M1–M6
python src/experiments/run_ablation.py --models M1,M4,M6 --seeds 3 --generations 150 --workers 8

# Chạy batch bổ sung 10 seeds (có resume) & xuất báo cáo kiểm định thống kê
python scripts/run_10seeds_batch.py --parallel-jobs 2 --workers-per-job 8
python scripts/analyze_10seeds.py

# Kiểm thử độ bền nhiễu Sim-to-Real (Decision #31) & Sector Min-Pooling LiDAR cho BARN
python scripts/robustness_test.py --workers 8 --trials 5
python scripts/sector_lidar_barn_test.py --workers 8 --subrays 7 --train-gens 50

# Huấn luyện / chấm trực tiếp với Sector Min-Pooling (12×7 = 84 tia, vẫn 15-D)
python scripts/train_neat.py --config configs/neat_recurrent.ini --no-novelty --no-curriculum --lidar-subrays 7 --generations 150 --workers 8
python scripts/evaluate.py --run-dir output/train --lidar-subrays 7 --lidar-noise 0.05 --wheel-slip 0.02
```

### 6. Tái tạo hoặc cập nhật báo cáo bộ bản đồ (tùy chọn)
Bộ **1.602 bản đồ** (đã cập nhật 325 bản đồ Cấp 3 tường dày `0,20 m`) đã có sẵn trong `data/maps/`. Nếu cần sinh lại Cấp 3 hoặc cập nhật báo cáo dữ liệu:
```bash
python scripts/pregenerate_maps.py --levels 3
python scripts/preprocess_data.py --from-existing
```

---

## 📊 Tóm tắt kết quả Benchmark 10 Seeds

Giao thức chuẩn: `150 cá thể × 150 thế hệ × 8 bản đồ = 180.000 lượt đánh giá/seed`, fitness Geodesic (L26), tường Cấp 3 dày `0,20 m` (L27), chọn champion trên 100 bản đồ validation (L02). Xem đầy đủ kiểm định Mann-Whitney U, Holm-Bonferroni, Permutation Test và biểu đồ tại [docs/benchmark/statistical_report_10seeds.md](docs/benchmark/statistical_report_10seeds.md) và [docs/benchmark/benchmark_10seeds_SR.html](docs/benchmark/benchmark_10seeds_SR.html).

| Phương pháp | $n$ | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | BARN | TB Cấp 1–4 (Median [IQR]) | TB Cấp 1–4 (Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** (NEAT, Uniform) | 10 | 98.0% | **75.0%** | 18.0% | 10.0% | **21.0%** | 50.5% [49–54] | 51.7% ± 6.8% |
| **M6** (NEAT Full) | 10 | 97.0% | 57.0% | 18.0% | 19.0% | 17.0% | 45.2% [44–49] | 47.8% ± 7.7% |
| **GA B1** (MLP 15-8-2) | 10 | 96.0% | 66.0% | **30.0%** | **45.0%** | 13.0% | **56.5%** [55–63] | **58.1% ± 6.6%** |
| **Rule B4** (Phản xạ) | 1 | 100.0% | 44.0% | 10.0% | 2.0% | 20.0% | 39.0% | 39.0% |
| **APF B5** (Trường thế) | 1 | 100.0% | 38.0% | 0.0% | 0.0% | 34.0% | 34.5% | 34.5% |

- **Trên phân phối trong miền (Cấp 4 & TB 1–4):** `GA B1` cao hơn có ý nghĩa thống kê so với `R0` ($p_{\text{Holm}} = 0{,}0044$ ở Cấp 4; $p_{\text{Holm}} = 0{,}0462$ ở TB 1–4) và `M6` ($p_{\text{Holm}} = 0{,}0194$ ở TB 1–4).
- **Trên tổng quát hóa Zero-Shot (BARN) & độ gọn mạng:** `R0` (NEAT) vượt `GA B1` **+8 điểm %** (21.0% vs 13.0%, $p_{\text{MWU}} = 0{,}0478$, $p_{\text{Perm}} = 0{,}0447$) với cấu trúc chỉ **~4 nút, 14.5 kết nối** (gọn hơn ~9 lần so với 146 tham số cố định của `GA B1`).

---

## 📐 Thông số kỹ thuật chính

| Thông số | Giá trị |
| :--- | :--- |
| Kích thước arena | $10\text{ m} \times 10\text{ m}$ |
| Bán kính robot / Khoảng cách trục bánh ($L$) | $0{,}25\text{ m}$ / $0{,}40\text{ m}$ |
| Vận tốc tối đa / Bước thời gian ($\Delta t$) | $0{,}50\text{ m/s}$ / $0{,}10\text{ s}$ |
| Số bước tối đa / episode | 500 (50 giây) |
| Cảm biến & Observation space | 12 tia LiDAR ($360^\circ$, tầm $3{,}0\text{ m}$) + 3 chiều mục tiêu = **15-D** |
| Action space | 2-D liên tục $[-1, 1]^2$ (vận tốc 2 bánh) |
| Quần thể / Ngân sách chuẩn | 150 cá thể × 150 thế hệ × 8 bản đồ = **180.000 lượt đánh giá** |

---

## 📚 Tài liệu trong dự án

- [docs/tien_xu_ly_du_lieu.md](docs/tien_xu_ly_du_lieu.md) — Quy trình tiền xử lý & kiểm định 1.602 bản đồ
- [docs/sua_loi_code.md](docs/sua_loi_code.md) & [docs/sua_cau_hinh_NEAT_GA.md](docs/sua_cau_hinh_NEAT_GA.md) — Chi tiết các lỗi L01–L34 và tinh chỉnh cấu hình
- [docs/benchmark_sau_sua_loi.md](docs/benchmark_sau_sua_loi.md) & [docs/benchmark/statistical_report_10seeds.md](docs/benchmark/statistical_report_10seeds.md) — Kết quả benchmark đợt 5 & mở rộng 10 seeds
- [docs/benchmark_waffle.md](docs/benchmark_waffle.md) & [lehman_maze/README.md](lehman_maze/README.md) — Kết quả benchmark TurtleBot3 Waffle Pi (P1/P2) & tái hiện mê cung Lehman–Stanley (20 seeds)
- [docs/bao_cao_chung_nhom3.md](docs/bao_cao_chung_nhom3.md) & [docs/Slide_BaoCao_TienDo_Nhom3_HUST.pptx](docs/Slide_BaoCao_TienDo_Nhom3_HUST.pptx) — Báo cáo kỹ thuật chi tiết & Slide báo cáo tiến độ rút gọn Nhóm 3 (template HUST, 12 slide chính + 3 phụ lục kèm Speaker Notes)
- [docs/Slide_NEAT_Waffle_CapNhat_Nhom3.pptx](docs/Slide_NEAT_Waffle_CapNhat_Nhom3.pptx) — Bản tinh chỉnh từ slide đầu kỳ theo nhánh **TurtleBot3 Waffle Pi** (16 slide chuẩn HUST: 12 chùm tia quạt, lệnh $(v_c, \omega_c)$, $K=8$, công thức `neat-python 2.0.0`, Geodesic Fitness, tách riêng P1 BARN / P2 Cấp 1–4 & trang Benchmark Waffle APF/GA/NEAT)
- [docs/bao_cao_tong_hop_va_bao_ve.md](docs/bao_cao_tong_hop_va_bao_ve.md) — Báo cáo tổng hợp, Failure Analysis 3 ca lỗi, dàn ý 14 Slide + 5 Backup Slides & 8 Q&A bảo vệ
- [docs/huong_dan_demo_vscode.md](docs/huong_dan_demo_vscode.md) — Hướng dẫn chạy demo trực quan trong VS Code

## 📄 Giấy phép

Dự án phục vụ mục đích học tập tại Đại học Bách khoa Hà Nội.
