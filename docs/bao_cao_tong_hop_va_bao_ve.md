# Tài liệu Báo cáo Tổng hợp, Dàn ý Slide & Kịch bản Bảo vệ

> **Học phần:** Tính toán tiến hóa — IT4906 (Đại học Bách khoa Hà Nội)  
> **Đề tài:** Điều hướng robot tự hành trong môi trường có vật cản bằng Neuroevolution (NEAT)  
> **Nhóm 3:** Nguyễn Đình Hoàng (MSSV: 20235086) & thành viên nhóm  
> **Dữ liệu nguồn:** Toàn bộ số liệu trong tài liệu này được trích xuất trực tiếp từ kết quả thực nghiệm thật của repo (bộ 1.602 bản đồ đã kiểm định A\*, Benchmark 10 seeds `docs/benchmark/statistical_report_10seeds.md`, đối chứng L26 `output/compare_l26/`, Failure Analysis `docs/benchmark/failure_analysis_summary.json`, Robustness Test `docs/benchmark/robustness_report.md`, và Sector LiDAR `docs/benchmark/sector_lidar_report.md`).

---

## PHẦN A — NỘI DUNG BÁO CÁO KHOA HỌC (CÂU CHUYỆN TỪ SỐ LIỆU THẬT)

### 1. Đặt vấn đề & Phạm vi thiết kế
- **Bài toán:** Điều khiển robot vi sai 2 bánh ($r = 0{,}25\text{ m}$, $L = 0{,}40\text{ m}$, $v_{\max} = 0{,}50\text{ m/s}$, $\Delta t = 0{,}1\text{ s}$, ngân sách $T_{\max} = 500$ bước = $50\text{ s}$) di chuyển tự động từ điểm xuất phát $S$ tới đích $G$ trong đấu trường $10\text{ m} \times 10\text{ m}$ chứa vật cản tĩnh, **chỉ dùng cảm biến cục bộ** (12 tia LiDAR $360^\circ$ tầm $3\text{ m}$ + khoảng cách chuẩn hóa $\rho$ + $(\sin\varphi, \cos\varphi)$ hướng tới đích = **15 đầu vào liên tục**; không sử dụng bản đồ toàn cục hay SLAM khi vận hành).
- **Lý do chọn mô phỏng 2D Vectorized:** Một đợt đánh giá nghiêm ngặt đòi hỏi hàng triệu lượt mô phỏng (riêng benchmark 10 seeds cho 3 phương pháp tốn $30 \times 180.000 = 5{,}4$ triệu lượt + đánh giá validation/test). Ray-casting vector hóa trên NumPy đạt $>20.000\text{ FPS}$ trên CPU, cho phép chạy toàn bộ 10 seeds trong vài giờ thay vì hàng tháng trên mô phỏng 3D Gazebo, đồng thời giữ tính kế thừa trực tiếp từ chuẩn mê cung của Lehman & Stanley (2011) và kiểm thử chuyển miền bằng bộ dữ liệu thực tế BARN (ĐH Texas Austin).

### 2. Bộ dữ liệu chuẩn hóa & Kiểm định chất lượng (1.602 bản đồ)
- **1.300 bản đồ tự sinh** chia đều 4 cấp độ khó (Train: 1.000, Val: 100, Test: 200), lọc kép bằng A\* phình vật cản ($r_{\text{inf}} = 0{,}30\text{ m}$) và độ quanh co làm mượt $\tau$:
  - Cấp 1 (*Empty*): $\tau \approx 1{,}00$
  - Cấp 2 (*Sparse*): 5–8 vật cản chữ nhật/bát giác, $\tau \in [1{,}05;\, 1{,}25]$
  - Cấp 3 (*Corridors*): hành lang tường zig-zag **dày $0{,}20\text{ m}$ nối liền tường biên** (đã khắc phục lỗi L27 tường bề dày 0 gây mù LiDAR), $\tau \in (1{,}25;\, 1{,}60]$
  - Cấp 4 (*U-Traps*): 1–2 bẫy chữ U hướng chặn trực tiếp trục $S \to G$ ($Depth/Width \ge 1$) + 3 vật cản rải rác, $\tau > 1{,}60$ (100% bẫy robot tham lam, độ sâu bẫy trung vị $2{,}59\text{ m}$).
- **300 bản đồ BARN** (chọn đều 50 bản đồ `test_barn` trải từ dễ tới khó để đánh giá tổng quát hóa Zero-Shot, giữ nguyên tỉ lệ $1:1$ vì robot Jackal cỡ ngang robot nhóm) + **2 mê cung Lehman & Stanley**.
- **Kết quả kiểm định (`scripts/preprocess_data.py --from-existing`):** **1.602/1.602 bản đồ** đi lọt khi mô phỏng bám đường A\* trong `RobotNavEnv`, **0 cờ lỗi**, **0 trùng lặp** giữa Train/Val/Test.

### 3. Phương pháp & Quá trình hoàn thiện hệ thống (Sửa lỗi L01–L34)
Quá trình kiểm thử thực nghiệm sớm trên pipeline gốc phát hiện nhiều lỗi kỹ thuật nghiêm trọng làm `NEAT gốc` chỉ đạt **1%** ở Cấp 4. Nhóm đã kiểm định hệ thống bằng 16 unit test (`tests/test_fixes.py`) và test tái lập đa luồng (`tests/test_reproducible.py`), giải quyết triệt để các nhóm lỗi cốt lõi:
1. **Dừng sớm & cấu hình tiến hóa (L01, L29–L32):** Tắt `no_fitness_termination`, tinh chỉnh đột biến cấu trúc (`conn_add=0.5`, `node_add=0.1`) và bước trọng số (`power=0.1`, `replace=0.01`), thống nhất hàm kích hoạt `tanh(2.5z)` giữa NEAT và GA (L24).
2. **Chọn Champion khách quan (L02):** Thay vì chọn theo điểm huấn luyện/hybrid nhiễu trên 4–8 map, định kỳ mỗi 10 thế hệ đánh giá top-5 cá thể có fitness **thô** cao nhất trên toàn bộ **100 bản đồ validation** (25/cấp) để chọn `champion_genome.pkl`.
3. **Geodesic Fitness Shaping (L26):** Thay khoảng cách chim bay (Euclid) bằng trường khoảng cách đường đi thật (Dijkstra 8 hướng trên lưới 5 cm, lưu đệm `.npy` theo hash hình học tại `output/geo_cache/`), kết hợp thưởng đích ($+10$), thưởng thời gian ($+5$), phạt va chạm ($-2$), phạt quay tại chỗ ($-1$), offset ($+3$), tối đa 28 điểm. Khi test, robot hoàn toàn không dùng trường geodesic.
4. **Sửa logic Novelty Search & Curriculum (L03, L05–L10, L34):** Nối descriptor thành vector $2K$ chiều chuẩn hóa trên 4 bản đồ probe cố định để Archive so sánh được giữa các thế hệ; dùng thang cố định thay Min-Max theo thế hệ; đo stagnation bằng cửa sổ trung bình 5 thế hệ; tách rạch ròi Pure Novelty (`M4`: $\lambda = 0$); bổ sung trộn 50% bản đồ cấp thấp chống quên (L10), giới hạn tối đa `generations/5` thế hệ/cấp để mọi lượt chắc chắn học tới Cấp 4 (L34), và lịch học đều `UniformSchedule` (8 map = 2 map/cấp) làm chuẩn chung cho NEAT & GA.
5. **Tách bạch va chạm & đích (L20), song song hóa & tái lập (L13–L14):** Không đếm trùng lượt vừa chạm đích vừa chạm tường; dùng `ParallelEvaluator` (spawn pool) + seed cố định cho kết quả khớp tuyệt đối giữa 1 và 4 workers.

### 4. Kết quả Thực nghiệm 1 — Đối chứng Euclid vs Geodesic (L26)
Cùng `seed = 0`, NEAT hồi quy, lịch học đều 4 cấp, ngân sách **60.000 lượt đánh giá** (50 thế hệ × 150 cá thể × 8 bản đồ), chấm trên 252 bản đồ test:

| Cấu hình (60k evals, `seed=0`) | Cấp 1 (SR / SPL) | Cấp 2 | Cấp 3 (SR / SPL) | **Cấp 4 U-Traps (SR / CR)** | BARN | **TB Cấp 1–4 (SR / CR)** | Thời gian | Mạng (node/conn) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R0_euclid`** (Euclid, không Novelty) | 100% / 0.64 | 50% | 16% / 0.11 | **0%** / 86% | 12% | 41.5% / 42% | 321 s | 4 / 11 |
| **`M5_euclid`** (Euclid + Hybrid Novelty) | 98% / 0.63 | 50% | 6% / 0.04 | **4%** / 96% | 8% | 39.5% / 57% | 420 s | 3 / 14 |
| **`R0_geodesic`** (Geodesic, L26) | **100% / 0.94** | 42% | **20% / 0.18** | **18%** / **56%** | 12% | **45.0% / 34%** | 329 s | **2 / 9** |

- **Ý nghĩa:** Thí nghiệm khẳng định trực tiếp hiện tượng **bẫy đánh lừa (deceptive landscape)**: tiến độ Euclid khiến `R0_euclid` thất bại hoàn toàn **0/50 ở Cấp 4** (86% đâm tường); Hybrid Novelty (`M5_euclid`) bắt đầu thoát được bẫy (`4%`); còn **Geodesic Shaping (`R0_geodesic`)** nâng Cấp 4 lên **18%**, giảm CR từ 86% → 56% và nâng SPL Cấp 1 từ 0.64 → 0.94 với chi phí thời gian gần như không đổi nhờ cache.

### 5. Kết quả Thực nghiệm 2 — Benchmark 10 Seeds & Kiểm định Thống kê
Giao thức chuẩn: `150 cá thể × 150 thế hệ × 8 bản đồ = 180.000 lượt đánh giá/seed`, fitness Geodesic, Cấp 3 tường dày `0,20 m`, mở rộng lên **$n = 10$ seeds độc lập** cho 3 phương pháp cốt lõi (`R0`, `M6`, `GA B1`), kết hợp toàn bộ nhánh Ablation (`M1–M5`, 3 seeds), `GA B2` (1 seed) và 2 baseline không học (`Rule B4`, `APF B5`).

#### Bảng 5.1: Tỉ lệ thành công SR (%) — Median [IQR] và Mean ± SD
| Phương pháp | $n$ | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | BARN | TB Cấp 1–4 (Median [IQR]) | TB Cấp 1–4 (Mean ± SD) | Kích thước mạng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **R0** (NEAT, Uniform) | **10** | 98.0% [96–98] | **75.0%** [66–78] | 18.0% [13–30] | 10.0% [5–20] | **21.0%** [15–28] | 50.5% [49–54] | 51.7% ± 6.8% | ~4 nút, 14.5 kết nối |
| **M6** (NEAT Full) | **10** | 97.0% [90–100] | 57.0% [50–68] | 18.0% [14–26] | 19.0% [8–36] | 17.0% [12–20] | 45.2% [44–49] | 47.8% ± 7.7% | ~8 nút, 16.0 kết nối |
| **GA B1** (MLP 15-8-2) | **10** | 96.0% [89–100] | 66.0% [58–70] | **30.0%** [20–36] | **45.0%** [36–52] | 13.0% [8–16] | **56.5%** [55–63] | **58.1% ± 6.6%** | 146 tham số cố định |
| M1 (FF, Uniform) | 3 | 94.0% | 58.0% | 28.0% | 38.0% | 16.0% | 54.0% [50–60] | 54.8% ± 9.8% | Tiến hóa |
| M2 (Rec, Dist, Curr) | 3 | 96.0% | 54.0% | 24.0% | 30.0% | 14.0% | 46.5% [45–50] | 47.3% ± 4.8% | Tiến hóa |
| M3 (FF, HybNov, Curr) | 3 | 94.0% | 52.0% | 32.0% | 32.0% | 20.0% | 50.5% [48–53] | 50.7% ± 4.3% | Tiến hóa |
| M4 (Rec, PureNov, Curr) | 3 | 86.0% | 38.0% | 10.0% | 0.0% | 6.0% | 36.0% [33–36] | 34.2% ± 3.2% | Tiến hóa |
| M5 (Rec, HybNov, Unif) | 3 | 96.0% | 76.0% | 34.0% | 22.0% | 32.0% | 49.5% [48–59] | 55.2% ± 11.6% | Tiến hóa |
| GA B2 (MLP 15-16-8-2) | 1 | 100.0% | 70.0% | 26.0% | 46.0% | 14.0% | 60.5% | 60.5% | 410 tham số cố định |
| **Rule B4** (Phản xạ) | 1 | 100.0% | 44.0% | 10.0% | 2.0% | 20.0% | 39.0% | 39.0% | Không học |
| **APF B5** (Trường thế) | 1 | 100.0% | 38.0% | 0.0% | 0.0% | 34.0% | 34.5% | 34.5% | Không học |

#### Bảng 5.2: Kiểm định thống kê cặp đôi ($n = 10$ vs $10$)
| Tập test | Cặp so sánh | $\Delta$ Mean | $\Delta$ Median | $p$ (MWU) | $p_{\text{Holm}}$ | $p$ (Perm) | Effect size $r$ | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **TB Cấp 1–4** | `M6` vs `GA B1` | −10.3 pp | −11.2 pp | **0.0065** | **0.0194** | **0.0059** | **0.61** | `GA B1` > `M6` (Bonf & Holm) |
| **TB Cấp 1–4** | `R0` vs `GA B1` | −6.4 pp | −6.0 pp | **0.0231** | **0.0462** | **0.0490** | **0.51** | `GA B1` > `R0` (Holm & Perm) |
| **TB Cấp 1–4** | `R0` vs `M6` | +3.9 pp | +5.2 pp | 0.0885 | 0.0885 | 0.2556 | 0.38 | Không khác biệt có ý nghĩa |
| **Cấp 4 (U-Traps)** | `R0` vs `GA B1` | −29.0 pp | −35.0 pp | **0.0015** | **0.0044** | **0.0004** | **0.71** | `GA B1` > `R0` (rất mạnh) |
| **Cấp 4 (U-Traps)** | `M6` vs `GA B1` | −22.4 pp | −26.0 pp | **0.0185** | **0.0371** | **0.0073** | **0.53** | `GA B1` > `M6` (Holm & Perm) |
| **Cấp 2 (Sparse)** | `R0` vs `M6` | +13.6 pp | +18.0 pp | **0.0277** | 0.0830 | **0.0235** | 0.49 | `R0` > `M6` (MWU & Perm) |
| **BARN (Zero-Shot)** | `R0` vs `GA B1` | **+7.6 pp** | **+8.0 pp** | **0.0478** | 0.1435 | **0.0447** | **0.44** | **`R0` > `GA B1` (MWU & Perm)** |

#### Phân tích 3 kết luận cốt lõi
1. **Đánh đổi In-Distribution vs Zero-Shot Generalization & Parsimony:** Khi hàm fitness đã được Geodesic Shaping làm mượt, `GA B1` tối ưu trọng số rất hiệu quả trên cấu trúc cố định 146 tham số ở Cấp 4 (**45.0%** vs 10.0% của `R0`, $p_{\text{Holm}} = 0.0044$). Tuy nhiên khi chuyển sang môi trường hoàn toàn mới **BARN**, `GA B1` sụt xuống **13.0%** trong khi **`R0` (NEAT) đạt 21.0% (+8 pp, $p_{\text{Perm}} = 0.0447$)** với kích thước mạng **nhỏ hơn ~9 lần** (~4 nút, 14.5 kết nối so với 146 tham số), khẳng định khả năng chống quá khớp (Occam's Razor) và tính phù hợp phần cứng nhúng của NEAT.
2. **Vai trò thực sự của Hybrid Novelty & Curriculum dưới Geodesic Fitness:** `M4` (Pure Novelty, $\lambda=0$) yếu nhất (**34.2%**, Cấp 4: 1.3%) vì bỏ hoàn toàn mục tiêu. `M6` nâng trung vị Cấp 4 gần gấp đôi `R0` (**19.0% vs 10.0%**, riêng `M6 seed_7` đạt TB 65.0%, Cấp 4: 54%), nhưng lịch Curriculum cứng 30 thế hệ/cấp làm giảm SR ở Cấp 2 (**57.0% vs 75.0%**, $p_{\text{Perm}} = 0.0235$).
3. **Vượt xa điều khiển cổ điển:** Cả 3 thuật toán tiến hóa đều vượt xa `Rule B4` (39.0%, Cấp 4: 2%) và `APF B5` (34.5%, kẹt 100% ở Cấp 3–4 với SR = 0%).

### 6. Phân tích thất bại (Failure Mode Analysis — Decision #30)

![Phân tích 3 dạng thất bại điển hình](benchmark/failure_analysis_3_cases.png)

Thống kê chi tiết trên 250 bản đồ test của champion `demo/champion_genome.pkl` (`M6 seed_1`, 13 nút ẩn, 19 kết nối bật):

| Tập test ($n=50$) | Tới đích (SR) | Va chạm (CR) | Hết giờ (Timeout) | Độ sâu bẫy trung vị (Đạt / Hỏng) | Khe hẹp trung vị (Đạt / Hỏng) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cấp 1 (Empty) | 44 (88%) | 0 (0%) | 6 (12%) | 0.00 / 0.00 m | 1.025 / 0.500 m |
| Cấp 2 (Sparse) | 33 (66%) | 4 (8%) | 13 (26%) | 0.016 / 0.002 m | 0.675 / 0.637 m |
| **Cấp 3 (Corridors)** | 14 (28%) | **5 (10%)** | **31 (62%)** | **0.711 / 1.618 m** | 0.627 / 0.669 m |
| **Cấp 4 (U-Traps)** | 22 (44%) | **5 (10%)** | **23 (46%)** | 2.571 / 2.631 m | 0.683 / 0.625 m |
| **BARN (Zero-Shot)** | 17 (34%) | **26 (52%)** | 7 (14%) | 0.00 / 0.00 m | **0.525 / 0.395 m** |

Ba nguyên nhân gốc rễ thể hiện rõ trên hình minh họa:
1. **Ca 1 — Điểm mù LiDAR $30^\circ$ trên BARN (`barn_133`, VA CHẠM bước 187):** Với 12 tia điểm, khe hở giữa 2 tia tại khoảng cách $d = 1\text{ m}$ là $0{,}52\text{ m}$ (và $0{,}26\text{ m}$ tại $d = 0{,}5\text{ m}$), lớn hơn trụ BARN $0{,}15\text{ m}$. Số liệu chứng minh các ca hỏng trên BARN có khe hẹp trung vị chỉ **$0{,}395\text{ m}$** so với **$0{,}525\text{ m}$** của các ca thành công → **52% thất bại là do va chạm**.
2. **Ca 2 — Hết giờ kẹt hành lang Cấp 3 (`lvl3_seed_200033`, HẾT GIỜ 500 bước, $\tau = 1{,}44$, sâu bẫy $3{,}10\text{ m}$):** Robot né tường tốt (CR chỉ 10%), nhưng thiếu bản đồ toàn cục nên đi vòng xa tốn nhiều thời gian, hết 500 bước khi chỉ còn cách đích $1{,}35\text{ m}$. Các ca hỏng ở Cấp 3 có độ sâu bẫy trung vị **$1{,}618\text{ m}$**, cao gấp **2,2 lần** các ca đạt ($0{,}711\text{ m}$).
3. **Ca 3 — Dao động lặp trong bẫy chữ U sâu Cấp 4 (`lvl4_seed_200005`, HẾT GIỜ 500 bước, sâu bẫy $3{,}23\text{ m}$):** Robot không đâm tường (CR 10%) nhưng bộ nhớ hồi quy nhỏ không duy trì đủ lâu trạng thái "bám tường vòng ngoài", dẫn tới dao động ra–vào miệng bẫy chữ U 3 lần liên tiếp cho tới hết 500 bước.

### 7. Kết quả Thực nghiệm 3 — Độ bền Sim-to-Real (Decision #31) & Sector Min-Pooling LiDAR

#### 7.1. Kiểm thử Độ bền nhiễu (5% LiDAR + 2% trượt bánh, 5 lần lặp trên 250 bản đồ)
Xem chi tiết tại [benchmark/robustness_report.md](benchmark/robustness_report.md) và [benchmark/robustness_chart.png](benchmark/robustness_chart.png):

| Bộ điều khiển | Clean (0%/0%) | Mild (2.5%/1%) | **Decision #31 (5%/2%)** | Harsh (10%/5%) | Độ giữ hiệu năng (5%/2%) | BARN (Clean → 5%/2%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NEAT M6 (demo)** | 56.0% | 56.5% | **55.0%** | 48.2% | **98.2%** | 36.0% → **42.8%** |
| **NEAT M6 (seed 7)** | 65.0% | 64.8% | **63.9%** | 64.6% | **98.3%** | 16.0% → 16.8% |
| **NEAT R0 (seed 7)** | 54.0% | 55.3% | **55.4%** | 55.2% | **102.6%** | 34.0% → 30.4% |
| **GA B1 (seed 9)** | 69.5% | 69.4% | **70.1%** | 66.4% | **100.9%** | 26.0% → **34.4%** |
| **Rule B4** | 39.0% | 40.5% | **40.8%** | 40.1% | **104.6%** | 20.0% → 22.4% |

- **Nhận xét:** Các bộ điều khiển NEAT & GA giữ **>98% hiệu năng** ở ngưỡng nhiễu chuẩn Sim-to-Real (5% LiDAR + 2% trượt bánh); thậm chí nhiễu nhẹ còn giúp phá thế dao động cục bộ trên BARN (`NEAT M6 demo` tăng từ 36% → 42.8%).

#### 7.2. Cải tiến cảm biến Sector Min-Pooling LiDAR (12 vùng × 7 tia = 84 tia, vẫn giữ 15-D)
Xem chi tiết tại [benchmark/sector_lidar_report.md](benchmark/sector_lidar_report.md) và [benchmark/sector_lidar_barn_chart.png](benchmark/sector_lidar_barn_chart.png):
- **Zero-Shot (chuyển từ 12 tia điểm sang 84 tia Sector Min-Pooling, không train lại):**
  - Mọi bộ điều khiển đều giảm mạnh va chạm trên BARN: **`NEAT M6 (demo)` giảm CR từ `52% → 4%`** (−48 pp); **`NEAT R0 (seed 7)` vọt BARN SR từ `34% → 52%` (+18 pp)** và **TB Cấp 1–4 từ `54.0% → 67.0%` (+13 pp)**!
- **Huấn luyện trực tiếp với `--lidar-subrays 7` (`R0 Geodesic`, `seed=0`):**
  - **50 thế hệ (60.000 lượt):** **BARN SR tăng gần gấp 3 lần (`12% → 34%`, +22 pp)** và **BARN CR giảm mạnh (`76% → 54%`, −22 pp)**, nhưng ở 50 thế hệ Cấp 4 chưa kịp hội tụ (`0%`).
  - **150 thế hệ đủ chuẩn (180.000 lượt, `R0 Sector 12×7`, `seed=0`):** Thắng **`R0 Point 12 tia (seed=0)`** trên **tất cả các tập test**: Cấp 1 `98% → 100%`, Cấp 2 `54% → 60%`, Cấp 3 `18% → 22%`, **Cấp 4 `32% → 40%` (+8 pp)**, BARN `16% → 18%` (CR chỉ **36%**), nâng **TB Cấp 1–4 từ `50.5% → 55.5%` (+5.0 pp)** (vượt TB 10 seeds của `R0 Point` là `51.7%`) với **tỉ lệ va chạm trung bình Cấp 1–4 chỉ 5.0%** và cấu trúc mạng vẫn siêu gọn (**5 nút, 14 kết nối bật**). Phần thất bại còn lại chuyển sang hết giờ (`timeout` BARN `46%`, L3 `72%`, L4 `52%`) do robot đi thận trọng hơn khi không còn điểm mù.

---

## PHẦN B — DÀN Ý 14 SLIDE CHÍNH + 5 SLIDE BACKUP Q&A

### 14 Slide chính (thời lượng trình bày ~12–15 phút)

| Slide | Tiêu đề | Nội dung trọng tâm (tối đa 3–4 gạch đầu dòng) | Hình / Bảng chèn sẵn trong repo |
| :---: | :--- | :--- | :--- |
| **1** | **Trang bìa** | Tên đề tài, học phần IT4906, thành viên Nhóm 3, giảng viên hướng dẫn. | *(Khung nền sạch)* |
| **2** | **Đặt vấn đề & Thách thức** | Robot phản xạ không bản đồ trong môi trường nhiều vật cản; bài toán cực trị địa phương (bẫy chữ U); mục tiêu tiến hóa đồng thời cấu trúc + trọng số bằng NEAT. | Hình minh họa bẫy chữ U |
| **3** | **Phạm vi 2D Vectorized & Định vị NEAT** | Vì sao chọn 2D Vectorized ($>20.000$ FPS cho $>5$ triệu lượt đánh giá vs 3D Gazebo mất hàng tháng); so sánh NEAT (mạng siêu gọn cho chip nhúng) vs Deep RL. | Bảng NEAT vs Deep RL (`brainstorm/05_defense/scope_negotiation.md`) |
| **4** | **Mô hình Robot & Không gian Quan sát/Hành động** | Động học vi sai 2 bánh ($r=0{,}25\text{ m}, L=0{,}4\text{ m}, v_{\max}=0{,}5\text{ m/s}$); Observation 15-D (12 LiDAR proximity + $\rho, \sin\varphi, \cos\varphi$); Action 2-D $[o_L, o_R] \in [-1, 1]^2$. | Sơ đồ 12 tia LiDAR & góc $\varphi$ |
| **5** | **Bộ dữ liệu 1.602 Bản đồ & Kiểm định A\*** | 1.300 bản đồ tự sinh 4 cấp (tường Cấp 3 dày $0{,}20\text{ m}$) + 300 BARN (50 Zero-Shot test) + 2 Lehman; 1.602/1.602 đi lọt A\*, 0 trùng lặp. | `reports/data/figures/01_ban_do_tu_sinh_theo_cap.png` & `04_phan_bo_chi_so.png` |
| **6** | **Kiến trúc Hệ thống NEAT + Novelty + Curriculum** | Sơ đồ pipeline: `NEATRunner` ↔ `ParallelEvaluator` ↔ `GeodesicField` ↔ `NoveltyArchive` (probe maps, cửa sổ $\lambda$) ↔ `CurriculumManager` (trộn 50% cấp cũ, giới hạn gen/cấp) ↔ `ValidationChampion` (100 map val). | Sơ đồ khối kiến trúc |
| **7** | **Phát hiện & Khắc phục lỗi kỹ thuật (L01–L34)** | Bài học thực tế khi triển khai: 4 lỗi chí mạng từng kéo NEAT Cấp 4 xuống 1% (dừng sớm L01, chọn winner theo hybrid L02, tường Cấp 3 bề dày 0 L27, lệch hệ số `tanh(2.5z)` L24); 14/14 unit tests & tái lập đa luồng 100%. | Bảng trước–sau sửa lỗi (`NEAT gốc 1% → NEAT sửa 37%`) |
| **8** | **Thực nghiệm 1 — Đối chứng Euclid vs Geodesic (L26)** | Cùng 60.000 lượt (`seed=0`): `R0_euclid` 0% ở Cấp 4 (CR 86%) vs `M5_euclid` 4% vs `R0_geodesic` **18%** (CR 56%, SPL Cấp 1: 0.64 → 0.94). | Bảng đối chứng L26 + ảnh `output/compare_l26/R0_geodesic/test_results_bieu_do.png` |
| **9** | **Thực nghiệm 2 — Toàn cảnh Ablation & Benchmark 10 Seeds** | So sánh `R0`, `M1–M6`, `GA B1/B2`, `Rule B4`, `APF B5` (180k evals/seed, $n=10$ cho `R0`, `M6`, `GA B1`). | `docs/benchmark/benchmark_10seeds_SR.png` & `benchmark_10seeds_SR_bang.png` |
| **10** | **Kiểm định Thống kê (Mann-Whitney U & Boxplots)** | Trình bày trung thực kết quả $n=10$: `GA B1` vượt ở Cấp 4 ($p_{\text{Holm}}=0{,}0044$) và TB 1–4 ($p_{\text{Holm}}=0{,}0462$); **`R0` (NEAT) vượt `GA B1` +8 pp trên BARN Zero-Shot ($p_{\text{Perm}}=0{,}0447$)** với mạng gọn gấp ~9 lần (~15 kết nối vs 146 tham số). | `docs/benchmark/boxplot_mean_levels_1_4.png`, `boxplot_test_level_4.png`, `boxplot_test_barn.png` |
| **11** | **Phân tích Thất bại (Failure Mode Analysis)** | 3 ca lỗi điển hình từ champion thật: (1) điểm mù $30^\circ$ trên BARN (`barn_133`, CR 52%), (2) hết giờ hành lang dài Cấp 3 (`lvl3_seed_200033`, Timeout 62%), (3) dao động miệng bẫy chữ U Cấp 4 (`lvl4_seed_200005`, Timeout 46%). | `docs/benchmark/failure_analysis_3_cases.png` |
| **12** | **Demo trực tiếp trên Pygame** | Chạy `scripts/demo.py` với champion M6 qua 4 cấp (3/4 bản đồ tới đích, vượt bẫy chữ U Cấp 4 sau 380 bước). Có sẵn `output/demo/demo.gif` dự phòng. | Live Pygame + backup `output/demo/demo.gif` |
| **13** | **Đóng góp & Hạn chế** | Tổng kết 3 đóng góp kỹ thuật–thực nghiệm và 3 hạn chế trung thực (12 tia điểm, điều khiển phản xạ thiếu bản đồ cục bộ, phương sai giữa các seed NEAT). | Bảng tóm tắt 2 cột |
| **14** | **Hướng phát triển (Future Work) & Kết luận** | Đã triển khai thử nghiệm Robustness Test Sim-to-Real (giữ >98% SR) & Sector Min-Pooling LiDAR (150 thế hệ đạt TB 55.5%, Cấp 4 40%, CR 5%). Hướng mở rộng tiếp: (1) Benchmark 10 seeds cho Sector LiDAR & tối ưu tốc độ giảm timeout; (2) Vật cản di động; (3) Hybrid NEAT + RL fine-tuning. | Bảng Robustness + Sector LiDAR + roadmap 3 bước |

### 5 Slide Backup Q&A (đặt sau Slide 14 — nhảy tới ngay khi giám khảo hỏi)
- **Backup 1:** Cơ chế **Innovation Number** & Speciation trong NEAT (chống Competing Conventions).
- **Backup 2:** Cơ chế **Adaptive Hybrid $\lambda$**, **4 Probe Maps cố định** & **MCNS 30 bước** (L06–L09).
- **Backup 3:** Hình học **Điểm mù 12 tia LiDAR $30^\circ$** ($s = 2d\sin 15^\circ \approx 0{,}52\,d$) vs **Sector Min-Pooling** trên BARN (`reports/data/figures/02_barn_vi_du.png`).
- **Backup 4:** Bảng chi tiết toàn bộ các lỗi **L01–L34** và tác động trước/sau sửa (`docs/sua_loi_code.md`).
- **Backup 5:** So sánh phương pháp kiểm định thống kê (**Mann-Whitney U + Bonferroni + Holm + Permutation Test**) và lý do chọn **Median [IQR]** thay vì chỉ Mean.

---

## PHẦN C — NGÂN HÀNG 8 CÂU HỎI PHẢN BIỆN & KỊCH BẢN TRẢ LỜI MẪU

### Câu 1: *"Tại sao trong bảng 10 seeds, GA B1 mạng cố định lại cao hơn NEAT (R0 và M6) ở Cấp 4 (45% vs 10–19%)? Vậy dùng NEAT có ý nghĩa gì?"*
> **Trả lời:** *"Thưa Thầy/Cô, đây là phát hiện thực nghiệm rất thú vị và nhóm em chọn báo cáo trung thực. Có 3 lý do giải thích rõ kết quả này: (1) Sau khi áp dụng Geodesic Fitness Shaping (L26), bề mặt fitness trở nên mượt hơn nhiều nên GA thuần tối ưu liên tục 146 trọng số cố định hội tụ rất nhanh trên phân phối bản đồ tự sinh (Cấp 4 đạt 45%); (2) Tuy nhiên khi kiểm thử Zero-Shot sang môi trường hoàn toàn mới **BARN**, GA B1 tụt xuống **13%**, trong khi **NEAT R0 đạt 21% (+8 điểm %, $p_{\text{Perm}} = 0{,}0447$)** — chứng tỏ GA cố định bị quá khớp vào phân phối huấn luyện; (3) Về độ phức tạp, NEAT tiến hóa mạng chỉ có trung vị **~4 nút và 14,5 kết nối**, nhỏ gọn gấp **~9 lần** so với 146 tham số cố định của GA B1, rất phù hợp để nạp lên vi điều khiển nhúng công suất thấp."*

### Câu 2: *"Tại sao mô hình đầy đủ M6 (có Novelty + Curriculum) lại không cao hơn R0 (không Novelty, học đều 4 cấp)?"*
> **Trả lời:** *"Thưa Thầy/Cô, có 2 nguyên nhân trực tiếp từ thực nghiệm: Thứ nhất, khi đổi sang Geodesic Fitness (L26), bản thân hàm fitness đã dẫn đường robot đi vòng quanh bẫy chữ U mà không còn cực tiểu đánh lừa, nên sức mạnh phá bẫy của Novelty Search bị giảm lợi thế tương đối so với khi dùng Euclid (ở đối chứng Euclid 60k lượt, `R0_euclid` đạt 0% Cấp 4 còn `M5_euclid` có Novelty đã thoát được 4%). Thứ hai, ở Cấp 4 trung vị của M6 thực tế cao gần gấp đôi R0 (**19% vs 10%**, seed tốt nhất M6 đạt **54%** Cấp 4 và **65%** TB), nhưng do lịch Curriculum chỉ ở Cấp 2 tối đa 30 thế hệ rồi lên cấp cao nên M6 bị giảm ở Cấp 2 (**57% vs 75%**, $p_{\text{Perm}} = 0{,}0235$), kéo trung bình chung thấp nhẹ hơn R0."*

### Câu 3: *"Dùng Geodesic Fitness (Dijkstra trên lưới) khi huấn luyện có bị coi là 'gian lận' biết trước bản đồ không?"*
> **Trả lời:** *"Thưa Thầy/Cô, hoàn toàn không gian lận vì đây là kỹ thuật **Privileged Training / Reward Shaping** chuẩn mực trong Robotics và Reinforcement Learning. Trường geodesic chỉ dùng để chấm điểm fitness trong lúc huấn luyện nhằm dẫn hướng tiến hóa đúng đường đi thật; còn **mạng nơ-ron điều khiển khi chạy (inference) và khi chấm trên 250 bản đồ Test + BARN hoàn toàn không nhận bất kỳ thông tin bản đồ nào**, vẫn chỉ đọc 12 tia LiDAR cục bộ và góc tới đích."*

### Câu 4: *"Tại sao SR trên tập BARN chỉ đạt ~21–34%, thấp hơn nhiều so với các robot chuẩn trên BARN (>80%)?"*
> **Trả lời:** *"Thưa Thầy/Cô, có 2 khác biệt cốt lõi: (1) Robot chuẩn trên BARN (DWA/TEB/A\*) vừa có LiDAR 720 tia vừa có **SLAM/costmap tích lũy bản đồ toàn cục + bộ lập kế hoạch đường đi**, còn mạng NEAT của nhóm là điều khiển **phản xạ thuần túy < 20 kết nối** không bản đồ; (2) Phân tích thất bại (Slide 11) cho thấy 52% thất bại trên BARN là va chạm do dùng **12 tia điểm cách nhau $30^\circ$**: ở khoảng cách $0{,}5\text{ m}$ khe mù rộng $0{,}26\text{ m}$, làm lọt trụ BARN $0{,}15\text{ m}$ (các ca hỏng có khe hẹp trung vị $0{,}395\text{ m}$ vs $0{,}525\text{ m}$ của ca đạt). Nhóm đã kiểm chứng giải pháp **Sector Min-Pooling** (84 tia gom 12 vùng, giữ nguyên 15 đầu vào): chạy zero-shot kéo CR của `M6 demo` từ `52% → 4%` và đẩy `R0 seed 7` từ `34% → 52%` BARN; còn khi huấn luyện lại đủ 150 thế hệ (`seed=0`), TB Cấp 1–4 tăng từ `50,5% → 55,5%` (Cấp 4 tăng `32% → 40%`), CR trung bình Cấp 1–4 chỉ còn `5%` và BARN CR còn `36%` với mạng chỉ 5 nút, 14 kết nối."*

### Câu 5: *"Tại sao không chạy trên mô phỏng 3D Gazebo hoặc robot thật mà chỉ dùng 2D?"*
> **Trả lời:** *"Thưa Thầy/Cô, bài toán điều hướng mặt phẳng là bài toán 2D kinh điển và một thực nghiệm tiến hóa có kiểm định thống kê 10 seeds đòi hỏi hàng triệu lượt mô phỏng (riêng 30 lượt cốt lõi của nhóm đã là **5,4 triệu lượt**). Mô phỏng 2D Vectorized đạt $>20.000$ FPS trên CPU giúp hoàn thành kiểm định trong vài giờ thay vì hàng tháng trên Gazebo, trong khi vẫn kiểm chứng tính chuyển miền bằng 50 bản đồ thực tế BARN tỉ lệ 1:1."*

### Câu 6: *"Tại sao Novelty Search không làm robot đi lạc ra góc tường kỳ quái mà vẫn biết về đích?"*
> **Trả lời:** *"Thưa Thầy/Cô, đó chính là lý do cấu hình Pure Novelty (`M4`, $\lambda = 0$) chỉ đạt 34,2% (Cấp 4: 1,3%). Ở `M6`, nhóm dùng **Adaptive Hybrid $\lambda$** kết hợp **Minimal Criteria (MCNS 30 bước)**: bình thường $\lambda = 0{,}6$ ưu tiên tiến độ về đích; chỉ khi trung bình 5 thế hệ gần nhất bị chững mới hạ $\lambda$ về sàn $0{,}2$ để khám phá phá bẫy trên 4 bản đồ probe cố định, rồi tự hồi về $0{,}6$ khi thoát kẹt."*

### Câu 7: *"Cơ chế Innovation Number trong NEAT giải quyết vấn đề lai ghép 2 mạng khác cấu trúc như thế nào?"*
> **Trả lời:** *"Thưa Thầy/Cô, mỗi kết nối mới sinh qua đột biến được gán một mã lịch sử toàn cục (Innovation Number). Khi lai ghép hai mạng khác topo, NEAT căn thẳng hàng các gen trùng mã (Matching Genes) để chọn ngẫu nhiên trọng số từ cha hoặc mẹ, còn gen rời rạc (Disjoint) và gen dư (Excess) kế thừa từ cá thể có fitness cao hơn — giúp loại bỏ hiện tượng Competing Conventions mà không cần phân tích cấu trúc đồ thị tốn kém."*

### Câu 8: *"Tại sao dùng kiểm định Mann-Whitney U + Holm-Bonferroni và báo cáo Median [IQR] thay vì t-test và Mean ± SD?"*
> **Trả lời:** *"Thưa Thầy/Cô, kết quả tiến hóa giữa các seed thường có phân phối lệch và có ngoại lệ (ví dụ một số seed NEAT kẹt ở 0–8% Cấp 4 trong khi seed khác đạt 50–54%), không thỏa giả định phân phối chuẩn của t-test. Do đó nhóm báo cáo song song Median [IQR] với Mean ± SD, dùng kiểm định phi tham số Mann-Whitney U kết hợp kiểm định hoán vị (Permutation Test) và hiệu chỉnh đa so sánh Bonferroni/Holm-Bonferroni."*

---

## PHẦN D — CHECKLIST CHẠY DEMO TRỰC TIẾP KHI BẢO VỆ

### 1. Lệnh chạy trực tiếp trên buổi bảo vệ
```bash
# Demo chính: champion NEAT M6 chạy qua 4 cấp độ (mở cửa sổ Pygame + HUD)
venv\Scripts\python.exe scripts\demo.py

# Demo mở rộng trên tập BARN zero-shot (4 bản đồ BARN)
venv\Scripts\python.exe scripts\demo.py --maps-per-level 0 --barn 4
```
- **Phím điều khiển trong cửa sổ demo:** `Space` (tạm dừng/chạy tiếp), `N` hoặc `→` (chuyển nhanh sang bản đồ tiếp), `+` / `-` (tăng/giảm tốc độ FPS), `Esc` / `Q` (thoát & tự in bảng kết quả).
- **Kịch bản dự kiến của `demo.py` mặc định:** Cấp 1 **TỚI ĐÍCH** (270 bước) → Cấp 2 **TỚI ĐÍCH** (334 bước) → Cấp 3 HẾT GIỜ (500 bước — dùng dẫn luôn sang Slide Failure Analysis!) → Cấp 4 bẫy chữ U **TỚI ĐÍCH** (380 bước!).

### 2. Phương án dự phòng (nếu máy chiếu hoặc Pygame gặp sự cố)
Đã tạo & kiểm tra sẵn toàn bộ file tĩnh mở trực tiếp không cần chạy Python:
- **GIF động 4 cấp (1,8 MB, 301 khung):** `output/demo/demo.gif`
- **Trang HTML kết quả demo:** `output/demo/ket_qua_demo.html`
- **Trang HTML Benchmark 10 Seeds (bảng màu + biểu đồ cột nhóm):** `docs/benchmark/benchmark_10seeds_SR.html`
- **Ảnh Failure Analysis 3 ca lỗi:** `docs/benchmark/failure_analysis_3_cases.png`
- **4 ảnh Boxplot kiểm định 10 seeds:** `docs/benchmark/boxplot_*.png`
