# Kết quả thử nghiệm Sector Min-Pooling LiDAR (12 vùng × 7 tia = 84 tia)

Mỗi vùng góc $30^\circ$ quét **7 tia con** (cách nhau $4.29^\circ$, khe hở ở $1\text{ m}$ chỉ $0{,}075\text{ m} < 0{,}15\text{ m}$ đường kính trụ BARN) rồi lấy `max(proximity)` (khoảng cách gần nhất). Số đầu vào mạng NEAT **vẫn giữ nguyên 15-D**.

## 1. Đánh giá Zero-Shot (bộ điều khiển sẵn có chuyển sang Sector LiDAR)

| Bộ điều khiển | BARN SR (12 tia → 84 tia) | BARN CR (12 tia → 84 tia) | TB Cấp 1–4 SR (12 tia → 84 tia) |
|:--|--:|--:|--:|
| **NEAT M6 (demo)** | 36% → **26%** | 52% → **4%** | 56.0% → 55.0% |
| **NEAT R0 (seed 7)** | 34% → **52%** | 62% → **38%** | 54.0% → 67.0% |
| **NEAT M6 (seed 7)** | 16% → **8%** | 76% → **56%** | 65.0% → 64.0% |
| **GA B1 (seed 9)** | 26% → **14%** | 70% → **42%** | 69.5% → 65.0% |
| **Rule B4** | 20% → **14%** | 16% → **2%** | 39.0% → 44.5% |
| **APF B5** | 34% → **18%** | 0% → **0%** | 34.5% → 35.0% |

## 2. Huấn luyện đối chứng trực tiếp với Sector LiDAR (R0 Geodesic, 50 thế hệ = 60.000 lượt, `seed=0`)

| Cấu hình (60k evals, `seed=0`) | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | **BARN SR** | **BARN CR** | **TB Cấp 1–4** | Thời gian |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| **R0 Point (12 tia gốc)** | 100% | 42% | 20% | 18% | 12% | 76% | 45.0% | 328.6 s |
| **R0 Sector (12×7 = 84 tia)** | 98% | 74% | 10% | 0% | **34%** | **54%** | **45.5%** | 546.4 s |

## 3. Huấn luyện đủ chuẩn với Sector LiDAR (R0 Geodesic, 150 thế hệ = 180.000 lượt, `seed=0`)

So sánh đối chứng trực tiếp ở đúng ngân sách benchmark chuẩn **180.000 lượt đánh giá** (150 thế hệ × 150 cá thể × 8 bản đồ) với `R0` 12 tia điểm (`seed=0` và trung bình 10 seeds từ `docs/benchmark/benchmark_10seeds.json`):

| Cấu hình (180k evals) | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | **BARN SR** | **BARN CR** | **TB Cấp 1–4 SR** | **TB Cấp 1–4 CR** | Mạng (node/conn) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **R0 Point 12 tia (`seed=0`)** | 98% | 54% | 18% | 32% | 16% | — | 50.5% | — | — |
| **R0 Point 12 tia (TB 10 seeds)** | 97.4% | **71.4%** | 22.0% | 15.8% | **21.4%** | — | 51.7% (Med 50.5%) | — | ~4 / 14.5 |
| **R0 Sector 12×7 (`seed=0`)** | **100%** | 60% | **22%** | **40%** | 18% | **36%** | **55.5%** | **5.0%** | **5 / 14** |

- **Chi tiết `R0 Sector 12×7 (seed=0)`:** Champion đạt tại thế hệ 90 (`val_mean = 0.54`, 3 nút ẩn + 2 đầu ra = 5 nút, 14 kết nối bật, thời gian chạy `1970.6 s` ≈ 32,8 phút trên 12 CPU workers).
- **Nhận xét chính:**
  1. **Thắng tuyệt đối `R0 Point (seed=0)` trên mọi tập kiểm thử:** L1 `+2 pp` (100%), L2 `+6 pp` (60%), L3 `+4 pp` (22%), **L4 `+8 pp` (40%)**, BARN `+2 pp` (18%), nâng **TB Cấp 1–4 thêm `+5,0 pp`** (`50,5% → 55,5%`), đồng thời vượt mức trung bình 10 seeds của `R0 Point` (`51,7%`, L4 chỉ `15,8%`).
  2. **An toàn vượt trội (CR siêu thấp):** Tỉ lệ va chạm trung bình trên Cấp 1–4 chỉ còn **5,0%** (L1 `0%`, L2 `6%`, L3 `6%`, L4 `8%`) và trên BARN chỉ còn **36%** (giảm mạnh so với `54%` ở bản 50 thế hệ và `52–76%` ở các model 12 tia).
  3. **Đánh đổi an toàn vs hết giờ (Timeout):** Vì Sector Min-Pooling thấy vật cản rộng hơn trên mỗi vùng $30^\circ$, bộ điều khiển tiến hóa theo hướng rất thận trọng (`timeout` L3 `72%`, L4 `52%`, BARN `46%`), giải thích vì sao SR trên BARN tăng nhẹ lên `18%` dù CR đã giảm sâu còn `36%`. Mạng tiến hóa vẫn giữ độ gọn đặc trưng của NEAT (**5 nút, 14 kết nối bật**).

![So sánh Sector LiDAR trên BARN](sector_lidar_barn_chart.png)