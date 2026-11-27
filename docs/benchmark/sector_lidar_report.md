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

![So sánh Sector LiDAR trên BARN](sector_lidar_barn_chart.png)