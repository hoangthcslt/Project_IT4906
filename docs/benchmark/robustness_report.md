# Kết quả Kiểm thử Độ bền Sim-to-Real (Decision #31)

Mỗi mức nhiễu > 0 được lặp **5 lần** trên toàn bộ 250 bản đồ test (Cấp 1–4 + BARN).

## 1. Tỉ lệ thành công TB Cấp 1–4 (%) và Mức suy giảm tại ngưỡng chuẩn (5% LiDAR / 2% trượt bánh)

| Bộ điều khiển | Clean (0%/0%) | Mild (2.5%/1%) | **Decision #31 (5%/2%)** | Harsh (10%/5%) | Δ (Clean → 5%/2%) | Độ giữ hiệu năng |
|:--|--:|--:|--:|--:|--:|--:|
| **NEAT M6 (demo)** | 56.0% | 56.5% | **55.0%** | 48.2% | -1.0 pp | **98.2%** |
| **NEAT R0 (seed 7)** | 54.0% | 55.3% | **55.4%** | 55.2% | +1.4 pp | **102.6%** |
| **NEAT M6 (seed 7)** | 65.0% | 64.8% | **63.9%** | 64.6% | -1.1 pp | **98.3%** |
| **GA B1 (seed 9)** | 69.5% | 69.4% | **70.1%** | 66.4% | +0.6 pp | **100.9%** |
| **Rule B4** | 39.0% | 40.5% | **40.8%** | 40.1% | +1.8 pp | **104.6%** |

## 2. Tỉ lệ thành công trên BARN Zero-Shot (%) theo mức nhiễu

| Bộ điều khiển | Clean (0%/0%) | Mild (2.5%/1%) | **Decision #31 (5%/2%)** | Harsh (10%/5%) | Δ (Clean → 5%/2%) |
|:--|--:|--:|--:|--:|--:|
| **NEAT M6 (demo)** | 36.0% | 40.0% | **42.8%** | 34.4% | +6.8 pp |
| **NEAT R0 (seed 7)** | 34.0% | 33.6% | **30.4%** | 31.6% | -3.6 pp |
| **NEAT M6 (seed 7)** | 16.0% | 17.2% | **16.8%** | 16.8% | +0.8 pp |
| **GA B1 (seed 9)** | 26.0% | 30.4% | **34.4%** | 35.6% | +8.4 pp |
| **Rule B4** | 20.0% | 22.0% | **22.4%** | 21.6% | +2.4 pp |

![Biểu đồ kiểm thử độ bền Sim-to-Real](robustness_chart.png)