# BÁO CÁO TIẾN ĐỘ & TỔNG HỢP KỸ THUẬT CHUNG — NHÓM 3

> **Học phần:** Tính toán tiến hóa (Evolutionary Computation) — IT4906 · Đại học Bách khoa Hà Nội  
> **Đề tài:** Điều hướng robot tự hành trong môi trường có vật cản bằng Neuroevolution (NEAT)  
> **Nhóm thực hiện:** Nhóm 3 — Nguyễn Đình Hoàng (20235086) & thành viên nhóm  
> **Phạm vi tài liệu:** Hợp nhất toàn bộ kết quả nghiên cứu, giải thích sâu các phương pháp kỹ thuật (dành cho người thuyết trình đọc hiểu và trả lời phản biện), cùng dàn ý & lời dẫn chi tiết cho bộ slide báo cáo tiến độ (`docs/Slide_BaoCao_TienDo_Nhom3_HUST.pptx`).

---

## PHẦN 1 — TỔNG QUAN TIẾN ĐỘ SO VỚI SLIDE ĐỀ XUẤT BAN ĐẦU

So với bản slide đề xuất 18 trang ban đầu của Nhóm 3 (`Slide_NEAT.pptx.pdf`), dự án đã phát triển theo **2 giai đoạn nối tiếp** giải quyết đồng thời hai yêu cầu lớn: **(1) tính chặt chẽ khoa học & kiểm định thống kê** và **(2) tính thực tiễn Robotics & hiệu năng tính toán**.

### Bảng 1.1: Đối chiếu tiến độ hoàn thành so với cam kết ban đầu

| Hạng mục (Slide đề xuất) | Cam kết ban đầu | Hiện trạng hợp nhất Nhóm 3 | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Thuật toán cốt lõi** | NEAT (`neat-python`), tiến hóa cấu trúc + trọng số, 15→2 | Hoàn chỉnh + khắc phục 34 lỗi kỹ thuật (L01–L34), 16–40 unit tests & tái lập đa luồng 100% | **Hoàn thành** |
| **Bộ dữ liệu 2D** | 4 cấp tự sinh (1.000/100/200) + 50 BARN + 2 Lehman | 1.602 bản đồ chuẩn hóa (Cấp 3 tường dày 0,20 m), 1.602/1.602 đi lọt A\*, 0 lỗi, 0 trùng lặp; thêm bộ `data/maps_barn/` (150 train / 50 val / 100 test) | **Hoàn thành & mở rộng** |
| **Kiểm định Q1 (10 seeds + MWU)** | NEAT vs GA B1/B2 cùng ngân sách, 10 seeds, Mann–Whitney U | **Đủ 10 seeds** cho `R0`, `M6`, `GA B1` (180k lượt/seed) + Ablation `M1–M5`, `GA B2`, `Rule B4`, `APF B5` + MWU, Holm-Bonferroni, Permutation, Boxplot | **Hoàn thành** |
| **Kiểm định Q2 (Ngõ cụt & Novelty)** | So sánh Novelty Search với Fitness khoảng cách | (a) Tái hiện độc lập **Lehman–Stanley 20 seeds** (18–20/20 vs 0/20); (b) Đối chứng **Euclid 0% → Novelty 4% → Geodesic 18%** trên bài 4 cấp | **Hoàn thành** |
| **Kiểm định Q3 (Tổng quát sang BARN)** | Kiểm thử ngoài phân phối trên BARN | Hoàn thành cả **Zero-Shot** (10 seeds: NEAT thắng GA +8 pp, $p_{\text{Perm}} = 0{,}0447$) lẫn **Học trực tiếp BARN** trên Waffle (`NEAT R0` 66,7%, `GA B1` 75,3%) | **Hoàn thành & mở rộng** |
| **Cảm biến & Nhiễu Gauss** | 12 tia LiDAR (+ nhiễu Gauss); thử số tia | Đã làm **Kiểm thử độ bền nhiễu Sim-to-Real** (5% LiDAR + 2% trượt bánh: giữ >98% SR); nâng cấp **Sector LiDAR** (7 tia con + giải tích chính xác 12 & 32 vùng `e32`) | **Hoàn thành & vượt mức** |
| **Phân tích thất bại & Robot thực tế** | Chưa yêu cầu bắt buộc | Thêm **Failure Mode Analysis** (3 ca lỗi định lượng) + mô hình **TurtleBot3 Waffle Pi** (động học $v, \omega$, kẹp bánh OpenCR, LiDAR LDS-01) | **Vượt mức** |
| **Tối ưu tốc độ & GPU** | Vector hóa, song song; GPU (mục Rủi ro) | Đã cài đặt **NumPy Batch CPU** & **CUDA/CuPy GPU** trùng từng bit (nhanh hơn **~50×** trên BARN) | **Vượt mức** |
| **Chỉ số đo lường (Slide 16)** | `SR`, `TC`, `MTT` (+ `SPL`, `CR`) | Đã có đủ `SR`, `CR`, `TC`, `SPL`, `MTT`, `Timeout` | **Hoàn thành** |
| **Phần mở rộng tùy chọn** | B6 (A\*+DWA), B7 (PPO/SAC), DUnE 3D | Đã dựng xong **Docker DUnE + tải, kiểm BARN 3D**; chưa fine-tune NEAT 3D; chưa cài B6/B7 & chưa nâng Waffle từ 3 lên 10 seeds | **Đang mở rộng** |

---

## PHẦN 2 — GIẢI THÍCH CHI TIẾT CÁC PHƯƠNG PHÁP KỸ THUẬT (DÀNH CHO NGƯỜI THUYẾT TRÌNH)

Phần này trình bày rõ **bản chất toán học, lý do thiết kế và cách giải thích trực quan** cho từng kỹ thuật mà Nhóm 3 đã triển khai, để người thuyết trình nắm chắc mọi câu hỏi sâu từ hội đồng.

### 2.1. Mô hình Robot vi sai & 2 Thế hệ môi trường mô phỏng

Nhóm xây dựng và đánh giá trên **2 cấu hình robot** đặt trong đấu trường $10\text{ m} \times 10\text{ m}$, bước thời gian $\Delta t = 0{,}1\text{ s}$, điều kiện tới đích $d(p, G) \le 0{,}30\text{ m}$:

#### (a) Robot Giai đoạn 1 — Robot đĩa chuẩn Slide gốc (`ROBOT="old"`)
- **Thông số vật lý:** Đĩa tròn bán kính $r = 0{,}25\text{ m}$, khoảng cách 2 bánh $L = 0{,}40\text{ m}$, tốc độ bánh tối đa $v_{\max} = 0{,}50\text{ m/s}$, ngân sách $T_{\max} = 500$ bước ($50\text{ s}$).
- **Động học vi sai trực tiếp 2 bánh:** Mạng nơ-ron xuất ra $[o_L, o_R] \in [-1, 1]^2$:
  $$v_L = v_{\max} \cdot o_L, \quad v_R = v_{\max} \cdot o_R, \quad v = \frac{v_R + v_L}{2}, \quad \omega = \frac{v_R - v_L}{L}$$
  $$\theta_{t+1} = \theta_t + \omega \Delta t, \quad x_{t+1} = x_t + v \cos(\theta_{t+1}) \Delta t, \quad y_{t+1} = y_t + v \sin(\theta_{t+1}) \Delta t$$
- **Không gian quan sát 15 chiều (15-D):**
  - 12 chỉ số độ gần LiDAR $p_i = 1 - \min(d_i, R)/R \in [0, 1]$ ($0$ = an toàn ngoài tầm $R=3\text{ m}$, $1$ = sát vật cản).
  - 1 khoảng cách chuẩn hóa tới đích $\rho = \|G - p\| / \sqrt{10^2 + 10^2} \in [0, 1]$.
  - 2 thành phần góc lệch tới đích $(\sin\varphi, \cos\varphi)$ thay vì góc $\varphi$ trực tiếp để tránh bước nhảy gián đoạn tại $\pm 180^\circ$.
- **Phát hiện xoay tại chỗ (chống lách luật):** Đếm bước quay nếu $|v_L + v_R| < 0{,}05\text{ m/s}$ và $|v_L - v_R| > 0{,}20\text{ m/s}$.

#### (b) Robot Giai đoạn 2 — Mô hình thực tế **TurtleBot3 Waffle Pi** (`NEAT_ROBOT="waffle"`)
- **Lý do nâng cấp:** Khi phân tích thất bại trên tập BARN, nhóm nhận thấy với lệnh hai bánh tự do, robot thường chạy một bánh ở kịch trần tốc độ rồi va quệt vào trụ hẹp (92,5% lượt hỏng khi học BARN là va chạm). Ngoài ra, các công trình chuẩn trên BARN đều đánh giá trên robot thực tế với LiDAR dày.
- **Động học chuẩn ROBOTIS & firmware OpenCR (ROS 2):**
  - Hai đầu ra mạng $[o_1, o_2] \in [-1, 1]^2$ đổi sang lệnh tốc độ tiến **không lùi** và tốc độ quay:
    $$v_c = 0{,}26 \cdot \max(o_1, 0)\text{ m/s}, \qquad \omega_c = 1{,}82 \cdot o_2\text{ rad/s}$$
  - Quy đổi sang 2 bánh ($L = 0{,}287\text{ m}$, nửa khoảng cách $0{,}1435\text{ m}$) và **kẹp trần từng bánh đúng như firmware OpenCR** ($v_{\text{wheel,max}} = 0{,}26669\text{ m/s}$):
    $$v_L = \text{clip}(v_c - 0{,}1435\,\omega_c,\; \pm 0{,}26669), \qquad v_R = \text{clip}(v_c + 0{,}1435\,\omega_c,\; \pm 0{,}26669)$$
    $$v_{\text{thật}} = \frac{v_L + v_R}{2}, \qquad \omega_{\text{thật}} = \frac{v_R - v_L}{0{,}287}$$
    *(Ý nghĩa trực giác khi thuyết trình: nếu mạng đòi vừa chạy hết tốc lực vừa rẽ gắt, firmware tự kẹp bánh khiến tốc độ tiến giảm xuống ~$0{,}133\text{ m/s}$ và tốc độ quay còn ~$0{,}933\text{ rad/s}$ — rất giống robot ngoài đời thật!)*
  - **Hình học thân lệch tâm:** Đĩa bao thân $r_{\text{coll}} = 0{,}2077\text{ m}$ (bao khung $0{,}281 \times 0{,}306\text{ m}$) đặt ở **tâm thân lùi $0{,}064\text{ m}$ sau tâm quay**; LiDAR LDS-01 quét từ tâm thân với tầm $R = 3{,}5\text{ m}$; ngân sách $T_{\max} = 1.000$ bước ($100\text{ s}$) để tương xứng vận tốc chậm hơn ($0{,}26$ vs $0{,}50\text{ m/s}$).

---

### 2.2. Cảm biến LiDAR: Từ Tia điểm → Min-Pooling nhiều tia con → Hình quạt giải tích chính xác

1. **Vấn đề "Điểm mù $30^\circ$" của 12 tia điểm (`rays`):**
   - Quét 12 tia đều quanh $360^\circ$ tạo góc giữa 2 tia kề nhau là $30^\circ$.
   - Khe mù giữa 2 tia ở khoảng cách $d$ là $s = 2 d \sin(15^\circ) \approx 0{,}52\,d$. Ngay tại $d = 0{,}5\text{ m}$, khe mù rộng **$0{,}26\text{ m}$** — lớn hơn đường kính trụ vật cản BARN ($0{,}15\text{ m}$) → robot hoàn toàn "mù" trước trụ mảnh nằm giữa hai tia!
2. **Giải pháp 1 — Sector Min-Pooling bằng tia con (`--lidar-subrays 7`):**
   - Thay vì tăng số đầu vào mạng (làm chậm tiến hóa cấu trúc NEAT), mỗi vùng góc $30^\circ$ bắn **7 tia con** (tổng $12 \times 7 = 84$ tia, góc giữa 2 tia con chỉ $4{,}29^\circ$, khe hở tại $1\text{ m}$ còn $0{,}075\text{ m} < 0{,}15\text{ m}$), sau đó lấy giá trị gần nhất `max(proximity)` đại diện cho cả vùng.
   - **Ưu điểm:** Số đầu vào mạng **giữ nguyên 15-D**, có thể cắm chạy zero-shot ngay trên các genome đã học 12 tia mà không cần đổi kiến trúc!
3. **Giải pháp 2 — Cảm biến Hình quạt Giải tích Chính xác (`NEAT_LIDAR_MODE=sector`, `cast_sectors()`):**
   - Thay vì xấp xỉ rời rạc bằng 7 tia con, tính **chính xác giải tích** khoảng cách Euclid nhỏ nhất $d_i$ từ tâm LiDAR tới **mọi điểm** thuộc đoạn thẳng vật cản $q(t) = (A - p) + t(B - A)$ ($t \in [0, 1]$) nằm trong hình quạt đóng $[\theta_i - \frac{\pi}{N}, \theta_i + \frac{\pi}{N}]$:
     - Điều kiện "điểm nằm trong quạt" viết thành 2 bất đẳng thức tuyến tính theo tích có hướng $\text{cross}(e_{\text{lo}}, q(t)) \ge 0$ và $\text{cross}(q(t), e_{\text{hi}}) \ge 0$ → cho ra đoạn đóng $[t_{\text{lo}}, t_{\text{hi}}] \subseteq [0, 1]$.
     - Vì bình phương khoảng cách $|q(t)|^2$ là **hàm lồi bậc hai** theo $t$, điểm gần nhất trong quạt tìm được ngay bằng cách kẹp chân đường vuông góc $t^*$ vào $[t_{\text{lo}}, t_{\text{hi}}]$.
   - **Ưu điểm vượt trội:** Tương đương **vô số tia** trong mỗi quạt (không bao giờ lọt vật cản mảnh dù nhỏ tới đâu), độ phức tạp chỉ $O(N \times M)$ không phải nhân $7\times$ số tia, và chuyển thẳng lên kernel CUDA trên GPU!
4. **Hai bố cục hình quạt so sánh trên Waffle Pi:**
   - **Cảm biến `(c)` (12 quạt đều $30^\circ$):** $12 + 3 = \mathbf{15}$ đầu vào (gọn, tối ưu cho NEAT).
   - **Cảm biến `(e)` (bố cục `e32` không đều):** **30 quạt $9^\circ$** phủ dày $270^\circ$ phía trước + **2 quạt $45^\circ$** phía sau → $32 + 3 = \mathbf{35}$ đầu vào (tăng độ phân giải phía trước cho GA cố định, nhưng làm không gian topo của NEAT nở rộng).

---

### 2.3. Thuật toán NEAT & Quá trình chuẩn hóa kỹ thuật (Sửa lỗi L01–L34)

#### Ba cơ chế cốt lõi của NEAT (Stanley & Miikkulainen, 2002)
1. **Đánh dấu lịch sử (Innovation Number):** Mỗi khi đột biến sinh ra một kết nối mới giữa 2 nút, kết nối đó nhận một mã số tăng dần toàn cục. Khi lai ghép hai mạng khác cấu trúc, NEAT xếp thẳng hàng theo mã này: gen trùng mã (*matching*) chọn ngẫu nhiên từ cha/mẹ, gen rời rạc (*disjoint*) và dư (*excess*) kế thừa từ cá thể có fitness cao hơn → giải quyết bài toán **Competing Conventions** (hai mạng cùng chức năng nhưng khác thứ tự nút ẩn).
2. **Phân loài (Speciation):** Chia quần thể thành các loài dựa trên khoảng cách tương thích giữa 2 genome:
   $$\delta = \frac{c_1 E}{N} + \frac{c_2 D}{N} + c_3 \bar{W}$$
   (với $E, D$ là số gen excess/disjoint, $\bar{W}$ là chênh lệch trọng số trung bình của gen trùng mã, ngưỡng $\delta_t = 3{,}0$). Fitness được chia sẻ trong loài (*fitness sharing*), giúp các cấu trúc mới đột biến có thời gian tối ưu trọng số trước khi cạnh tranh trực tiếp với các mạng cũ đã chín muồi.
3. **Phức tạp hóa dần (Complexification):** Bắt đầu từ mạng tối giản **0 nút ẩn** ($15 \to 2$), chỉ thêm nút hoặc kết nối khi đột biến đem lại lợi ích tiến hóa → tự động tìm ra mạng **cực gọn** (thực tế chỉ ~4–8 nút ẩn, 14–16 kết nối bật, nhỏ hơn ~9 lần so với 146 tham số của GA B1).

#### 5 nhóm lỗi kỹ thuật cốt lõi đã phát hiện và khắc phục (L01–L34)
Khi chạy bản đầu tiên theo tham số khởi điểm của slide, NEAT chỉ đạt **8% Cấp 3 và 0–1% Cấp 4**. Quá trình kiểm tra chuyên sâu phát hiện và sửa triệt để:
1. **Dừng sớm & tham số tiến hóa (L01, L29–L32):** Tắt `no_fitness_termination` (tránh dừng ngay ở Cấp 1); tăng đột biến cấu trúc (`conn_add=0.5`, `node_add=0.1`, `conn_delete=0.1`, `node_delete=0.1`) và tinh chỉnh bước trọng số (`mutate_power=0.1`, `replace_rate=0.01`, `stagnation=20`).
2. **Đồng bộ hàm kích hoạt giữa NEAT và GA (L24):** Thư viện `neat-python 2.0.0` định nghĩa `tanh_activation(z) = tanh(2.5·z)` chứ không phải `tanh(z)`. Nhóm đã chuẩn hóa `FixedMLP` của GA dùng cùng `tanh(2.5·z)` (với thang khởi tạo $\mathcal{N}(0; 0{,}2)$, $\sigma=0{,}02$) để so sánh Q1 hoàn toàn công bằng.
3. **Chọn Champion khách quan trên 100 bản đồ Validation (L02):** Cứ mỗi 10 thế hệ, chọn top-5 cá thể có **fitness thô** cao nhất chấm trên toàn bộ tập validation (100 map Cấp 1–4 hoặc 50 map BARN) để lưu `champion_genome.pkl` — tuyệt đối không chọn theo tập test hay điểm hybrid nhiễu.
4. **Sửa hình học tường Cấp 3 (L27) & tách bạch va chạm/đích (L20):** Sinh lại 325 bản đồ Cấp 3 với tường hình chữ nhật **dày $0{,}20\text{ m}$ nối liền tường biên** (bản cũ tường bề dày 0 gây lọt tia/lọt thân); sửa L20 để bước vừa chạm đích vừa chạm tường chỉ tính tới đích (không trừ trùng điểm va chạm).
5. **Tái lập đa luồng tuyệt đối (L13–L14):** Cố định seed toàn cục (`random`, `numpy`, `neat.Population`, `np.random.Generator` riêng cho bốc bản đồ & đột biến) + `ParallelEvaluator` (spawn pool) → cùng seed chạy 1 worker hay 4 workers cho lịch sử và champion **khớp 100%**.

---

### 2.4. Hàm Fitness Geodesic (L26 — Privileged Training / Reward Shaping)

- **Vấn đề của khoảng cách chim bay (Euclid):** Trong bản đồ bẫy chữ U (Cấp 4), điểm nằm sâu trong đáy chữ U lại có khoảng cách Euclid gần đích nhất → hàm fitness thưởng nhầm cho robot lao đầu vào ngõ cụt!
- **Giải pháp Geodesic Shaping:** Trước khi huấn luyện, tính trường khoảng cách đường đi thật $g(x, y)$ tới đích bằng thuật toán **Dijkstra 8 hướng** trên lưới $5\text{ cm}$ (phình vật cản $r_{\text{inf}} = 0{,}30\text{ m}$), lưu đệm `.npy` theo hash hình học tại `output/geo_cache/`. Công thức fitness một lượt (tối đa **28 điểm**):
  $$F = \underbrace{10 \cdot \frac{g_0 - g_{\min}}{g_0}}_{\text{tiến độ theo đường đi thật}} + \underbrace{10 \cdot I_{\text{đích}}}_{\text{thưởng đích}} + \underbrace{5 \cdot \left(1 - \frac{t_{\text{đích}}}{T_{\max}}\right) I_{\text{đích}}}_{\text{thưởng tốc độ}} - \underbrace{2 \cdot I_{\text{va chạm}}}_{\text{phạt va chạm}} - \underbrace{1 \cdot \frac{n_{\text{quay}}}{T_{\max}}}_{\text{phạt xoay tại chỗ}} + \underbrace{3}_{\text{offset dương}}$$
- **Vì sao KHÔNG bị coi là "gian lận biết trước bản đồ"?** Đây là kỹ thuật **Privileged Training (Huấn luyện có giám sát đặc quyền)** chuẩn trong Robotics/RL: trường Geodesic chỉ hoạt động như "giám khảo chấm điểm" trong lúc luyện tập; còn **mạng nơ-ron khi chạy inference và chấm test hoàn toàn không nhận trường Geodesic hay bản đồ**, chỉ đọc cảm biến LiDAR cục bộ và góc đích.

---

### 2.5. Novelty Search thích nghi, Probe Maps cố định & Tái hiện Lehman–Stanley

- **Ý tưởng Novelty Search (Lehman & Stanley, 2011):** Khi bề mặt fitness bị đánh lừa, thưởng cho các cá thể tạo ra **hành vi mới lạ** (càng xa $k = 15$ hàng xóm gần nhất trong quần thể + kho lưu trữ Archive càng được điểm cao):
  $$\rho(x) = \frac{1}{k} \sum_{i=1}^{k} \text{dist}\big(b(x), \mu_i\big)$$
- **Các cải tiến bắt buộc để Novelty hoạt động đúng trên bài đa bản đồ (L03, L06–L09):**
  - **4 bản đồ Probe cố định (L06–L07):** Vì bản đồ huấn luyện thay đổi mỗi thế hệ, nếu đo hành vi trên bản đồ huấn luyện thì Archive sẽ so sánh khập khiễng các vị trí trên các bản đồ khác nhau. Nhóm đo vị trí cuối của robot trên **4 bản đồ probe cố định** (1/cấp), nối thành vector $2K = 8$ chiều chuẩn hóa theo kích thước arena.
  - **Chuẩn hóa thang cố định & Adaptive Hybrid $\lambda$ (L08–L09):** Kết hợp điểm chọn lọc $\text{score} = \lambda \hat{F} + (1 - \lambda)\hat{\rho}$ với thang chia cố định ($\hat{F} = F/28$, $\hat{\rho} = \rho/\sqrt{2K}$). Bình thường $\lambda = 0{,}6$ (ưu tiên mục tiêu); khi trung bình fitness 5 thế hệ gần nhất bị chững so với 5 thế hệ trước, tự động hạ $\lambda$ về sàn $0{,}2$ để đẩy mạnh khám phá phá bẫy, rồi hồi về $0{,}6$ khi tiến bộ trở lại (và reset khi lên cấp). Nhánh Pure Novelty (`M4`) cố định $\lambda = 0$.
- **Xác thực độc lập bằng bài tái hiện `lehman_maze/`:** Để loại trừ hoàn toàn nghi ngờ *"Novelty không thắng trên Cấp 4 có phải do code sai không?"*, nhóm viết lại bộ mô phỏng mê cung chuẩn theo `maze.h` gốc của Lehman & Stanley (10 đầu vào, 400 bước, luật Archive gốc) và chạy **20 seeds** bằng chính `neat-python 2.0.0` và file `configs/neat_recurrent.ini` của nhóm.

---

### 2.6. Curriculum Learning vs Uniform Schedule

- **Lịch học theo cấp độ (`CurriculumManager`, `M2/M3/M4/M6`):** Bắt đầu từ Cấp 1 (trống) → lên cấp khi top-5 cá thể đạt SR validation $\ge 80\%$. Hai cải tiến bắt buộc:
  1. **Trộn 50% bản đồ cấp cũ (L10):** Từ Cấp 2 trở đi, một nửa số bản đồ trong 8 map/thế hệ được bốc từ các cấp trước để chống quên thảm họa (*catastrophic forgetting*).
  2. **Giới hạn thế hệ mỗi cấp `max_gens_per_level = generations/5` (L34):** Ở 150 thế hệ, giới hạn là 30 thế hệ/cấp, đảm bảo mọi lượt chạy chắc chắn có đủ 80 thế hệ luyện trên Cấp 4 thay vì mắc kẹt mãi ở Cấp 2–3.
- **Lịch học đều (`UniformSchedule`, `R0/M1/M5/GA`):** Mỗi thế hệ bốc đều **8 bản đồ = 2 bản đồ mỗi cấp**, dùng chung cho cả quần thể 150 cá thể → tổng ngân sách cố định $150 \times 150 \times 8 = \mathbf{180.000}$ lượt đánh giá/seed, đảm bảo so sánh hoàn toàn công bằng giữa NEAT và GA.

---

### 2.7. Kiểm định thống kê nghiêm ngặt (Mann–Whitney U, Holm-Bonferroni & Permutation)

- **Vì sao cần $n = 10$ seeds?** Kết quả neuroevolution có độ lệch và ngoại lệ lớn giữa các seed (ví dụ một số seed NEAT kẹt 0–8% Cấp 4, seed khác đạt 50–54%). Với $n = 3$ vs $3$ seeds, tổng số cách hoán vị nhãn chỉ là $\binom{6}{3} = 20$, nên giá trị $p$ hai phía nhỏ nhất có thể là $2/20 = 0{,}10 > 0{,}05$ — **về mặt toán học không bao giờ chứng minh được ý nghĩa thống kê ở mức $\alpha = 0{,}05$**.
- **Quy trình kiểm định chuẩn (áp dụng cho bộ 10 seeds):** Báo cáo song song **Median [IQR]** và **Mean ± SD**; dùng kiểm định phi tham số **Mann–Whitney U** (không đòi hỏi phân phối chuẩn) kết hợp **Permutation Test** (10.000 hoán vị), hiệu chỉnh đa so sánh **Holm-Bonferroni** và đo độ lớn hiệu ứng **Effect Size $r = |Z|/\sqrt{N}$**.

---

### 2.8. Tăng tốc đánh giá theo lô (NumPy Batch) & GPU CUDA/CuPy trùng từng bit (`src/batch/`)

- **Điểm nghẽn tính toán:** Đánh giá 1 thế hệ (1.200 lượt × 500–1.000 bước) với bản đồ BARN nhiều đoạn tường tốn tới **~157 giây** trên 1 tiến trình CPU.
- **Kiến trúc lai CPU–GPU trùng từng bit:**
  - Mọi trạng thái robot, kích hoạt mạng nơ-ron, động học và fitness chạy **vector hóa theo lô (batch)** trên CPU NumPy (`src/batch/sim.py`).
  - Riêng hai phép toán nặng nhất bậc $O(\text{lượt} \times \text{hướng} \times \text{số đoạn})$ là **quét LiDAR** (`rays`/`sector`) và **kiểm tra va chạm** (`coll`) được viết thành **CUDA kernel (`cupy.RawModule`)** với dữ liệu đoạn tường của tất cả bản đồ nén dạng **CSR (Compressed Sparse Row)** không nhân bản bộ nhớ.
  - **Cơ chế trùng từng bit (0 lệch):** Biên dịch kernel với cờ **`--fmad=false`** (tắt gộp nhân–cộng FMA) để mọi phép `+`, `-`, `*`, `/`, `sqrt` IEEE-754 float64 làm tròn **y hệt NumPy trên CPU**; kèm hàm `startup_check()` tự động kiểm chứng chéo CPU vs GPU trước khi chạy (lệch 1 bit lập tức cảnh báo/dừng).
  - **Hiệu quả đo thực tế (RTX 3060, 1 thế hệ = 1.200 lượt):** Trên BARN `sector:12`, rút từ **157,1 s** (CPU 1 luồng) xuống **27,3 s** (Batch 4 workers) và chỉ còn **3,1 s** trên **GPU** (**nhanh hơn ~50×**!).

---

## PHẦN 3 — TỔNG HỢP KẾT QUẢ THỰC NGHIỆM HỢP NHẤT (2 GIAI ĐOẠN)

> **Nguyên tắc khoa học:** Không trộn chung số liệu của 2 thế hệ robot vào cùng 1 bảng kiểm định (vì khác bán kính, tốc độ và số bước 500 vs 1.000). Thay vào đó, trình bày mạch lạc theo 2 giai đoạn kế thừa nhau.

### 3.1. Giai đoạn 1 — Khảo sát cốt lõi & Kiểm định 10 Seeds trên Robot chuẩn Slide gốc (`r = 0,25 m`, 12 tia, 500 bước)

#### Thực nghiệm 1A — Xác thực độc lập thuật toán Novelty Search (`lehman_maze/`, 20 seeds)
| Mê cung Lehman–Stanley | Phương pháp | Cấu hình NEAT | Tỉ lệ giải được | Trung vị số lượt tới khi giải |
| :--- | :--- | :--- | :---: | :---: |
| Mê cung Khó (*Hard*) | **Novelty Search** | Tham chiếu (`ref`) | **20 / 20** | 8.183 |
| Mê cung Khó (*Hard*) | Fitness khoảng cách | Tham chiếu (`ref`) | **0 / 20** | — |
| Mê cung Trung bình (*Medium*) | **Novelty Search** | Tham chiếu (`ref`) | **20 / 20** | 6.433 |
| Mê cung Trung bình (*Medium*) | Fitness khoảng cách | Tham chiếu (`ref`) | 10 / 20 | 37.338 |
| Mê cung Khó (*Hard*) | **Novelty Search** | Cấu hình nhóm trước sửa lỗi | 9 / 20 | 31.911 |
| Mê cung Khó (*Hard*) | **Novelty Search** | **Cấu hình nhóm sau sửa (`neat_recurrent.ini`)** | **18 / 20** | **23.310** |

> **Ý nghĩa:** Khẳng định 100% engine NEAT + Novelty Search của nhóm hoạt động chính xác như bài báo Lehman & Stanley (2011), đồng thời chứng minh bộ tham số sau sửa lỗi (L29–L32) tăng khả năng giải mê cung khó từ **9/20 → 18/20**.

#### Thực nghiệm 1B — Đối chứng Euclid vs Novelty vs Geodesic (L26, 60.000 lượt, `seed = 0`)
| Cấu hình (50 thế hệ, `seed=0`) | Cấp 1 (SR / SPL) | Cấp 2 | Cấp 3 (SR / SPL) | **Cấp 4 U-Traps (SR / CR)** | BARN | **TB Cấp 1–4 (SR / CR)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`R0_euclid`** (Euclid, không Novelty) | 100% / 0.64 | 50% | 16% / 0.11 | **0%** / 86% | 12% | 41.5% / 42% |
| **`M5_euclid`** (Euclid + Hybrid Novelty) | 98% / 0.63 | 50% | 6% / 0.04 | **4%** / 96% | 8% | 39.5% / 57% |
| **`R0_geodesic`** (Geodesic, L26) | **100% / 0.94** | 42% | **20% / 0.18** | **18% / 56%** | 12% | **45.0% / 34%** |

> **Ý nghĩa:** Minh chứng trực tiếp bẫy đánh lừa trên bài 4 cấp: `R0_euclid` chết **0/50 ở Cấp 4** (86% đâm tường); thêm Novelty (`M5_euclid`) bắt đầu thoát bẫy (`4%`); còn Geodesic Shaping đẩy Cấp 4 lên **18%** và SPL Cấp 1 từ 0,64 → 0,94.

#### Thực nghiệm 1C — Benchmark 10 Seeds & Kiểm định Thống kê (180.000 lượt/seed, Geodesic)
| Phương pháp | $n$ | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | BARN (Zero-Shot) | TB Cấp 1–4 Median [IQR] | TB Cấp 1–4 Mean ± SD | Kích thước mạng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** (NEAT, Uniform) | **10** | 98.0% | **75.0%** | 18.0% | 10.0% | **21.0%** | 50.5% [49–54] | 51.7% ± 6.8% | **~4 nút, 14.5 conn** |
| **M6** (NEAT Full) | **10** | 97.0% | 57.0% | 18.0% | 19.0% | 17.0% | 45.2% [44–49] | 47.8% ± 7.7% | **~8 nút, 16.0 conn** |
| **GA B1** (MLP 15-8-2) | **10** | 96.0% | 66.0% | **30.0%** | **45.0%** | 13.0% | **56.5%** [55–63] | **58.1% ± 6.6%** | 146 tham số cố định |
| M1–M5 (Ablation NEAT) | 3/nhánh | 86–96% | 38–76% | 10–34% | 0–38% | 6–32% | 36.0–54.0% | 34.2–55.2% | Tiến hóa |
| GA B2 (MLP 15-16-8-2) | 1 | 100.0% | 70.0% | 26.0% | 46.0% | 14.0% | 60.5% | 60.5% | 410 tham số cố định |
| **Rule B4** (Phản xạ) | 1 | 100.0% | 44.0% | 10.0% | 2.0% | 20.0% | 39.0% | 39.0% | Không học |
| **APF B5** (Trường thế) | 1 | 100.0% | 38.0% | 0.0% | 0.0% | 34.0% | 34.5% | 34.5% | Không học |

**Các cặp kiểm định đạt ý nghĩa thống kê ($n = 10$ vs $10$):**
- **Cấp 4 (In-distribution):** `GA B1` > `R0` (+35 pp Median, $p_{\text{Holm}} = \mathbf{0{,}0044}$, $r = 0{,}71$) và `GA B1` > `M6` (+26 pp, $p_{\text{Holm}} = \mathbf{0{,}0371}$, $r = 0{,}53$).
- **TB Cấp 1–4:** `GA B1` > `R0` ($p_{\text{Holm}} = \mathbf{0{,}0462}$, $r = 0{,}51$) và `GA B1` > `M6` ($p_{\text{Holm}} = \mathbf{0{,}0194}$, $r = 0{,}61$).
- **BARN (Zero-Shot tổng quát hóa):** **`R0` (NEAT) > `GA B1`** (+8 pp Median, +7,6 pp Mean, $p_{\text{MWU}} = \mathbf{0{,}0478}$, $p_{\text{Perm}} = \mathbf{0{,}0447}$, $r = 0{,}44$) với cấu trúc mạng **nhỏ hơn ~9 lần** (~15 kết nối vs 146 tham số)!
- **Vai trò Ablation:** `M4` (Pure Novelty, $\lambda = 0$) thấp nhất (**34,2%**, Cấp 4: 1,3%) do bỏ mục tiêu; `M6` nâng trung vị Cấp 4 gấp ~2× `R0` (19% vs 10%) nhưng lịch Curriculum làm giảm Cấp 2 (57% vs 75%, $p_{\text{Perm}} = 0{,}0235$). Mọi thuật toán tiến hóa đều vượt xa `Rule B4` (39,0%) và `APF B5` (34,5%, kẹt 0% ở Cấp 3–4).

#### Thực nghiệm 1D — Kiểm thử Độ bền nhiễu Sim-to-Real (Decision #31: 5% LiDAR + 2% trượt bánh, 5 lần lặp × 250 bản đồ)
| Bộ điều khiển | Clean (0%/0%) | Mild (2,5%/1%) | **Sim-to-Real (5%/2%)** | Harsh (10%/5%) | Độ giữ hiệu năng (5%/2%) | BARN (Clean → 5%/2%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NEAT M6 (demo)** | 56.0% | 56.5% | **55.0%** | 48.2% | **98.2%** | 36.0% → **42.8%** |
| **NEAT M6 (seed 7)** | 65.0% | 64.8% | **63.9%** | 64.6% | **98.3%** | 16.0% → 16.8% |
| **NEAT R0 (seed 7)** | 54.0% | 55.3% | **55.4%** | 55.2% | **102.6%** | 34.0% → 30.4% |
| **GA B1 (seed 9)** | 69.5% | 69.4% | **70.1%** | 66.4% | **100.9%** | 26.0% → **34.4%** |

> **Ý nghĩa:** Các bộ điều khiển tiến hóa cực kỳ bền vững với nhiễu cảm biến và trượt bánh (giữ **>98% hiệu năng**); nhiễu nhẹ còn giúp phá thế dao động cục bộ trên BARN.

#### Thực nghiệm 1E — Phân tích Thất bại (Failure Mode Analysis trên 250 map test của champion `M6 demo`)
1. **BARN — Điểm mù LiDAR $30^\circ$ (`barn_133`, VA CHẠM 52%):** Các ca hỏng có khe hẹp trung vị chỉ **$0{,}395\text{ m}$** so với **$0{,}525\text{ m}$** của ca đạt → trụ mảnh $0{,}15\text{ m}$ lọt giữa 2 tia điểm!
2. **Cấp 3 — Hết giờ hành lang dài (`lvl3_seed_200033`, TIMEOUT 62%, CR chỉ 10%):** Các ca hỏng có độ sâu bẫy trung vị **$1{,}618\text{ m}$**, gấp **2,2×** các ca đạt ($0{,}711\text{ m}$).
3. **Cấp 4 — Dao động lặp miệng bẫy chữ U (`lvl4_seed_200005`, TIMEOUT 46%, CR chỉ 10%):** Bộ nhớ hồi quy nhỏ chưa duy trì đủ lâu trạng thái bám tường vòng ngoài.

---

### 3.2. Giai đoạn 2 — Cải tiến Cảm biến Hình quạt, Robot TurtleBot3 Waffle Pi & Tối ưu GPU

Từ phát hiện điểm mù LiDAR ở Giai đoạn 1, Nhóm 3 tiến hành 2 bước nâng cấp liên tiếp:

#### Thực nghiệm 2A — Cải tiến Sector Min-Pooling (12×7 = 84 tia, vẫn 15-D) trên Robot gốc
- **Zero-Shot (không train lại):** Mọi mô hình giảm mạnh va chạm trên BARN — `M6 demo` giảm CR từ **52% → 4%** (−48 pp); `R0 seed 7` vọt BARN SR từ **34% → 52%** (+18 pp) và TB Cấp 1–4 từ **54% → 67%**.
- **Huấn luyện đủ chuẩn 150 thế hệ (180k lượt, `R0`, `seed=0`):**

| Cấu hình (180k evals, robot gốc) | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | BARN SR | BARN CR | **TB Cấp 1–4 SR** | **TB Cấp 1–4 CR** | Mạng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0 Point 12 tia` (`seed=0`) | 98% | 54% | 18% | 32% | 16% | — | 50.5% | — | — |
| **`R0 Sector 12×7` (`seed=0`)** | **100%** | **60%** | **22%** | **40%** | **18%** | **36%** | **55.5%** (+5 pp) | **5.0%** | **5 nút / 14 conn** |

> Thắng `R0 Point (seed=0)` trên **tất cả các tập test** (Cấp 4 +8 pp, CR trung bình Cấp 1–4 chỉ còn **5,0%**) với mạng siêu gọn 5 nút, 14 kết nối.

#### Thực nghiệm 2B — Nâng cấp Robot thực tế **TurtleBot3 Waffle Pi** (Cảm biến hình quạt giải tích `(c)` 12 quạt vs `(e)` 32 quạt, 44 lượt chạy, 3 seeds/nhánh, 180k lượt/seed)

**Giao thức P2 — Chỉ học Cấp 1–4 (200 bản đồ test Cấp 1–4 + 50 bản đồ BARN Zero-Shot):**

| Nhánh trên Waffle Pi (`n=3`) | Cấp 1 | Cấp 2 | Cấp 3 | Cấp 4 | **TB Cấp 1–4 SR [min–max]** | **TC (va chạm / 200 lượt)** | **BARN (Zero-Shot)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NEAT R0 (c) 12 quạt** | 96.0% | **83.3%** | 32.0% | 34.7% | **61.5%** [51.0–70.5] | 53.3 | 26.0% |
| NEAT R0 (e) 32 quạt | 95.3% | 72.7% | 28.7% | 24.0% | 55.2% [47.5–67.5] | 62.3 | 8.0% |
| **NEAT M5 (c) 12 quạt** *(+Novelty lai)* | 94.7% | 76.7% | 32.7% | **51.3%** | **63.8%** [48.5–76.0] | **38.0** | **28.7%** |
| NEAT M5 (e) 32 quạt | 96.7% | 66.7% | 36.0% | 39.3% | 59.7% [59.0–60.5] | 46.0 | 17.3% |
| **GA B1 (c) 12 quạt** | 95.3% | 77.3% | **44.0%** | **51.3%** | **67.0%** [57.0–75.5] | 39.0 | 21.3% |
| GA B1 (e) 32 quạt | 90.7% | 70.0% | 26.7% | 41.3% | 57.2% [54.5–60.0] | 39.0 | 9.3% |
| APF (c) 12 quạt | 100.0% | 36.0% | 0.0% | 0.0% | 34.0% | 0.0 (66% timeout) | 20.0% |

**Giao thức P1 — Học trực tiếp BARN (150 map train, 50 val, chấm trên 100 map `test_barn` + `test_barn2`):**

| Nhánh trên Waffle Pi (`n=3`) | `test_barn` (50 map) | `test_barn2` (50 map) | **SR 100 map BARN [min–max]** | **CR / TC (trên 100 map)** | SPL | MTT (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NEAT R0 (c) 12 quạt** | **66.7%** [58–80] | 51.3% [44–60] | **59.0%** [51–70] | 40.7% / 40.7 | 0.484 | 53.9 |
| NEAT R0 (e) 32 quạt | 48.7% [36–64] | 42.0% [30–50] | 45.3% [33–57] | 53.3% / 53.3 | 0.403 | 55.6 |
| NEAT M5 (c) 12 quạt | 51.3% [38–62] | 56.7% [38–74] | 54.0% [38–68] | 45.0% / 45.0 | 0.527 | 43.8 |
| NEAT LNS (c) *(Lehman)* | 31.3% [14–46] | 32.0% [16–44] | 31.7% [15–45] | 65.3% / 65.3 | 0.291 | 58.2 |
| **GA B1 (c) 12 quạt** | 62.7% [60–68] | 59.3% [56–62] | **61.0%** [60–62] | 39.0% / 39.0 | 0.550 | 41.7 |
| **GA B1 (e) 32 quạt** | **75.3%** [60–86] | **66.0%** [64–68] | **70.7%** [63–75] | **29.3% / 29.3** | **0.623** | **42.6** |
| APF (c) 12 quạt | 20.0% | 28.0% | 24.0% | 0.0% / 0.0 (76% timeout) | 0.234 | 74.5 |

**4 phát hiện khoa học cực kỳ đắt giá từ Giai đoạn 2:**
1. **Nhảy vọt hiệu năng so với robot cũ:** Chuyển sang Waffle Pi + cảm biến hình quạt đẩy NEAT trên Cấp 1–4 từ ~51–55% lên **61,5–63,8%** (riêng Cấp 4 `M5 (c)` đạt **51,3%**, cao nhất trong các nhánh NEAT!), và đẩy BARN khi học trực tiếp lên **66,7%** (`test_barn`, cao hơn mức `52,0%` của robot cũ và `24–28%` khi zero-shot).
2. **Tương tác giữa số chiều cảm biến và kiến trúc (12 quạt vs 32 quạt `e32`):**
   - Với **NEAT**, tăng từ 15 lên 35 đầu vào (`e32`) làm **giảm SR** ở cả P1 (`59% → 45,3%`) lẫn P2 (`61,5% → 55,2%`), vì không gian tìm kiếm cấu trúc ban đầu $35 \times 2$ quá rộng cho ngân sách 150 thế hệ.
   - Với **GA B1 cố định**, tăng lên 32 quạt trên BARN (P1) lại giúp **vọt lên 70,7%** (`test_barn` **75,3%**, CR giảm còn **29,3%**) nhờ mật độ phân giải cao phía trước.
3. **Trên Waffle P2, NEAT vẫn vượt GA ở Zero-Shot BARN:** `NEAT M5 (c)` đạt **28,7%** và `NEAT R0 (c)` đạt **26,0%**, đều cao hơn `GA B1 (c)` (**21,3%**), lặp lại đúng quy luật tổng quát hóa đã kiểm chứng thống kê ở Giai đoạn 1!
4. **Giới hạn hiện tại cần trung thực báo cáo:** Toàn bộ bảng Waffle mới chạy **3 seeds/nhánh** ($p_{\min} = 0{,}10 > 0{,}05$) nên chưa kết luận thống kê ở mức $0{,}05$ — đây chính là bước mở rộng tiếp theo ngay sau khi merge code lên GPU!

---

### 3.3. Tổng kết câu trả lời cho 3 Câu hỏi Nghiên cứu (Slide 6)

- **Q1 (NEAT vs GA cố định cùng ngân sách 180k lượt):**
  - *Trong phân phối (Cấp 1–4 & học trực tiếp BARN):* Dưới hàm fitness Geodesic đã làm mượt, `GA B1` tối ưu trọng số cố định nhanh hơn (`58,1%` vs `51,7%`, Cấp 4 `45%` vs `10%`, $p_{\text{Holm}} = 0{,}0044$ ở 10 seeds; trên Waffle: `67,0%` vs `63,8%` ở P2 và `70,7%` vs `59,0%` ở P1).
  - *Tổng quát hóa ngoài phân phối & độ gọn mạng:* **`R0` (NEAT) vượt `GA B1` có ý nghĩa thống kê trên BARN Zero-Shot (+8 pp Median, $p_{\text{Perm}} = 0{,}0447$)** với cấu trúc mạng **gọn hơn ~9 lần** (~4 nút, 14,5 kết nối so với 146 tham số), đặc biệt phù hợp vi điều khiển nhúng.
- **Q2 (Novelty Search ở bản đồ ngõ cụt):**
  - Đã chứng minh thuật toán Novelty Search cài hoàn toàn đúng qua bài tái hiện **Lehman–Stanley 20 seeds (18–20/20 vs 0/20)** và đối chứng Euclid (`R0_euclid` 0% → `M5_euclid` 4%).
  - Tuy nhiên, khi chuyển sang **Geodesic Fitness Shaping**, bản thân fitness đã xóa bẫy đánh lừa nên lợi thế tương đối của Novelty thu hẹp (Pure Novelty `M4` kém nhất 34,2%; Hybrid Novelty `M5` không Curriculum trên Waffle đạt kết quả NEAT cao nhất Cấp 1–4: **63,8%**, Cấp 4 **51,3%**; còn `M6` có Curriculum cứng 30 thế hệ/cấp làm giảm Cấp 2).
- **Q3 (Tổng quát hóa sang bản đồ chưa thấy & BARN):**
  - Robot tự sinh chuyển Zero-Shot sang BARN đạt **21–28,7%** (vượt GA 13–21,3%), nhưng thấp hơn nhiều so với khi học trực tiếp BARN (**59,0–66,7%** với NEAT, **70,7%** với GA trên Waffle) do 2 rào cản: khác biệt phân phối trụ dày BARN và điểm mù cảm biến 12 tia điểm.

---

## PHẦN 4 — DÀN Ý 16 SLIDE BÁO CÁO TIẾN ĐỘ & LỜI DẪN THUYẾT TRÌNH

Bộ slide được dựng đúng theo **template chính thức Đại học Bách khoa Hà Nội (HUST)** của `Slide_NEAT.pptx.pdf` (khổ 4:3, dải tiêu đề đỏ đô `#B41826`, bìa chấm bi HUST, chân trang logo HUST) tại file `docs/Slide_BaoCao_TienDo_Nhom3_HUST.pptx`.

| Slide | Tiêu đề Slide | Nội dung hiển thị chính | Gợi ý lời dẫn cho người thuyết trình (~45–60s/slide) |
| :---: | :--- | :--- | :--- |
| **1** | **Bìa HUST** | Bìa chính thức HUST (`ONE LOVE. ONE FUTURE.`) | Chào hội đồng, giới thiệu tên học phần IT4906 và Nhóm 3. |
| **2** | **Trang tiêu đề Báo cáo Tiến độ** | Đề tài, Nhóm 3, thời điểm cập nhật, 2 giai đoạn hợp nhất | Giới thiệu hôm nay nhóm báo cáo tiến độ thực nghiệm đầy đủ sau khi đã hoàn thiện toàn bộ pipeline, kiểm định thống kê và nâng cấp robot thực tế. |
| **3** | **Nội dung trình bày** | 6 mục đánh số đỏ HUST giống slide cũ | Điểm nhanh bố cục 6 phần (~12–15 phút). |
| **4** | **Tiến độ tổng thể so với Slide đề xuất** | Bảng tóm tắt: Đã hoàn thành / Mở rộng vượt kế hoạch / Đang làm tiếp | Nhấn mạnh nhóm bám sát 100% 3 câu hỏi Q1–Q3, bổ sung 10 seeds, nhiễu Gauss, Failure Analysis, đồng thời mở rộng thêm GPU và TurtleBot3 Waffle Pi. |
| **5** | **Hệ thống NEAT, Geodesic Fitness & Sửa lỗi L01–L34** | Sơ đồ luồng kỹ thuật + 5 sửa lỗi lớn (L01, L02, L24, L26, L27) | Giải thích ngắn gọn vì sao bản đầu chỉ đạt 0–1% Cấp 4 và cách Geodesic Shaping (Privileged Training — không gian lận lúc test) giúp gỡ bẫy đánh lừa. |
| **6** | **Bộ dữ liệu 1.602 Bản đồ & Kiểm định chất lượng** | 4 cấp tự sinh + BARN + Lehman; ảnh `01_ban_do_tu_sinh_theo_cap.png`; 1.602/1.602 qua A\* | Nhấn mạnh tường Cấp 3 đã sửa dày 0,20 m nối liền biên, tách tập riêng `maps_barn` 150/50/100 cho thí nghiệm học trực tiếp BARN. |
| **7** | **Giai đoạn 1 — Trả lời Q2: Lehman Maze (20 seeds) & Đối chứng L26** | Bảng Lehman 20/20 vs 0/20 + Bảng Euclid 0% → Novelty 4% → Geodesic 18% | Đây là điểm cộng lớn: vừa chứng minh code Novelty Search chuẩn 100% trên bài báo gốc, vừa giải thích vì sao Geodesic làm giảm tính đánh lừa trên bài 4 cấp. |
| **8** | **Giai đoạn 1 — Benchmark 10 Seeds & Ablation Study** | Chèn trực tiếp biểu đồ cột `docs/benchmark/benchmark_10seeds_SR.png` + bảng tóm tắt kích thước mạng | Trình bày bức tranh toàn cảnh 11 cấu hình ở ngân sách 180.000 lượt; nhấn mạnh mọi thuật toán tiến hóa đều bỏ xa Rule B4 và APF B5. |
| **9** | **Kiểm định Thống kê Mann–Whitney U ($n = 10$ vs $10$)** | Bảng $p_{\text{MWU}}, p_{\text{Holm}}, p_{\text{Perm}}, r$ + 2 ảnh Boxplot (Cấp 4 & BARN Zero-Shot) | Đọc rõ phát hiện trung thực: GA thắng trong phân phối Cấp 4 ($p_{\text{Holm}}=0{,}0044$), nhưng **NEAT R0 thắng ngược trên BARN Zero-Shot (+8 pp, $p_{\text{Perm}}=0{,}0447$) với mạng gọn gấp ~9 lần**. |
| **10** | **Kiểm thử Độ bền Nhiễu Sim-to-Real (Decision #31)** | Chèn ảnh `docs/benchmark/robustness_chart.png` + bảng giữ >98% SR ở 5% LiDAR / 2% trượt bánh | Khẳng định hoàn thành mục "nhiễu Gauss" của slide đề xuất; mạng NEAT siêu gọn rất bền với nhiễu cảm biến. |
| **11** | **Phân tích Thất bại (Failure Mode Analysis)** | Chèn trực tiếp ảnh 3 khung `docs/benchmark/failure_analysis_3_cases.png` + 3 kết luận định lượng | Dẫn chuyện cực mượt sang Giai đoạn 2: 52% thất bại BARN là do điểm mù 12 tia $30^\circ$ làm lọt trụ $0{,}15\text{ m}$ → thôi thúc cải tiến cảm biến & robot! |
| **12** | **Giai đoạn 2 — Cảm biến Hình quạt, TurtleBot3 Waffle Pi & Tăng tốc GPU** | Giải thích trực quan `cast_sectors()` giải tích + động học $(v, \omega)$ OpenCR + bảng tốc độ GPU (157 s → 3,1 s, ~50×, 0 lệch bit) | Trình bày chiều sâu kỹ thuật: cảm biến hình quạt xóa hoàn toàn điểm mù, Waffle mô phỏng sát robot thật, và GPU CuPy (`--fmad=false`) giữ nguyên kết quả từng bit. |
| **13** | **Kết quả Cải tiến: Sector LiDAR 150g & TurtleBot3 Waffle Pi (P1, P2)** | Chèn ảnh `benchmark_waffle_SR.png` + bảng số nổi bật (`Sector 150g` 55,5% CR 5%; Waffle P2 `M5` 63,8%, P1 `R0` 66,7%, `GA(e)` 75,3%) | Nhấn mạnh cú nhảy vọt từ ~51% → **63,8%** Cấp 1–4 và **66,7–75,3%** BARN; đồng thời nêu nhận xét hay về 12 quạt vs 32 quạt (NEAT thích 15-D, GA thích 35-D). |
| **14** | **Trả lời tổng kết 3 Câu hỏi Nghiên cứu (Q1, Q2, Q3)** | 3 hộp tóm tắt sắc nét Q1, Q2, Q3 có số liệu và $p$-value | Đúc kết lại toàn bộ giá trị khoa học để hội đồng dễ chấm điểm theo đúng mục tiêu đề cương. |
| **15** | **Kế hoạch hoàn thiện & Hướng mở rộng (DUnE 3D)** | 4 đầu việc cuối: (1) Merge code 2 nhánh; (2) Chạy đủ 10 seeds Waffle trên RTX 4050; (3) Robustness & Failure Analysis trên Waffle; (4) Tinh chỉnh sang DUnE 3D (đã dựng xong Docker) | Cho thấy nhóm nắm rõ hạn chế hiện tại (Waffle mới 3 seeds) và có lộ trình hoàn thành cực kỳ khả thi. |
| **16** | **Cảm ơn & Trao đổi** | Bố cục kết HUST (dải đỏ trái) + 3 câu hỏi xin góp ý hội đồng + lệnh Demo trực tiếp | Chuyển sang phần chạy demo Pygame (`scripts/demo.py` hoặc backup `output/demo/demo.gif`) và trả lời Q&A. |

---

## PHẦN 5 — NGÂN HÀNG 10 CÂU HỎI PHẢN BIỆN TRỌNG TÂM

1. ***"GA B1 mạng cố định cao hơn NEAT ở Cấp 4 và học BARN, vậy dùng NEAT có lợi gì?"***
   → Ba ý sắc bén: (1) Ở kiểm định 10 seeds, **NEAT `R0` thắng ngược `GA B1` +8 pp trên BARN Zero-Shot ($p_{\text{Perm}} = 0{,}0447$)** — chứng tỏ GA dễ quá khớp phân phối huấn luyện; (2) Mạng NEAT chỉ có trung vị **~4 nút, 14,5 kết nối**, gọn gấp **~9 lần** so với 146 tham số của GA, chạy cực nhẹ trên chip nhúng; (3) Trên Waffle P2, NEAT (`M5` 28,7%, `R0` 26,0%) tiếp tục cao hơn GA (21,3%) ở BARN Zero-Shot.
2. ***"Novelty Search không vượt hẳn NEAT thường ở bài 4 cấp, có phải nhóm code sai Novelty không?"***
   → Trả lời ngay bằng **Thực nghiệm 1A (`lehman_maze/`)**: dùng đúng `neat-python` và cấu hình của nhóm, Novelty Search giải **18–20/20** mê cung khó Lehman trong khi Fitness chỉ giải **0/20**. Nguyên nhân ở bài 4 cấp là hàm **Geodesic Shaping** đã xóa cực tiểu đánh lừa (minh chứng ở Thực nghiệm 1B: dùng Euclid thì `R0` chết 0% còn `M5` thoát được 4%).
3. ***"Dùng trường Geodesic (Dijkstra) khi train có phải là 'gian lận' biết trước bản đồ không?"***
   → Không. Đây là kỹ thuật **Privileged Training / Reward Shaping** chuẩn mực: Geodesic chỉ là giám khảo chấm điểm khi luyện; lúc test trên 250+ bản đồ, mạng nơ-ron hoàn toàn không nhận trường Geodesic hay bản đồ, chỉ đọc LiDAR cục bộ.
4. ***"Cảm biến hình quạt giải tích `cast_sectors()` khác gì bắn nhiều tia con (sub-rays)?"***
   → Bắn 7 tia con là xấp xỉ rời rạc (tốn $7\times$ tính toán giao cắt tia và vẫn còn khe rất nhỏ giữa 2 tia con), còn `cast_sectors()` tính giải tích trực tiếp khoảng cách nhỏ nhất từ robot tới mọi điểm của đoạn thẳng nằm trong cung đóng $[\theta_i - \frac{\pi}{N}, \theta_i + \frac{\pi}{N}]$ — tương đương **vô số tia**, không bỏ sót vật cản mảnh và chạy GPU rất nhanh.
5. ***"Tại sao tăng lên 32 quạt (`e32`) lại giúp GA B1 tăng vọt (61% → 70,7%) nhưng làm NEAT giảm (59% → 45,3%)?"***
   → Vì NEAT phải tiến hóa đồng thời cấu trúc từ 0 nút ẩn trên không gian kết nối đầu vào lớn gấp 2,3 lần ($35 \times 2$ cạnh thay vì $15 \times 2$), nên trong ngân sách 150 thế hệ khó tinh chỉnh đủ trọng số; ngược lại GA có kiến trúc cố định đầy đủ $35\text{–}8\text{–}2$ nên tận dụng được ngay thông tin độ phân giải góc $9^\circ$ phía trước.
6. ***"Làm sao đảm bảo GPU CuPy không làm sai lệch kết quả tiến hóa so với CPU?"***
   → Kernel CUDA biên dịch với cờ **`--fmad=false`** (tắt gộp nhân–cộng FMA) để làm tròn IEEE-754 float64 khớp hoàn toàn CPU NumPy; bộ kiểm thử độc lập `verify_batch_full.py` xác nhận **0 lệch bit** trên mọi cấp, BARN, Lehman và cả robot Waffle, kèm `startup_check()` tự kiểm trước mỗi lượt chạy.
7. ***"Tại sao kết quả Waffle mới chỉ 3 seeds, chưa đủ 10 seeds như cam kết?"***
   → Trung thực báo cáo: Giai đoạn 1 trên robot gốc đã hoàn thành đủ 10 seeds và kiểm định $p < 0{,}05$. Giai đoạn 2 (TurtleBot3 Waffle Pi) mới hoàn tất 44 lượt chạy đầu tiên (3 seeds/nhánh) để chứng minh tính hiệu quả của việc đổi robot và cảm biến; ngay bước tiếp theo nhóm sẽ dùng engine GPU đã tối ưu để chạy bổ sung lên 10 seeds cho Waffle.
8. ***"Vì sao không trộn chung kết quả robot cũ và Waffle vào 1 bảng so sánh?"***
   → Vì hai robot khác bán kính ($0{,}25$ vs $0{,}2077\text{ m}$), khác vận tốc tối đa ($0{,}50$ vs $0{,}26\text{ m/s}$), khác tầm LiDAR ($3{,}0$ vs $3{,}5\text{ m}$) và số bước ($500$ vs $1.000$). Tách thành 2 giai đoạn giúp so sánh khoa học, minh bạch và đánh giá đúng tác động của từng cải tiến.
9. ***"Trạng thái tích hợp DUnE 3D (Slide 15–16 cũ) hiện ra sao?"***
   → Nhóm đã dựng chạy được môi trường Docker DUnE + tải và kiểm tra bộ BARN 3D, đồng thời bổ sung chỉ số `TC` (Total Collisions) đúng chuẩn DUnE vào mã nguồn 2D. Việc tinh chỉnh genome 2D sang mô phỏng 3D Gazebo là mục tiêu mở rộng cuối cùng sau khi chốt 10 seeds Waffle 2D.
10. ***"Nếu chỉ chạy với cảm biến có nhiễu ngoài đời thật, mạng NEAT 5–15 kết nối có bị hỏng không?"***
    → Thực nghiệm Độ bền Sim-to-Real (Decision #31: 5% nhiễu LiDAR + 2% trượt bánh, 5 lần lặp × 250 bản đồ) cho thấy cả NEAT lẫn GA đều giữ **>98% hiệu năng**, thậm chí nhiễu nhẹ còn giúp thoát các trạng thái dao động cục bộ trên BARN.
