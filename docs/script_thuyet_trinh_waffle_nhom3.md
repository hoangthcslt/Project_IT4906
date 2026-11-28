# Kịch bản thuyết trình — Slide NEAT TurtleBot3 Waffle Pi (Nhóm 3)

> **Tài liệu đi kèm:** `docs/Slide_NEAT_Waffle_CapNhat_Nhom3.pptx` (16 slides, chuẩn template HUST)  
> **Học phần:** Tính toán tiến hóa — IT4906  
> **Nhóm 3:** Nguyễn Đình Hoàng · Nguyễn Quốc Anh · Nguyễn Hoàng Duy · Lương Xuân Tú  
> **Tổng thời lượng dự kiến:** **10 – 12 phút** (cộng 1–2 phút demo Pygame trực tiếp & Q&A)

---

## Bảng phân bổ thời gian & Gợi ý chia người nói (nếu thuyết trình theo nhóm)

| Phần | Slides | Nội dung chính | Thời lượng | Gợi ý chia 2 hoặc 4 người |
| :--- | :---: | :--- | :---: | :--- |
| **Mở đầu & Bài toán** | Slide 1 – 6 | Giới thiệu, bài toán 12 quạt & `(v, ω)`, lý do chọn NEAT, Q1–Q3 | ~3 phút | Thành viên 1 |
| **Phương pháp & Waffle Pi** | Slide 7 – 11 | Pipeline `K = 8`, động học Waffle Pi, NEAT 2.0, Geodesic Fitness, Novelty | ~4 phút | Thành viên 2 |
| **Dữ liệu & Benchmark** | Slide 12 – 14 | Giao thức P1 (BARN), P2 (Cấp 1–4) và bảng kết quả APF / GA / NEAT | ~3 phút | Thành viên 3 |
| **10 Seeds, Kết luận & Demo** | Slide 15 – 16 | Kiểm định 10 seeds, bền nhiễu, GPU ~50×, kế hoạch cuối kỳ & Demo | ~2 phút | Thành viên 4 |

> **Mẹo khi đọc:** Những dòng trong ngoặc vuông `[...]` là **gợi ý thao tác / chỉ tay lên màn hình** (không đọc thành tiếng). Các cụm **in đậm** là từ khóa cần nhấn giọng chậm và rõ.

---

## SLIDE 1 & 2 — Trang bìa & Giới thiệu đề tài *(~30 giây)*

`[Bắt đầu từ Slide 1, chuyển nhanh sang Slide 2 khi bắt đầu nói]`

> "Em xin kính chào Thầy/Cô và các bạn. Hôm nay em đại diện cho **Nhóm 3** — gồm bốn thành viên: **Nguyễn Đình Hoàng, Nguyễn Quốc Anh, Nguyễn Hoàng Duy và Lương Xuân Tú** — xin trình bày báo cáo tiến độ đồ án học phần Tính toán tiến hóa IT4906 với đề tài: **Điều hướng robot tự hành trong môi trường có vật cản bằng Neuroevolution (NEAT)**."
>
> "So với bản đề xuất đầu kỳ, nhóm em đã nâng cấp toàn bộ hệ thống mô phỏng sang mô hình robot thực tế **TurtleBot3 Waffle Pi**, cập nhật cảm biến hình quạt, hàm fitness theo đường đi thực tế và hoàn thiện benchmark so sánh trên cả bộ bản đồ thực tế BARN lẫn bộ tự sinh."

`[Chuyển sang Slide 3]`

---

## SLIDE 3 — Nội dung trình bày *(~20 giây)*

`[Lướt nhanh 6 mục từ trên xuống dưới, trái sang phải]`

> "Bài trình bày của nhóm gồm **6 phần chính**:
> Thứ nhất là bài toán và lý do chọn NEAT.
> Thứ hai là mục tiêu cùng 3 câu hỏi nghiên cứu Q1 đến Q3.
> Thứ ba là chi tiết phương pháp với mô hình Waffle Pi, thuật toán NEAT 2.0, hàm fitness Geodesic và Novelty Search.
> Thứ tư là dữ liệu và việc tách riêng hai giao thức huấn luyện P1 và P2.
> Thứ năm là kết quả benchmark của Waffle Pi giữa APF, GA và NEAT.
> Và cuối cùng là kiểm chứng thống kê 10 seeds, tăng tốc GPU cùng kế hoạch hoàn thiện cuối kỳ."

`[Chuyển sang Slide 4]`

---

## SLIDE 4 — Bài toán: robot tự tìm đường khi không có bản đồ *(~50 giây)*

`[Chỉ vào hình đấu trường 10 m × 10 m bên phải]`

> "Đầu tiên về bài toán: chúng ta có một robot vi sai hai bánh — cụ thể ở bản cập nhật này là **TurtleBot3 Waffle Pi** — xuất phát từ điểm **S** màu xanh và phải tự tìm đường tới đích **G** màu đỏ trong tối đa **100 giây** mà không va chạm tường hay vật cản."
>
> "Điểm khó của bài toán là robot **hoàn toàn không biết trước bản đồ**. Ở mỗi bước thời gian, robot chỉ nhận hai thông tin cục bộ:
> - Một là **12 chùm tia hình quạt** quét đều 360 độ xung quanh — mỗi quạt rộng 30 độ, tầm đo 3,5 mét. Thay vì dùng 12 tia mảnh như bản đầu kỳ dễ bị lọt qua các trụ hẹp 15 cm, mỗi hình quạt lấy **khoảng cách gần nhất** tới bất kỳ vật cản nào nằm trong quạt đó.
> - Hai là khoảng cách tương đối **ρ** và góc lệch tới đích qua **sin φ, cos φ**."
>
> "Đầu ra của mạng nơ-ron cũng được đổi từ vận tốc từng bánh sang hai lệnh điều khiển tự nhiên hơn là **tốc độ tiến v** (chỉ tiến, không lùi) và **tốc độ quay ω**."
>
> "Vì không có đáp án mẫu cho từng bước mà chỉ chấm được điểm sau cả lượt chạy, nhóm chọn **tiến hóa mạng nơ-ron bằng NEAT** để tìm đồng thời cả cấu trúc lẫn trọng số cho bộ điều khiển."

`[Chuyển sang Slide 5]`

---

## SLIDE 5 — Vì sao chọn Neuroevolution và NEAT? *(~45 giây)*

`[Chỉ qua bảng so sánh ở trên, dừng ở hàng màu xanh lá]`

> "Tại sao nhóm chọn NEAT thay vì các hướng tiếp cận khác? Trên bảng là so sánh ngắn gọn 4 nhóm phương pháp:
> - **Trường thế nhân tạo APF** tuy nhanh nhưng phải chỉnh tay lực hút–đẩy và bị **kẹt 100%** ở hành lang dài hay bẫy chữ U; nhóm dùng làm baseline không học.
> - **GA mạng cố định** thì phải đoán trước kiến trúc và tối ưu lượng tham số cố định lớn; đây là baseline chính để so trực tiếp với NEAT.
> - **Học tăng cường sâu như PPO hay SAC** đòi hỏi thiết kế thưởng dày từng bước và tinh chỉnh nhiều siêu tham số."
>
> `[Chỉ xuống 3 thẻ bên dưới]`
>
> "Trong khi đó, **NEAT** hội tụ 3 ưu điểm rất hợp với học phần này: không phải đoán trước kiến trúc — bắt đầu từ 0 nút ẩn nên mạng sinh ra rất gọn, dễ nạp lên robot thật; áp dụng đủ các trụ cột của Tính toán tiến hóa gồm mã hóa lịch sử, lai ghép, đột biến cấu trúc và phân loài; và dễ kết hợp với Geodesic Fitness lẫn Novelty Search để vượt bẫy ngõ cụt. Nhược điểm lớn nhất là tốn lượt mô phỏng thì nhóm đã giải quyết bằng **tăng tốc GPU gấp khoảng 50 lần**."

`[Chuyển sang Slide 6]`

---

## SLIDE 6 — Mục tiêu, Câu hỏi nghiên cứu và Phạm vi *(~45 giây)*

`[Chỉ lần lượt Q1, Q2, Q3 bên trái]`

> "Toàn bộ thực nghiệm của nhóm xoay quanh **3 câu hỏi nghiên cứu**:
> - **Q1:** Với cùng một ngân sách công bằng là **180.000 lượt đánh giá**, NEAT có vượt trội hơn GA mạng cố định không?
> - **Q2:** Trên các bản đồ có ngõ cụt đánh lừa, Novelty Search có thực sự vượt qua fitness khoảng cách thẳng hay không?
> - **Q3:** Bộ điều khiển học trên bản đồ tự sinh có tổng quát hóa được sang tập thực tế **BARN**, và kết quả sẽ thế nào nếu cho học trực tiếp trên BARN?"
>
> `[Chỉ nhanh vào khung xanh dưới trái và khung xám bên phải]`
>
> "Nhóm đánh giá theo 5 chỉ số chuẩn gồm tỉ lệ tới đích **SR**, tỉ lệ va chạm **CR**, tổng số va chạm **TC**, độ hiệu quả quãng đường **SPL** và thời gian tới đích **MTT**, kết hợp kiểm định phi tham số Mann–Whitney U và Permutation. Đến hiện tại, nhóm đã hoàn thiện toàn bộ môi trường 2D, cả robot đĩa gốc lẫn TurtleBot3 Waffle Pi, cảm biến 12 và 32 quạt, nhiễu Gauss và đánh giá GPU trùng khớp từng bit."

`[Chuyển sang Slide 7]`

---

## SLIDE 7 — Tổng quan cách làm *(~50 giây)*

`[Chỉ theo chiều mũi tên từ trái sang phải ở hàng trên, dừng nhấn vào ô màu vàng "Đánh giá quần thể"]`

> "Đây là luồng thực hiện tổng thể của hệ thống. Từ hai bộ bản đồ độc lập — **P1 chỉ học BARN** và **P2 chỉ học Cấp 1 đến 4** — bản đồ được đưa vào môi trường 2D chuẩn Gymnasium mô phỏng robot TurtleBot3 Waffle Pi."
>
> "Điểm cập nhật quan trọng ở bước **Đánh giá quần thể** màu vàng: thay vì chỉ chạy 4 bản đồ như thiết kế ban đầu, mỗi cá thể ở từng thế hệ đều được đánh giá trên **`K = 8` bản đồ dùng chung** cho cả quần thể để giảm nhiễu khi xếp hạng. Quá trình lặp **150 thế hệ** với 150 cá thể, tương đương **180.000 lượt đánh giá**, và toàn bộ vòng đánh giá này được tăng tốc bằng Batch CPU và GPU CuPy."
>
> `[Chỉ xuống hàng dưới]`
>
> "Trong quá trình tiến hóa, hệ thống có thể kết hợp **Novelty Search** trên các bản đồ probe cố định. Cứ mỗi 10 thế hệ, cá thể tốt nhất được chọn lại trên **tập Validation** — hoàn toàn không chạm vào tập Test — rồi cuối cùng mới đem champion đi chấm chéo với GA B1 và APF."

`[Chuyển sang Slide 8]`

---

## SLIDE 8 — Mô hình robot TurtleBot3 Waffle Pi & Đầu vào / Đầu ra *(~1 phút 10 giây)*

`[Chỉ vào sơ đồ kỹ thuật robot bên trái]`

> "Sang Slide 8 là chi tiết mô hình robot đã được nâng cấp hoàn toàn theo thông số thật của **TurtleBot3 Waffle Pi** và firmware **OpenCR**."
>
> "Nhìn trên sơ đồ bên trái: thân robot kích thước 28,1 × 30,6 cm nằm **lùi về sau tâm quay 0,064 mét**, nên đĩa va chạm bao quanh tâm thân có bán kính **r = 0,2077 mét**. Cảm biến LiDAR LDS-01 gắn đúng tâm thân với tầm đo 3,5 mét, khoảng cách giữa hai bánh xe là **L = 0,287 mét**."
>
> `[Chỉ vào 3 dòng công thức động học]`
>
> "Về phương trình điều khiển: thay vì xuất trực tiếp vận tốc bánh trái và bánh phải, hai đầu ra của mạng `o1, o2` qua hàm `tanh(2,5z)` sẽ sinh ra lệnh **tốc độ tiến `v_c = 0,26 · max(o1, 0)`** — tức robot không lùi — và **tốc độ quay `ω_c = 1,82 · o2`**. Sau đó hệ thống đổi ngược ra vận tốc hai bánh `v_L, v_R` và **kẹp trần từng bánh ở mức ±0,267 m/s** đúng như giới hạn động cơ thật, rồi mới tính lại `(v, ω)` thực để cập nhật vị trí với bước thời gian `Δt = 0,1 giây`, tối đa **1.000 bước tức 100 giây**."
>
> `[Chỉ sang bảng đầu vào/đầu ra bên phải]`
>
> "Ở phía đầu vào, nhóm thử nghiệm hai cấu hình hình quạt: cấu hình **(c)** gồm **12 quạt đều 30 độ** tạo thành 15 đầu vào, và cấu hình mở rộng **(e)** gồm **32 quạt** — chi tiết là 30 quạt hẹp 9 độ phía trước và 2 quạt 45 độ phía sau — tạo thành 35 đầu vào, kết hợp cùng khoảng cách `ρ` và `sin φ, cos φ`."

`[Chuyển sang Slide 9]`

---

## SLIDE 9 — NEAT: tiến hóa cả cấu trúc lẫn trọng số (Bản Waffle) *(~1 phút 5 giây)*

`[Chỉ vào sơ đồ mạng ở phía trên]`

> "Slide 9 trình bày thuật toán **NEAT** đã được chỉnh lại cho khớp chính xác với mã nguồn nhánh Waffle. Ở thế hệ 0, mạng bắt đầu tối giản hoàn toàn **chưa có nút ẩn** — nối thẳng 15 hoặc 35 đầu vào tới 2 đầu ra là `v_c` và `ω_c`. Qua các thế hệ, đột biến sẽ thêm dần nút ẩn, kết nối mới màu xanh và kết nối hồi quy màu đỏ để robot nhớ trạng thái trước đó."
>
> `[Chỉ lần lượt vào 3 thẻ giữa, nhấn vào thẻ 2 và công thức δ]`
>
> "Có hai điểm quan trọng mà nhóm đã rà soát kỹ từ mã nguồn thư viện **`neat-python 2.0.0`**:
> - Thứ nhất là **công thức phân loài δ** ngay phía dưới. Khác với công thức tách riêng Excess `E` và Disjoint `D` trong bài báo gốc năm 2002 của Stanley, `neat-python 2.0.0` **gộp chung thành một số `D`** và tính khoảng cách trên **cả nút (chênh lệch bias) lẫn cạnh (chênh lệch trọng số và trạng thái bật/tắt)**, với `c_d = 1,0`, `c_w = 0,5` và ngưỡng cùng loài `δ_t = 3,0`.
> - Thứ hai là ở phần **phức tạp hóa dần**, nhóm đã nâng xác suất đột biến cấu trúc từ mức rất nhỏ ban đầu lên **thêm nút 0,10, thêm cạnh 0,50 và xóa 0,10** để mạng kịp phát triển cấu trúc trong ngân sách 150 thế hệ."
>
> `[Lướt nhanh thanh màu hồng phía dưới]`
>
> "Các tham số cố định khác của đợt chạy Waffle gồm quần thể 150, 150 thế hệ, kích hoạt `tanh(2,5z)`, giữ lại 2 cá thể ưu tú mỗi loài và ngưỡng trì trệ loài `stagnation = 20`."

`[Chuyển sang Slide 10]`

---

## SLIDE 10 — Hàm fitness Geodesic cho một lượt chạy (Bản Waffle) *(~55 giây)*

`[Chỉ vào công thức trên cùng và hàng đầu tiên màu xanh lá trong bảng]`

> "Để khắc phục tình trạng robot cứ đâm thẳng vào mặt sau bức tường chữ U khi dùng khoảng cách đường chim bay, nhóm đã thay thành phần tiến độ sang **khoảng cách đường đi ngắn nhất thực tế — Geodesic** tính trước bằng Dijkstra trên lưới 5 cm, với trọng số chính **`w_geo = 10`**."
>
> `[Lướt nhanh các hàng còn lại trong bảng]`
>
> "Các thành phần còn lại giữ vai trò định hình hành vi an toàn và nhanh:
> - Thưởng lớn **+10** khi tâm quay tới cách đích dưới 0,30 mét;
> - Thưởng thêm tối đa **+5** nếu về đích nhanh hơn trần `Tmax = 1.000` bước;
> - Phạt **−2** nếu thân robot bán kính 0,2077 mét va chạm và dừng lượt ngay lập tức;
> - Phạt **−1** tỉ lệ với số bước xoay vòng tại chỗ (khi vận tốc tiến dưới 0,025 m/s mà tốc độ quay lớn hơn 0,5 rad/s);
> - Và cộng hằng số **+3** để điểm fitness luôn dương tối thiểu 0,01 cho `neat-python`, đạt trần **28 điểm**."
>
> `[Chỉ vào hộp Giao thức bên dưới]`
>
> "Em xin nhấn mạnh một điểm tránh hiểu nhầm: **trường Geodesic chỉ dùng duy nhất để chấm điểm lúc huấn luyện**. Còn khi chấm Test, robot hoàn toàn không biết bản đồ và chỉ chạy bằng cảm biến LiDAR cục bộ."

`[Chuyển sang Slide 11]`

---

## SLIDE 11 — Bẫy chữ U & Tìm kiếm mới lạ (Novelty Search) *(~50 giây)*

`[Chỉ vào hộp bên trái]`

> "Bên cạnh Geodesic Fitness, để trả lời câu hỏi Q2 về các bẫy ngõ cụt, nhóm triển khai **Novelty Search lai thích nghi — gọi là M5** và bản thuần **LNS**."
>
> "Ở mỗi thế hệ, hành vi `b(x)` của cá thể được mô tả bằng **vị trí cuối cùng** mà robot đi tới được trên các bản đồ probe cố định. Điểm mới lạ là khoảng cách trung bình tới **15 hàng xóm gần nhất** trong quần thể cộng kho lưu trữ archive. Điểm chọn lọc là tổ hợp tuyến tính giữa fitness và độ mới lạ đã chuẩn hóa theo thang cố định, trong đó hệ số `λ` mặc định là 0,6 nhưng **tự động hạ xuống 0,2** nếu fitness chững lại 5 thế hệ liên tiếp để đẩy quần thể đi khám phá đường mới."
>
> `[Chỉ sang bảng xanh bên phải]`
>
> "Trước khi áp dụng vào bài toán chính, nhóm đã **tái hiện độc lập thí nghiệm Mê cung Khó của Lehman & Stanley (2011)** trên 20 seeds để chắc chắn code chạy đúng. Kết quả màu xanh rất thuyết phục: trong khi fitness khoảng cách thẳng thất bại hoàn toàn **0 trên 20 seeds**, thuật toán Novelty của nhóm giải được **18 đến 20 trên 20 seeds**. Và khi đưa vào Waffle Pi ở Cấp 1–4, M5 đã giúp nâng tỉ lệ vượt bẫy chữ U Cấp 4 lên **51,3%** — cao nhất trong các nhánh NEAT."

`[Chuyển sang Slide 12]`

---

## SLIDE 12 — Dữ liệu & Giao thức P1: Chỉ học trên dataset BARN *(~40 giây)*

`[Chỉ vào ảnh 8 bản đồ BARN bên trái và bảng chia tập bên phải]`

> "Về dữ liệu, theo góp ý của nhóm, tụi em tách rõ thành **hai giao thức độc lập P1 và P2** để đo chính xác cả khả năng học trong miền lẫn tổng quát hóa."
>
> "Trên Slide 12 là **Giao thức P1 — chỉ học trên bộ bản đồ thực tế BARN** của Đại học Texas Austin, đặc trưng bởi các cụm trụ hẹp dày đặc cỡ 15 cm. Nhóm chia thành **150 bản đồ train** để bốc `K = 8` bản đồ mỗi thế hệ, **50 bản đồ val** để chọn champion mỗi 10 thế hệ, và **100 bản đồ test** gồm 50 bản đồ `test_barn` dùng chung với P2 cùng 50 bản đồ `test_barn2` hoàn toàn mới. Ngân sách giữ nguyên 180.000 lượt trên mỗi seed, chạy 3 seeds (0, 1, 2). Mục tiêu của P1 là đo **trần năng lực** của Waffle Pi khi được học trực tiếp trong môi trường thực tế dày đặc."

`[Chuyển sang Slide 13]`

---

## SLIDE 13 — Dữ liệu & Giao thức P2: Chỉ học trên bộ tự sinh Cấp 1–4 *(~40 giây)*

`[Chỉ vào ảnh 4 cấp bản đồ bên trái và bảng bên phải]`

> "Còn trên Slide 13 là **Giao thức P2 — chỉ học trên bộ bản đồ tự sinh Cấp 1 đến Cấp 4**, từ sân trống, vật cản rải rác, hành lang hẹp tường dày 20 cm cho tới bẫy chữ U. Toàn bộ **1.602 bản đồ** trong hệ thống đều đã được kiểm định đi lọt bằng thuật toán A* và không trùng lặp."
>
> "Trong P2, robot học trên **1.000 bản đồ train** (bốc đều 2 bản đồ cho mỗi cấp để đủ `K = 8`), chọn champion trên 100 bản đồ val, và chấm chính thức trên **200 bản đồ test** (50 mỗi cấp). Đặc biệt, champion của P2 còn được mang sang chấm **Zero-Shot trên 50 bản đồ `test_barn`** — tức là robot chưa từng nhìn thấy bản đồ BARN nào lúc huấn luyện — để trả lời trực tiếp câu hỏi Q3 về năng lực tổng quát hóa."

`[Chuyển sang Slide 14]`

---

## SLIDE 14 — Benchmark TurtleBot3 Waffle Pi: P1 (BARN) & P2 (Cấp 1–4) *(~1 phút 15 giây)*

`[Dừng lại kỹ ở slide này; chỉ vào biểu đồ cột bên trên rồi đối chiếu xuống bảng số liệu màu xanh bên dưới]`

> "Slide 14 là **kết quả benchmark chính thức trên TurtleBot3 Waffle Pi** cho cả hai giao thức P1 và P2, so sánh giữa **APF, NEAT R0, NEAT M5 và GA B1** trên 3 seeds."
>
> "Có **4 điểm nổi bật** từ biểu đồ và bảng số liệu này:
> 1. **Thứ nhất, các phương pháp tiến hóa vượt xa hoàn toàn baseline không học APF:** APF chỉ đạt **24,0%** trên BARN và **34,0%** trên Cấp 1–4 — đặc biệt ở bẫy chữ U Cấp 4 APF đạt **0%** vì kẹt hết giờ. Trong khi đó NEAT và GA đều đạt khoảng **59% đến hơn 70%**.
> 2. **Thứ hai, trên P1 học trực tiếp BARN:** khi dùng cùng cảm biến 12 quạt, **NEAT R0 đạt 66,7% trên `test_barn`**, nhỉnh hơn GA B1 là 62,7%; tính chung 100 bản đồ BARN hai bên gần ngang nhau (59,0% so với 61,0%). Khi tăng lên **32 quạt (e)**, GA B1 đạt mức cao nhất **70,7%** (và 75,3% trên `test_barn`), trong khi NEAT với 35 đầu vào lại khó tối ưu hơn trong 150 thế hệ.
> 3. **Thứ ba, trên P2 học Cấp 1–4:** việc bổ sung Novelty lai ở **NEAT M5** phát huy tác dụng rõ rệt — kéo tỉ lệ vượt bẫy chữ U Cấp 4 từ 34,7% lên **51,3%**, ngang bằng GA B1 12 quạt, và đạt trung bình **63,8%** (chỉ kém GA B1 67,0% một khoảng nhỏ).
> 4. **Thứ tư, về tổng quát hóa Zero-Shot sang BARN (cột cuối cùng):** **NEAT M5 đạt 28,7% và NEAT R0 đạt 26,0%**, đều **vượt trội GA B1 12 quạt (21,3%)** và bỏ rất xa GA B1 32 quạt (tụt xuống chỉ còn **9,3%** do học quá khớp vào 35 chiều cảm biến)."

`[Chuyển sang Slide 15]`

---

## SLIDE 15 — Kiểm chứng 10 Seeds, Độ bền nhiễu & Kế hoạch tiếp theo *(~50 giây)*

`[Chỉ vào 2 thẻ phía trên trước]`

> "Do đợt chạy Waffle hiện mới có 3 seeds nên kiểm định hoán vị chưa thể cho `p` nhỏ hơn 0,05. Tuy nhiên, xu hướng trên hoàn toàn khớp với **đợt kiểm chứng 10 seeds trên robot gốc** mà nhóm đã hoàn tất: GA B1 có lợi thế thống kê trên bài toán trong miền Cấp 4 (`p = 0,004`), còn **NEAT R0 thắng có ý nghĩa thống kê trên BARN Zero-Shot** (`21%` so với `13%`, `p = 0,045`) trong khi cấu trúc mạng gọn hơn khoảng **9 lần** — chỉ khoảng 15 kết nối so với 146 tham số của GA."
>
> "Ngoài ra, nhóm cũng đã kiểm thử **độ bền nhiễu Sim-to-Real** với 5% nhiễu LiDAR và 2% trượt bánh thì bộ điều khiển vẫn **giữ trên 98% SR**; toàn bộ mã nguồn của nhóm đã hợp nhất về một repository duy nhất, chạy **GPU CuPy nhanh hơn ~50 lần** và khớp từng bit với CPU."
>
> `[Chỉ xuống khung xanh Kế hoạch chốt cuối kỳ]`
>
> "Từ nay đến lúc nộp cuối kỳ, nhóm sẽ tập trung vào 3 bước rõ ràng:
> - **Bước 1:** tận dụng GPU RTX 4050 để mở rộng benchmark Waffle Pi từ 3 lên **10 seeds**, chốt kiểm định thống kê `p < 0,05`.
> - **Bước 2:** chạy đánh giá độ bền nhiễu và phân tích chế độ lỗi trực tiếp trên các champion Waffle Pi.
> - **Bước 3:** hoàn thiện báo cáo Word/PDF chuẩn HUST và mở rộng thử nghiệm sang môi trường 3D DUnE đã dựng sẵn Docker."

`[Chuyển sang Slide 16]`

---

## SLIDE 16 — Cảm ơn & Demo trực tiếp *(~20 giây)*

> "Phần trình bày của Nhóm 3 đến đây là hết. Nhóm rất mong nhận được góp ý của Thầy/Cô về cấu hình TurtleBot3 Waffle Pi, cách tách hai giao thức P1/P2 và thứ tự ưu tiên mở rộng 10 seeds trên GPU. Em xin cảm ơn Thầy/Cô đã lắng nghe, và nếu Thầy/Cô cho phép nhóm xin phép bật nhanh demo trực tiếp trên Pygame ạ!"

`[Nếu Thầy/Cô đồng ý: chạy python scripts/demo.py hoặc mở dự phòng output/demo/demo.gif]`

---

## Phụ lục: Bộ 7 câu hỏi Q&A bảo vệ thường gặp & Gợi ý trả lời ngắn gọn

1. **Hỏi: Tại sao trên Slide 9 công thức phân loài khác với công thức $\delta = \frac{c_1 E}{N} + \frac{c_2 D}{N} + c_3 \bar{W}$ trong sách / bài báo Stanley 2002?**
   - **Trả lời:** Vì mã nguồn dự án dùng `neat-python==2.0.0`. Trong `DefaultGenome.distance()`, thư viện không phân biệt gen Excess và Disjoint mà gộp chung thành `D` (hệ số `c_d = 1,0`), đồng thời tính tổng khoảng cách trên **cả tập nút** (chênh lệch bias) **và tập cạnh** (chênh lệch trọng số + khác trạng thái enabled, hệ số `c_w = 0,5`). Nhóm ghi đúng công thức thực thi trong code để đảm bảo trung thực và tái lập được.

2. **Hỏi: Dùng Geodesic Fitness tính từ bản đồ có bị coi là "ăn gian" (data leakage) không?**
   - **Trả lời:** Dạ không ạ. Đây là cơ chế *asymmetric reward shaping* rất phổ biến trong học máy điều khiển (tương tự *privileged critic* trong RL): thông tin bản đồ chỉ dùng **duy nhất ở hàm chấm điểm lúc huấn luyện** để loại bỏ cực tiểu cục bộ sau tường chữ U. Khi suy luận ở tập Val và tập Test, mạng nơ-ron **chỉ nhận 12 (hoặc 32) giá trị LiDAR + góc/khoảng cách tới đích**, hoàn toàn không biết bản đồ.

3. **Hỏi: Tại sao 3 seeds trên Waffle Pi chưa khẳng định được ý nghĩa thống kê ($p < 0{,}05$)?**
   - **Trả lời:** Với kiểm định hoán vị chính xác hai phía giữa 3 seeds và 3 seeds, tổng số cách chia nhãn chỉ là $\binom{6}{3} = 20$, nên mức ý nghĩa nhỏ nhất có thể đạt được kể cả khi 3 seed bên này thắng tuyệt đối cả 3 seed bên kia là $p = 2/20 = 0{,}10$. Vì vậy nhóm mới cần mở rộng lên 10 seeds bằng GPU ở giai đoạn cuối.

4. **Hỏi: Tại sao GA B1 lại thắng NEAT ở P1 với 32 quạt (70,7% vs 45,3%), nhưng lại tụt thảm xuống 9,3% trên BARN Zero-Shot ở P2?**
   - **Trả lời:** GA B1 dùng mạng cố định `35-8-2` có sẵn gần 300 trọng số nên khai thác nhanh 35 chiều cảm biến khi học trực tiếp trên BARN (P1); tuy nhiên chính dung lượng lớn này khiến nó dễ **học thuộc phân phối vật cản** của Cấp 1–4 nên khi sang môi trường lạ BARN (Zero-Shot ở P2) bị tụt xuống 9,3%. Ngược lại, NEAT bắt đầu từ 0 nút ẩn, tiến hóa mạng rất gọn nên khái quát hóa tốt hơn nhiều (NEAT M5 đạt 28,7%).

5. **Hỏi: Tại sao APF có tỉ lệ va chạm CR = 0% nhưng SR vẫn rất thấp (24% trên BARN, 0% ở Cấp 4)?**
   - **Trả lời:** Lực đẩy của APF quanh vật cản giữ cho robot không đâm tường (`TC = 0`), nhưng ở hành lang hẹp (Cấp 3), bẫy chữ U (Cấp 4) và khe trụ dày (BARN), lực hút về đích và lực đẩy từ tường triệt tiêu nhau tạo **cực tiểu cục bộ**, làm robot đứng yên hoặc lắc qua lại cho đến hết 1.000 bước (76% hết giờ ở BARN và 100% hết giờ ở Cấp 3–4).

6. **Hỏi: Tại sao chuyển sang cảm biến hình quạt (12 quạt 30°) lại quan trọng hơn 12 tia mảnh?**
   - **Trả lời:** Trên BARN có nhiều trụ cản rất nhỏ (đường kính ~0,15 m). Với 12 tia điểm cách nhau 30°, ở khoảng cách 1–2 mét khe hở giữa hai tia lên tới 0,5–1,0 mét nên tia dễ **quét lọt qua trụ** làm robot tưởng phía trước trống và đâm thẳng. Cảm biến hình quạt lấy khoảng cách gần nhất trong toàn bộ cung 30° nên không bao giờ bỏ sót vật cản nhỏ.

7. **Hỏi: Tăng tốc GPU CuPy ~50× có làm sai lệch kết quả tiến hóa so với CPU không?**
   - **Trả lời:** Dạ không ạ. Nhóm biên dịch kernel CUDA với cờ `--fmad=false` để tắt phép nhân-cộng gộp (FMA) và giữ đúng thứ tự cộng dấu phẩy động chuẩn Python 3.13 (`Neumaier sum`). Toàn bộ bộ kiểm thử tự động `test_batch_backend.py` (16/16 test) và `test_waffle.py` (40/40 test) đều đạt **0 lệch bit** giữa CPU, Batch NumPy và GPU CuPy.
