# Checklist: Phân Cụm và Ứng Dụng

* **Bài báo lựa chọn:** *GBCT: An Efficient and Adaptive Granular-Ball Clustering Algorithm for Complex Data* (Shuyin Xia et al.)
* **Yêu cầu chung:** Không sao chép văn bản hay mã nguồn từ bài báo gốc (kể cả repo công khai của tác giả), chỉ dùng để đối chiếu. Mọi công thức toán học trong báo cáo phải dùng chuẩn LaTeX, hình vẽ tự vẽ lại hoàn toàn.

---

## Giai đoạn 1: Khởi tạo & Quản lý Dự án
- [x] **Đăng ký bài báo:** Xác nhận đăng ký bài báo GBCT với giảng viên (đảm bảo không trùng với các nhóm khác).
- [x] **Thiết lập GitHub Repository:** Tạo một public repository theo cấu trúc thư mục chuẩn:
  - [x] Thư mục `paper/` chứa bản PDF bài báo gốc (`paper.pdf`).
  - [x] Thư mục `src/` chứa mã nguồn cài đặt (`model.py`, `utils.py`, `metrics.py`, `data.py`).
  - [x] Thư mục `notebooks/` chứa các file thực nghiệm viết bằng **marimo**.
  - [x] Thư mục `data/` (nếu dữ liệu lớn thì host lên Hugging Face hoặc Kaggle và gắn link).
  - [x] File `requirements.txt` liệt kê đầy đủ thư viện (Python >= 3.9, `numpy`, `scipy`, `scikit-learn`, `marimo`, `wandb`, v.v.).
- [ ] **Thiết lập công cụ theo dõi & chia sẻ:**
  - [ ] Tạo tài khoản và project công khai trên **Weights & Biases (W&B)** để log toàn bộ quá trình thực nghiệm.
  - [ ] Tạo tài khoản trên **Molab** (`molab.marimo.io`) để host các marimo notebook.
- [ ] **Phân công công việc:** Thống nhất bảng phân công nhiệm vụ cụ thể cho từng thành viên trong nhóm.

---

## Giai đoạn 2: Đọc hiểu & Phân tích Bài báo (Phần A - 45% điểm)
*Lưu ý: Diễn đạt hoàn toàn bằng ngôn ngữ của nhóm, giữ nguyên thuật ngữ tiếng Anh lần đầu kèm chú thích tiếng Việt.*

### 1. Bối cảnh và động lực nghiên cứu (10%)
- [ ] **Vấn đề giải quyết:** Trình bày bài toán phân cụm trên dữ liệu phức tạp (phi cầu, nhiễu, chồng lấn) và tầm quan trọng của cơ chế nhận thức "ưu tiên toàn cục" (*global precedence*) của não bộ con người thông qua ví dụ thực tế trực quan.
- [ ] **Hạn chế của các phương pháp tiền nhiệm:** Phân tích ít nhất 2 phương pháp trước đó được đề cập trong bài (ví dụ: *K-Means*, *DBSCAN*, *Density Peaks (DP)*, *Spectral Clustering (SC)*, *Agglomerative Clustering (AC)*, hoặc *GBCT old*). Với mỗi phương pháp cần làm rõ:
  - [ ] Ý tưởng cốt lõi.
  - [ ] Hạn chế kỹ thuật (nhạy cảm tham số, không nhận diện được cụm phi cầu, độ phức tạp tính toán cao $O(n^2)$ hoặc $O(n^3)$, xử lý kém dữ liệu chồng lấn/nhiễu).
  - [ ] Tại sao hạn chế đó gây bất cập trong thực tế.
- [ ] **Đóng góp chính (Contributions):** Liệt kê và phân loại rõ ràng thành 3 nhóm:
  - [ ] *Đóng góp lý thuyết:* Mô hình hóa toán học việc tính toán hạt cầu (*Granular-ball computing*), chỉ ra nhược điểm của phương pháp chia trọng số hạt cầu con trong *GBCT old*.
  - [ ] *Đóng góp kỹ thuật:* Đề xuất độ đo tính nhất quán tâm (*center consistency* - $con_{GB}$), quy trình chia hai giai đoạn (chia thô $\sqrt{n}$ và chia tinh nhị phân), khoảng cách biên (*boundary distance*), và thuật toán hợp nhất 3 vòng kèm lọc hạt cầu nhiễu (mật độ $< 0.2 \times$ mật độ trung bình), cũng như phiên bản *Adaptive GBCT* tự động tìm số cụm $K$.
  - [ ] *Đóng góp thực nghiệm:* Chứng minh hiệu quả, tốc độ và khả năng kháng nhiễu vượt trội trên 15 tập dữ liệu tổng hợp, 3 tập UCI thực tế, 4 tập chồng lấn và 6 tập dữ liệu nhiễu.

### 2. Phương pháp đề xuất (20%)
- [ ] **Ký hiệu và bài toán hình thức:** Hệ thống hóa toàn bộ ký hiệu toán học nhất quán ($D, P_i, n, d, GB_j, m, c, r, r_{ave}, \rho_{GB}, ave\rho_{GB}, max\rho_{GB}, con_{GB}, Dist_{raw}, Dist, Sim, \delta, K$). Phát biểu bài toán tối ưu hóa của Granular-ball computing (Phương trình 1).
- [ ] **Kiến trúc và pipeline tổng thể:** Tự vẽ lại sơ đồ luồng hoạt động tổng thể của GBCT (từ tập dữ liệu ban đầu $\rightarrow$ chia thô $\sqrt{n}$ $\rightarrow$ lặp chia tinh dựa trên ngưỡng $con_{GB} < 70\%$ $\rightarrow$ lọc nhiễu & hợp nhất 3 vòng $\rightarrow$ gán nhãn nhiễu $\rightarrow$ $K$ cụm đầu ra) bằng TikZ hoặc công cụ vẽ sơ đồ. Mô tả chi tiết luồng dữ liệu.
- [ ] **Phân tích các thành phần kỹ thuật:** Với mỗi module (Khởi tạo hạt cầu thô, Độ đo nhất quán tâm & Chia tinh thích nghi, Lọc hạt cầu nhiễu, Tính khoảng cách biên & Hợp nhất cụm 3 vòng, Cơ chế Adaptive tìm $K$), trả lời đủ 3 ý:
  - [ ] Thành phần này làm gì?
  - [ ] Tại sao cần thành phần này (so với cách làm truyền thống hoặc *GBCT old*)?
  - [ ] Hoạt động toán học như thế nào? (Đánh số đầy đủ mọi công thức và giải thích từng biến).
- [ ] **Tính chất lý thuyết:** Trình bày và giải thích trực quan ý nghĩa của các định nghĩa (Định nghĩa 1 đến 4) và lập luận lý thuyết chứng minh tại sao việc dùng trọng số hạt cầu con (*GBCT old*) gây chia quá mức (*over-splitting*) hoặc hội tụ sớm (*premature convergence*).
- [ ] **Phân tích độ phức tạp:** Trình bày chi tiết cách tính độ phức tạp thời gian của giai đoạn chia ($O(n^{1.5})$) và giai đoạn hợp nhất ($O(m^2 \log m)$), tổng hợp thành $O(n^{3/2} + m^2 \log m)$ và lập bảng so sánh với các thuật toán nền (*KM, DBSCAN, HCDC, DP, AC, SC, GBDP, GBSC, GBCT old*).

### 3. Phân tích phê bình bài báo (15%)
- [ ] **Điểm mạnh (ít nhất 3 điểm):** Phân tích có dẫn chứng lý thuyết/thực nghiệm từ bài báo (ví dụ: tốc độ nhanh nhờ giảm từ $n$ điểm xuống $m$ hạt cầu; khả năng kháng nhiễu tự nhiên ở mức hạt thô; xử lý tốt cả cụm phi cầu lẫn cụm chồng lấn; ít siêu tham số).
- [ ] **Hạn chế và điểm yếu (ít nhất 2 điểm):** Đưa ra góc nhìn phản biện (ví dụ: phụ thuộc vào K-Means ở bước chia thô $\sqrt{n}$ nên kết quả có thể dao động do khởi tạo ngẫu nhiên; ngưỡng nhất quán tâm $70\%$ và ngưỡng nhiễu $0.2$ mang tính kinh nghiệm/heuristic; hiệu năng giảm sút trên một số tập dữ liệu thực tế chiều cao như *mushroom* hoặc dữ liệu phức tạp như tập *C*).
- [ ] **Giả định tiềm ẩn:** Chỉ ra các giả định ngầm của GBCT (ví dụ: sử dụng chuẩn $L_2$ Euclidean nên giả định không gian đẳng hướng; giả định dữ liệu phân bố đủ đồng đều bên trong từng hạt cầu con; giả định khoảng cách liên cụm lớn hơn hẳn khoảng cách nội cụm ở bản *Adaptive GBCT*) và đánh giá tính hợp lý trong thực tế.
- [ ] **Hướng phát triển tiếp theo (ít nhất 2 hướng):** Đề xuất hướng mở rộng khả thi (ví dụ: thay thế chuẩn $L_2$ bằng khoảng cách phi Euclidean hoặc Kernel cho dữ liệu phi tuyến/chiều cao; kết hợp GBCT với Deep Autoencoder/Representation Learning để phân cụm ảnh hoặc văn bản; cải tiến bước khởi tạo $\sqrt{n}$ bằng K-Means++ hoặc thuật toán phân hoạch tất định).

---

## Giai đoạn 3: Lập trình & Tái hiện Thực nghiệm (Phần B - 50% điểm)
*Lưu ý: Cài đặt từ đầu bằng Python >= 3.9, cố định `random_state`, viết đầy đủ docstring cho mọi hàm quan trọng. Mỗi thực nghiệm tách thành một notebook **marimo** riêng biệt.*

### 1. Xây dựng thư viện lõi (`src/`)
- [ ] **`src/model.py`:** Tự cài đặt thuật toán **GBCT** từ đầu dựa trên Algorithm 1 và Algorithm 2 (bao gồm cả tùy chọn phiên bản *Adaptive GBCT* tự tìm $K$ nếu cần).
- [ ] **`src/metrics.py`:** Cài đặt đầy đủ ít nhất 3 độ đo đánh giá phân cụm theo quy định:
  - [ ] Độ đo có nhãn thật: **ACC** (có thuật toán *Hungarian matching* / `scipy.optimize.linear_sum_assignment`), **NMI**, và **ARI**.
  - [ ] Độ đo không nhãn (bổ sung để phân tích sâu): **Silhouette Score**, **Davies-Bouldin Index**, hoặc **Calinski-Harabasz Index**.
- [ ] **`src/data.py` & `src/utils.py`:** Viết hàm tải dữ liệu (từ Hugging Face/Kaggle hoặc sinh dữ liệu tổng hợp/tải UCI), chuẩn hóa dữ liệu, cố định seed và vẽ biểu đồ trực quan hóa các hạt cầu (*granular-balls*) và kết quả phân cụm.

### 2. Thực hiện các Notebook Thực nghiệm (`notebooks/`)
- [ ] **Notebook 1 (`01_main_experiments.py`) - Tái hiện kết quả chính (20%):**
  - [ ] Chuẩn bị dữ liệu theo phạm vi đã chọn (ví dụ: các tập dữ liệu tổng hợp A–O, tập thực tế UCI như *cell*, *soybean*, *mushroom*, tập *overlap1–4* và *noise1–6*).
  - [ ] Chạy GBCT và các thuật toán đối chứng (*KM, DBSCAN, SC, AC...*) với tham số tương ứng trong Bảng V.
  - [ ] Log toàn bộ kết quả, thời gian chạy và biểu đồ lên **W&B**.
  - [ ] Lập bảng so sánh kết quả của nhóm với số liệu báo cáo trong bài báo (Bảng IV, VI, VII, VIII) và **tính độ lệch tương đối (%)** cho từng chỉ số.
  - [ ] **Phân tích sai lệch:** Giải thích chi tiết nguyên nhân nếu kết quả có sự chênh lệch (do khởi tạo ngẫu nhiên của K-Means bước đầu, cách xử lý chuẩn hóa dữ liệu đầu vào chưa nêu rõ trong bài, khác biệt phiên bản thư viện, hoặc đối chiếu với mã nguồn gốc của tác giả nếu có).
- [ ] **Notebook 2 (`02_ablation_study.py`) - Ablation Study tự thiết kế (15%):**
  - [ ] Thiết kế ít nhất 1 thực nghiệm ablation không có trong bài báo gốc để kiểm chứng vai trò của từng thành phần kỹ thuật. Gợi ý các phương án có thể thực hiện:
    - *Phương án A:* Thay đổi ngưỡng nhất quán tâm $con_{GB}$ (ví dụ: thử các mức $50\%, 60\%, 70\%, 80\%, 90\%$) để kiểm chứng tính nhạy cảm và sự đánh đổi giữa độ chính xác với thời gian chạy.
    - *Phương án B:* Bỏ bước lọc hạt cầu nhiễu (ngưỡng mật độ $< 0.2 \times$ trung bình) và thử nghiệm trên các tập *noise1–6* để chứng minh vai trò kháng nhiễu.
    - *Phương án C:* Thay đổi số lượng hạt cầu khởi tạo thô (so sánh $\sqrt{n}$ với $n/10$ hoặc bỏ qua bước chia thô, chia trực tiếp từ 1 hạt cầu lớn ban đầu) để kiểm chứng thời gian và chất lượng chia.
  - [ ] Log kết quả lên W&B, vẽ biểu đồ trực quan và rút ra insight rõ ràng.
- [ ] **Notebook 3 (`03_new_dataset.py`) - Đánh giá trên tập dữ liệu mới (15%):**
  - [ ] Chọn ít nhất 1 tập dữ liệu công khai trên Kaggle hoặc Hugging Face không có trong bài báo gốc (ví dụ: dữ liệu phân cụm hình học phức tạp mới, dữ liệu y tế/sinh học nhiều chiều, hoặc tập đặc trưng ảnh/văn bản đã trích xuất).
  - [ ] Chạy thử nghiệm GBCT và so sánh với các thuật toán nền (*K-Means, DBSCAN, Spectral Clustering, Agglomerative Clustering*) trên ít nhất 3 độ đo (ACC, NMI, ARI, Silhouette...).
  - [ ] Phân tích sâu kết quả: đánh giá khả năng tổng quát hóa của GBCT khi hoạt động ngoài phạm vi dữ liệu của tác giả.

### 3. Kiểm tra chất lượng Code & Nền tảng (5%)
- [ ] Chạy **Run All** sạch lỗi trên toàn bộ các file marimo notebook (`01`, `02`, `03`).
- [ ] Xuất bản (*publish*) tất cả các notebook lên **Molab** và lấy link xem công khai.
- [ ] Kiểm tra lại toàn bộ các run, bảng biểu, biểu đồ đã được đồng bộ công khai trên **W&B**.

---

## Giai đoạn 4: Viết Báo Cáo & Hoàn Thiện Nộp Bài (5%)
- [ ] **Soạn thảo báo cáo định dạng IEEE Conference:**
  - [ ] Sử dụng template chuẩn của IEEE (LaTeX hoặc Word), độ dài **10 đến 15 trang** (không tính tài liệu tham khảo và phụ lục).
  - [ ] Hoàn thiện đầy đủ các chương theo cấu trúc yêu cầu:
    1. *Abstract* (khoảng nửa trang: tóm tắt bài báo, phương pháp cài đặt, kết quả chính).
    2. *Chương 1: Giới thiệu* (Nội dung Bối cảnh & Động lực).
    3. *Chương 2: Phương pháp* (Nội dung Phương pháp đề xuất & Phân tích độ phức tạp).
    4. *Chương 3: Phân tích phê bình* (Điểm mạnh, Hạn chế, Giả định, Hướng phát triển).
    5. *Chương 4: Tái hiện thực nghiệm* (Thiết lập, Bảng so sánh & độ lệch tương đối, Phân tích sai lệch, Ablation study, Tập dữ liệu mới).
    6. *Chương 5: Kết luận* (Tổng kết bài học, khó khăn gặp phải, hướng mở rộng).
    7. *Tài liệu tham khảo* (Bao gồm bài báo GBCT gốc và **ít nhất 5 tài liệu liên quan khác**).
  - [ ] Rà soát quy cách trình bày: Mọi hình vẽ/bảng biểu đều có caption và được tham chiếu trong bài; mọi công thức được đánh số và giải thích ký hiệu; hình vẽ tự vẽ lại không cắt dán từ PDF gốc.
  - [ ] Xuất file báo cáo tên `Report.pdf` và đặt tại thư mục gốc (root) của repository.
- [ ] **Hoàn thiện file `README.md` tại thư mục gốc:**
  - [ ] Thông tin nhóm (Họ tên, MSSV các thành viên).
  - [ ] Bảng phân công công việc chi tiết.
  - [ ] Hướng dẫn cài đặt môi trường và cách chạy mã nguồn / marimo notebook.
  - [ ] Bảng ánh xạ đầy đủ: Tên Notebook $\leftrightarrow$ Link Molab công khai $\leftrightarrow$ Link W&B Experiment tương ứng.
  - [ ] Link tổng của project W&B và link tải dữ liệu lớn (Hugging Face / Kaggle).
- [ ] **Nộp bài & Chuẩn bị Vấn đáp:**
  - [ ] Kiểm tra quyền truy cập public của GitHub repo, các link Molab, link W&B và dữ liệu.
  - [ ] Nộp duy nhất 1 link GitHub repository lên hệ thống Moodle đúng hạn.
  - [ ] Ôn tập toàn bộ công thức, luồng chạy code và kết quả thực nghiệm để sẵn sàng trả lời vấn đáp cuối kỳ.
