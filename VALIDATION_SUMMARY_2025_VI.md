# Tóm tắt Kiểm định Mô hình Độc lập (Independent Model Validation) — Bộ Giám sát Sau Triển khai 2025 (Post-Deployment Monitoring Pack)

Báo cáo này tóm tắt kết quả **Kiểm định mô hình độc lập của Tuyến phòng thủ thứ 2 (2nd-Line Independent Model Validation)** đối với các thẻ điểm tín dụng bán lẻ (retail credit scorecards) năm 2024 đã được đóng băng—**Mô hình 2 (`Combined M3_Bal`)** và **Mô hình 1 (`Auto-Routed 3-Source Modular`)**—được kiểm tra trên **30.000 khoản giải ngân năm 2025 chưa từng sử dụng (unseen originations)**, được chấm điểm hoàn toàn từ các nguồn dữ liệu thô, không chứa nhãn thông qua [`scripts/predict.py`](scripts/predict.py) ([6. Inference_and_Scoring.ipynb](scripts/6.%20Inference_and_Scoring.ipynb)) và được đối chiếu với kết quả thực tế sau 12 tháng trong [7. Independent_Model_Validation.ipynb](scripts/7.%20Independent_Model_Validation.ipynb).

> Để biết đầy đủ phương pháp phát triển mô hình (`NB 1–5`), quy trình làm sạch dữ liệu và cơ sở lựa chọn biến, xem [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) và [DATA_DICTIONARY_SIMPLE.md](DATA_DICTIONARY_SIMPLE.md).

### Bối cảnh cho Người đọc & Các Thuật ngữ Chính Diễn giải Đơn giản

- **Nhóm Giám sát Sau Triển khai 2025 (2025 Post-Deployment Monitoring Cohort):** Bao gồm **30.000 khoản giải ngân bán lẻ đã ghi nhận** trong giai đoạn tháng 1–tháng 12/2025 (`data/future_2025/`), phản ánh diễn biến thực tế của danh mục năm 2025—thu nhập/hạn mức danh nghĩa tăng nhẹ, khối lượng giải ngân qua kênh số/thẻ tín dụng cao hơn, và chu kỳ tín dụng suy yếu nhẹ trong nửa cuối năm 2025 (H2 2025)—được kiểm định khi kết quả 12 tháng đã đủ thời gian quan sát.
- **Biến Mục tiêu & Thang Điểm (Target & Score Scale):** Cả hai mô hình đều dự báo **nợ quá hạn nghiêm trọng trong 12 tháng (`90+ DPD`, `default_12m = 1`)**. Điểm số nguyên càng cao nghĩa là **khách hàng càng an toàn**: điểm **`600`** tương ứng với tỷ lệ cược Tốt:Xấu (Good:Bad odds) `50:1` (PD `1.96%`), và cứ mỗi **`+20` điểm (`PDO = 20`)** thì tỷ lệ cược Tốt:Xấu tăng gấp đôi (xác suất vỡ nợ giảm khoảng một nửa).
- **Các Mô hình & Ba Nguồn Dữ liệu:** **Mô hình 2 (`Combined M3_Bal`)** kết hợp `16` biến từ Thông tin Khách hàng (Customer Info - `S1`), Trung tâm Thông tin Tín dụng CIC (CIC Credit Bureau - `S2`) và Giao dịch Ngân hàng 6 tháng (Bank Transactions - `S3`). **Mô hình 1 (`Auto-Routed Modular`)** duy trì ba thẻ điểm con riêng biệt (`S1`/`S2`/`S3`) và tự động chuyển đổi trọng số khi khách hàng thiếu một nguồn dữ liệu (`Full 15/35/50`, `Thin-File / No CIC 30/0/70`, `New-to-Bank / No Txn 40/60/0`, hoặc `S1_Only`).
- **Hai Mốc So sánh 2024 được Sử dụng:** `2024 Train` (`Jan–Sep 2024`) làm mốc tham chiếu cho độ ổn định quần thể (`PSI`/`CSI`), trong khi `2024 Q4 OOT` (`Oct–Dec 2024`, được giữ lại hoàn toàn không sử dụng trong quá trình huấn luyện) đóng vai trò mốc chuẩn không thiên lệch để đánh giá khả năng xếp hạng (`Gini`/`KS`) và hiệu chuẩn (calibration).

<details>
<summary>Bảng Thuật ngữ Chỉ số & Rủi ro Tín dụng (Nhấn để mở rộng phần định nghĩa diễn giải đơn giản)</summary>

| Thuật ngữ / Chỉ số | Ý nghĩa Diễn giải Đơn giản |
| :--- | :--- |
| **PSI (Chỉ số ổn định quần thể - Population Stability Index)** | Đo lường mức độ dịch chuyển của điểm số tổng thể của khách hàng so với `2024 Train` trên 10 nhóm thập phân vị bằng nhau (`< 0.10` ổn định/Xanh; `0.10–0.25` trung bình/Vàng; `>= 0.25` lớn/Đỏ). |
| **CSI & Dịch chuyển Điểm (Points-Shift)** | **Chỉ số ổn định đặc trưng (Characteristic Stability Index - CSI)** đo lường mức dịch chuyển bên trong từng biến riêng lẻ; **Dịch chuyển Điểm theo Siddiqi (Siddiqi Points-Shift)** quy đổi mức dịch chuyển đó thành số điểm trung bình chính xác tăng hoặc giảm theo từng biến. |
| **Gini & KS có xử lý điểm trùng (Tie-Aware KS)** | Đo lường **khả năng xếp hạng (rank-ordering)** (mức độ điểm cao hơn tách biệt khách hàng không vỡ nợ khỏi khách hàng vỡ nợ): $\text{Gini} = 2\cdot\text{AUC}-1$; **KS** là khoảng cách lớn nhất giữa đường lũy kế Tốt và Xấu, được tính chính xác trên các điểm số nguyên trùng nhau. |
| **Tỷ lệ $E/O$ (Kỳ vọng / Thực tế - Expected / Observed)** | Tỷ lệ giữa PD dự báo trung bình và Tỷ lệ vỡ nợ thực tế (`1.00` = khớp hoàn toàn; **`< 1.00`** nghĩa là số vỡ nợ thực tế vượt dự báo, tức là dự báo thấp hơn thực tế - under-prediction). |
| **Hệ số chặn Hiệu chuẩn ($\alpha$) & Độ dốc Hiệu chuẩn ($\beta$) (Calibration Intercept & Slope)** | Hồi quy logistic chẩn đoán giữa vỡ nợ thực tế và log-odds dự báo: $\beta \approx 1.0$ nghĩa là thứ hạng rủi ro giữa các hạng vẫn ổn định; $\alpha > 0$ với $\beta \approx 1.0$ cho thấy sự dịch chuyển song song ở cấp độ vĩ mô thay vì trọng số biến bị hỏng. |
| **Giá trị `p` Kiểm định Nhị thức (Binomial) & Khoảng tin cậy 95% Jeffreys** | Kiểm định cho từng Hạng rủi ro (Risk Grade `A–F`) xem tỷ lệ vỡ nợ thực tế có khác biệt có ý nghĩa thống kê so với PD dự báo hay không, kèm theo khoảng tin cậy 95% Bayesian Beta chính xác (`Jeffreys`) cho tỷ lệ vỡ nợ thực. |
| **Điểm Brier (Brier Score)** | Sai số bình phương trung bình giữa PD dự báo và kết quả thực tế `0/1` (**càng thấp càng tốt**). |
| **Loại trừ theo Chính sách Nợ xấu Hiện hữu (Active NPL Policy Knockout)** | Khách hàng đang thuộc **Nhóm nợ CIC 3–5** (nợ xấu Dưới tiêu chuẩn/Nghi ngờ/Có khả năng mất vốn tại thời điểm chấm điểm) được tự động gắn cờ `POLICY_DECLINE_NPL` theo chính sách tín dụng của ngân hàng thay vì được xếp hạng cùng với khách hàng lành mạnh. |

</details>

---

## Kết luận Kiểm định Tổng quan (Executive Validation Verdict)

| Kết quả Quản trị | Tóm tắt Kết quả |
| :--- | :--- |
| **Kết luận Tổng thể** | **`CONDITIONALLY APPROVED — FIT FOR USE` (Phê duyệt có điều kiện — Phù hợp để sử dụng) (`8 Green`, `3 Amber`, `0 Red`)** |
| **Độ ổn định & Khả năng xếp hạng** | **Tất cả Xanh (Green):** PSI 10 thập phân vị của Mô hình 2 = **`0.0084`** (`< 0.10`), CSI biến lớn nhất = **`0.0151`**, Gini toàn năm 2025 = **`41.24%`** (vượt mức 2024 Q4 OOT `40.62%`), và tỷ lệ nợ xấu đơn điệu nghiêm ngặt từ `A → F` (`2.00% → 36.51%`). |
| **Theo dõi Hiệu chuẩn (`3 Amber`)** | Tỷ lệ `E/O` của danh mục dịch chuyển từ **`0.862`** (`2025 H1`) xuống **`0.784`** (`2025 H2`, `0.821` cả năm) và kiểm định Nhị thức gắn cờ `5/6` hạng (`B–F`) khi tỷ lệ vỡ nợ H2 2025 tăng lên `8.52%`. Điều quan trọng là **Độ dốc Hiệu chuẩn vẫn ở mức `0.9735` (Xanh)**—xác nhận đây là **sự dịch chuyển song song ở cấp độ vĩ mô**, *không phải* sự đổ vỡ trọng số của thẻ điểm. |
| **Hành động Yêu cầu** | Tiếp tục thẩm định thực tế với cả hai thẻ điểm; duy trì giám sát hàng quý; lên lịch **rà soát hiệu chuẩn lại PD chỉ điều chỉnh hệ số chặn (intercept-only PD recalibration review)** (giữ nguyên toàn bộ điểm số nguyên của thẻ điểm) nếu **`E/O` quý 1/2026 vẫn dưới `0.85`**. |

---

## 1. Kiểm tra Tính Tương đồng khi Vận hành (Production Parity) & Loại trừ theo Chính sách

Trước khi kiểm tra kết quả năm 2025, bộ kiểm định xác minh không có sai lệch nào trong quá trình triển khai chấm điểm và kiểm định ranh giới loại trừ Nợ xấu Hiện hữu (Active NPL):

### Tính Tương đồng khi Triển khai (`scripts/predict.py` so với Notebook Phát triển)
- **Kiểm tra trên Tập Giữ lại Q4 2024 Thô (`NB 6`):** Loại bỏ nhãn mục tiêu khỏi dữ liệu thô `data/*.csv` (`Oct–Dec 2024`) và chạy [`scripts/predict.py`](scripts/predict.py) từ đầu đến cuối (`1.84s` / `13,202` dòng/giây).
- **Khớp Chính xác:** **`23,727 / 23,727` điểm của khách hàng đủ điều kiện theo chính sách khớp với chênh lệch điểm tối đa bằng `0`** cho cả Mô hình 2 và Mô hình 1 Tự động Định tuyến (Auto-Routed), **`601 / 601` trường hợp loại trừ nợ xấu hiện hữu khớp**, và **`0` trường hợp dự phòng trung tính (neutral fallbacks)** bị kích hoạt.
- **Mục đích (Kiểm thử Triển khai / Kiểm thử Chấp nhận Người dùng Chạy Song song - Implementation Testing / Parallel-Run UAT):**
  - *Lý do cần thiết:* Quá trình phát triển trải qua 5 notebook riêng biệt (`NB 1` làm sạch → `NB 2` biến → `NB 3` phân nhóm DP → `NB 4` mô hình hóa → `NB 5` điểm thẻ điểm), trong khi môi trường vận hành chỉ chạy một script độc lập ([`scripts/predict.py`](scripts/predict.py)) trên các tệp CSV thô. Các lỗi chuyển đổi âm thầm (ví dụ: kiểm tra biên nhóm `<` so với `<=`, thiếu bộ lọc `txn_status == "SUCCESS"`, xử lý trùng `bal_end` sai, hoặc nhầm lẫn thu nhập kê khai với thu nhập đã xác minh trong `dti_cic`) có thể làm dịch chuyển điểm số mà không gây lỗi dừng chương trình.
  - *Ý nghĩa của từng chỉ số:* Việc loại bỏ `default_12m`/`max_dpd_12m` chứng minh không phụ thuộc vào nhãn kết quả; `23,727 / 23,727` (chênh lệch điểm tối đa `0`) chứng minh tính tương đồng toán học chính xác với `NB 5`; `601 / 601` xác nhận việc phát hiện loại trừ nợ xấu hiện hữu là giống hệt; `0` dự phòng trung tính xác minh việc ánh xạ chính xác vào `woe_bin_rules.json`; và `13,202` dòng/giây xác nhận tốc độ xử lý theo lô trước khi chấm điểm `2025`.
- **Định nghĩa Dự phòng Trung tính (Neutral Fallbacks):**
  - *Cơ chế an toàn:* Gán cho một biến phần điểm cơ sở trung tính (`WoE = 0`) (`35` điểm/biến trong Mô hình 2; `113` / `94` / `141` điểm trong Mô hình 1 `S1` / `S2` / `S3`, được lưu trong [`scorecard_runtime_config.json`](data/scorecard/scorecard_runtime_config.json)) thay vì dừng chương trình hoặc gán `0` điểm (điều này sẽ phạt khách hàng một cách bất công từ 35 điểm trở lên).
  - *Điều kiện kích hoạt & cảnh báo:* Chỉ kích hoạt khi gặp một hạng mục chưa từng thấy hoặc giá trị rỗng bất thường ở một trong 3 trường KYC bắt buộc không có nhóm `Missing` đã huấn luyện (`age`, `employment_type`, `product_type`), đồng thời tăng `n_neutral_fallbacks` như một cảnh báo sai lệch ETL từ thượng nguồn.

### Chấm điểm theo Lô 2025, Tự động Định tuyến & Kiểm định Loại trừ theo Chính sách
Việc chấm điểm nhóm `30,000` khách hàng năm 2025 chưa từng sử dụng (`2.62s` / `11,443` dòng/giây, `0` dự phòng trung tính) đồng thời đối chiếu với kết quả thực tế `outcomes_2025.csv` xác nhận quy tắc loại trừ theo chính sách tín dụng hoạt động chính xác:

| Trạng thái Chính sách 2025 (`cic_debt_group_current`) | Số Khách hàng | Tỷ trọng | Số Vỡ nợ | Tỷ lệ Vỡ nợ Thực tế | Điểm Trung bình (`M2`) | PD Ngụ ý Trung bình (`M2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ELIGIBLE` (Nhóm nợ 1–2 / Không có CIC)** | 29,184 | 97.28% | 2,326 | **7.97%** | 571.4 | 6.54% |
| **`POLICY_DECLINE_NPL` (`Debt Group >= 3`)** | 816 | 2.72% | 201 | **24.63%** | 538.5 | 16.87% |

> **Tự động Định tuyến Thực tế của Mô hình 1 (`30,000` Khách hàng 2025):** `Full (15/35/50)` định tuyến **`26,348`** (`87.83%`), `Thin-File / No CIC (30/0/70)` định tuyến **`2,023`** (`6.74%`), `New-to-Bank / No Txn (40/60/0)` định tuyến **`1,520`** (`5.07%`), và `Customer Info Only (S1_Only)` định tuyến **`109`** (`0.36%`). Toàn bộ các bước kiểm định tiếp theo dưới đây chỉ đánh giá **`29,184` tài khoản đủ điều kiện theo chính sách**.

<details>
<summary>Các Biện pháp Bảo vệ Chất lượng Dữ liệu & Bối cảnh Danh mục 2025</summary>

- `predict.py` đã tự động làm sạch `95` lượt truy vấn CIC sau thời điểm chụp dữ liệu (post-snapshot), `85` lượt truy vấn CIC trùng lặp, `1,260` giao dịch trùng lặp, `146` thâm niên công tác không hợp lệ, và `49` lỗi nhập đơn vị thu nhập `< 1M` VND trong lô 2025 trước khi phân nhóm.
- Trong năm 2025, tỷ lệ nợ xấu của danh mục tăng dần từ `6.12%` (2024 Train) và `7.27%` (2024 Q4 OOT) lên `7.43%` trong H1 2025 và `8.52%` trong H2 2025, song hành với mức tăng nhẹ thu nhập/hạn mức danh nghĩa và khối lượng giải ngân qua kênh số/thẻ tín dụng cao hơn.

</details>

---

## 2. Thẻ Điểm Giám sát Đèn Giao thông của Tuyến 2 (2nd-Line Traffic-Light Monitoring Scorecard)

Trong Quản lý Rủi ro Mô hình (Model Risk Management - MRM) tại ngân hàng, **hệ thống đèn giao thông Xanh / Vàng / Đỏ (Green / Amber / Red)** chuyển các chỉ số giám sát thống kê thành các hành động quản trị rõ ràng:
- **Xanh (Đạt / Lành mạnh):** Chỉ số nằm trong ngưỡng vận hành bình thường; tiếp tục sử dụng trong môi trường vận hành thực tế với việc giám sát định kỳ hàng quý.
- **Vàng (Cảnh báo sớm / Theo dõi):** Phát hiện sai lệch hoặc chênh lệch PD ở mức trung bình nhưng không có lỗi cấu trúc; mô hình vẫn **phù hợp để sử dụng**, nhưng cần điều tra kỹ hơn và lập kế hoạch hành động (ví dụ: rà soát hiệu chuẩn lại PD chỉ điều chỉnh hệ số chặn nếu chênh lệch kéo dài).
- **Đỏ (Vi phạm / Báo cáo cấp trên):** Suy giảm đáng kể về độ ổn định, khả năng xếp hạng hoặc hiệu chuẩn; yêu cầu báo cáo chính thức lên Ủy ban Rủi ro Mô hình (Model Risk Committee) và thực hiện hiệu chuẩn lại có trọng tâm, áp dụng ghi đè (overrides), hoặc phát triển lại toàn bộ mô hình.

Các ngưỡng tuân theo tiêu chí Kiểm định Rủi ro Mô hình tiêu chuẩn của ngân hàng (`Green` / `Amber` / `Red`):

| Trụ cột | Chỉ số | Mốc chuẩn 2024 Q4 OOT | Thực tế 2025 | Ngưỡng Đèn Giao thông | Trạng thái |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **Độ ổn định (Stability)** | Mô hình 2 — PSI 10 thập phân vị `2025 Full` (so với 2024 Train) | `0.0034` | **`0.0084`** | `< 0.10` Green \| `0.10–0.25` Amber | **Green** |
| **Độ ổn định (Stability)** | Mô hình 2 — PSI 10 thập phân vị `2025 H2` (so với 2024 Train) | `0.0034` | **`0.0156`** | `< 0.10` Green \| `0.10–0.25` Amber | **Green** |
| **Độ ổn định (Stability)** | Mô hình 1 — PSI 10 thập phân vị `2025 Full` (so với 2024 Train) | `0.0026` | **`0.0052`** | `< 0.10` Green \| `0.10–0.25` Amber | **Green** |
| **Độ ổn định (Stability)** | CSI biến lớn nhất (`bal_to_monthly_outflow`) | `0.0037` | **`0.0151`** | `< 0.10` Green \| `0.10–0.25` Amber | **Green** |
| **Khả năng phân biệt (Discrimination)** | Mô hình 2 — Gini `2025 Full` (%) | `40.62%` | **`41.24%`** *(`+0.62 pp so với OOT`)* | Giảm `< 3.0 pp` Green \| `3–5` Amber | **Green** |
| **Khả năng phân biệt (Discrimination)** | Mô hình 1 — Gini `2025 Full` (%) | `39.02%` | **`40.76%`** *(`+1.74 pp so với OOT`)* | Giảm `< 3.0 pp` Green \| `3–5` Amber | **Green** |
| **Hiệu chuẩn (Calibration)** | Mô hình 2 — Độ dốc Hiệu chuẩn ($\beta$) | `0.9622` | **`0.9735`** | `0.85 – 1.15` Green | **Green** |
| **Hiệu chuẩn (Calibration)** | Mô hình 2 — Kỳ vọng/Thực tế (`E/O`) `2025 Full` | `0.882` | **`0.821`** | `0.85–1.15` Green \| `0.75–1.30` Amber | **Amber** |
| **Hiệu chuẩn (Calibration)** | Mô hình 2 — Kỳ vọng/Thực tế (`E/O`) `2025 H2` | `0.882` | **`0.784`** *(H1: `0.862`)* | `0.85–1.15` Green \| `0.75–1.30` Amber | **Amber** |
| **Hiệu chuẩn (Calibration)** | Mô hình 2 — Kiểm định Nhị thức theo Hạng `A–F` (`p < 0.01`) | H1 đúng \| H2 dịch chuyển | **`5/6 Red`** *(H1 `2/6`, H2 `4/6`)* | `0 Red` Green \| Đã kiểm tra độ dốc | **Amber** |
| **Tính đơn điệu (Monotonicity)** | Thứ tự Tỷ lệ Nợ xấu Thực tế (Hạng `A → F`) | Đơn điệu Nghiêm ngặt | **`M2=True \| M1=True`** | Nghiêm ngặt `A <= B <= ... <= F` | **Green** |

> *Vì sao `5/6` Hạng `Red` được Tổng hợp thành `Amber` trong Kết luận Tổng quan:* Với khoảng `~9,000` tài khoản ở các hạng trung bình, kiểm định Nhị thức chính xác gắn cờ ngay cả những mức tăng tỷ lệ vĩ mô nhỏ là `p < 0.01` ("Đỏ về mặt thống kê"). Bộ phận quản trị kết hợp các kiểm định theo hạng này với Độ dốc Hiệu chuẩn (`0.9735`, Xanh) và chỉ nâng một KPI lên mức `Red` khi cả mức PD *và* độ dốc cùng suy giảm.

---

## 3. Độ ổn định Quần thể & Dịch chuyển Điểm theo Đặc trưng (Characteristic Points-Shift) (`2024 Train → 2025`)

- **Độ ổn định của Điểm số & Biến:** `10-Decile PSI` hàng tháng luôn duy trì chặt chẽ dưới `0.02` trong suốt 12 tháng năm 2025 (`0.00398` trong H1, tăng nhẹ lên `0.01558` trong H2 đối với Mô hình 2), và toàn bộ 16 biến của Mô hình 2 vẫn ở vùng Xanh an toàn (`Max CSI = 0.01513`).
- **Đối chiếu Chính xác Dịch chuyển Điểm:** Tổng mức dịch chuyển điểm ở cấp độ biến (**`-1.889 pts`**) khớp chính xác với mức giảm điểm trung bình thực tế từ `573.3` (Train) xuống `571.4` (2025 Full, **`-1.891 pts`**). Khả năng duy trì dòng tiền (cash runway) suy giảm và tình trạng khó khăn trong thanh toán—được bù đắp một phần bởi mức tăng thu nhập/hạn mức `+5%`—giải thích sự dịch chuyển điểm số:

| Các Yếu tố Chính gây Sai lệch (`M3_Bal`) | CSI 2025 Full | CSI 2025 H2 | Dịch chuyển Trung bình (Cả năm 2025) | Dịch chuyển Trung bình (`2025 H2`) |
| :--- | :---: | :---: | :---: | :---: |
| **`bal_to_monthly_outflow`** *(Khả năng duy trì dòng tiền)* | 0.01513 | 0.02416 | **-0.822 pts** | -1.087 pts |
| **`nsf_count`** *(Số lần thanh toán bị từ chối do không đủ số dư)* | 0.00828 | 0.01106 | **-0.217 pts** | -0.274 pts |
| **`salary_count`** *(Số lần nhận lương trong 6 tháng)* | 0.00826 | 0.00888 | **-0.195 pts** | -0.203 pts |
| **`card_utilization`** *(Dư nợ/hạn mức thẻ tín dụng)* | 0.00811 | 0.01511 | **-0.170 pts** | -0.243 pts |
| **`cic_num_dpd30_last_12m`** *(Số lần quá hạn 30+ ngày)* | 0.00380 | 0.00685 | **-0.156 pts** | -0.235 pts |
| **`dti_cic`** *(Tỷ lệ nợ trên thu nhập theo CIC)* | 0.00546 | 0.01052 | **-0.155 pts** | -0.219 pts |
| **`bal_trend_3m`** *(Xu hướng số dư 3 tháng)* | 0.01008 | 0.01384 | **-0.147 pts** | -0.188 pts |
| **`income_per_dependent`** *(Bù đắp do tăng lương danh nghĩa)* | 0.00544 | 0.00601 | **+0.130 pts** | +0.137 pts |

![PSI hàng tháng 2025 và Dịch chuyển Điểm theo Siddiqi](docs/images/val2025_psi_and_points_shift.png)

---

## 4. Khả năng Phân biệt & Kiểm định Hồi tố theo Nhóm Thiếu Nguồn Dữ liệu (Missing-Source Cohort Backtesting)

### Khả năng Phân biệt Tổng thể & theo Nửa năm (`2024 → 2025`)
Cả hai thẻ điểm đều duy trì đầy đủ khả năng xếp hạng trong suốt chu kỳ 2025 (`Model 2` cải thiện `+0.62 pp` so với 2024 Q4 OOT trên toàn năm 2025, giảm nhẹ xuống `39.62%` trong `2025 H2`—chỉ thấp hơn Q4 OOT `-1.00 pp`):

| Giai đoạn | N Đủ điều kiện | Tỷ lệ Nợ xấu Thực tế | Gini `M2` | KS có xử lý điểm trùng `M2` | Gini `M1` *(Tự động Định tuyến)* | KS có xử lý điểm trùng `M1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mốc 2024 Train** | 57,198 | 6.12% | 41.80% | 30.52% | 40.43% | 29.22% |
| **2024 Q4 OOT (Mốc chuẩn)** | 23,727 | 7.27% | **40.62%** | 30.00% | **39.02%** | 29.48% |
| **2025 Full (Tháng 1–12)** | 29,184 | **7.97%** | **41.24%** | **30.07%** | **40.76%** | **29.63%** |
| **2025 H1 (Tháng 1–6)** | 14,742 | 7.43% | 42.77% | 32.33% | 42.30% | 31.31% |
| **2025 H2 (Tháng 7–12)** | 14,442 | 8.52% | 39.62% | 28.38% | 39.16% | 28.25% |

> *Ghi chú về Mốc chuẩn:* Trong NB 7, `2024 Q4 OOT` của Mô hình 1 sử dụng cơ chế tự động định tuyến khi vận hành (`Full`, `ThinFile`, `NTB`, `S1_Only` theo từng khách hàng), cho Gini `39.02%` so với `39.12%` khi áp dụng thống nhất `Full (15/35/50)` cho toàn bộ các dòng trong NB 5.

### Theo dõi Nhóm con Thiếu Nguồn Dữ liệu năm 2025 (`n = 29,184` Đủ điều kiện)
Mô hình 2 duy trì lợi thế phân biệt nhỉnh hơn khi có dữ liệu giao dịch hoặc dữ liệu CIC, trong khi thẻ điểm `S1` độc lập của Mô hình 1 cứu vãn khả năng xếp hạng (Gini `15.22%`) ở phân khúc nhỏ `0.37%` thiếu cả hai nguồn:

| Nhóm con Đủ điều kiện 2025 | N | Số Vỡ nợ | Tỷ lệ Nợ xấu | Gini `M2` | Gini `M1` | KS `M2` | KS `M1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Đủ 3 Nguồn (`15/35/50`)** | 25,571 | 1,991 | 7.79% | **42.21%** | 41.75% | 30.89% | 30.47% |
| **Hồ sơ mỏng / Không có CIC (Thin-File / No CIC) (`30/0/70`)** | 2,023 | 162 | 8.01% | **37.66%** | 37.13% | 27.57% | 29.18% |
| **Khách hàng mới / Không có Giao dịch (New-to-Bank / No Txn) (`40/60/0`)** | 1,481 | 164 | **11.07%** | **24.04%** | 18.82% | 19.12% | 14.88% |
| **Chỉ có Thông tin Khách hàng (Customer Info Only) (`S1_Only`)** | 109 | 9 | 8.26% | 0.11% | **15.22%** | 19.00% | 22.33% |

> *Ghi chú về Mẫu rất nhỏ (`S1_Only`):* Chỉ có `109` khách hàng (`9` vỡ nợ, `0.37%` tài khoản đủ điều kiện) thiếu cả dữ liệu CIC và dữ liệu giao dịch. Do `11` trong số `16` biến của Mô hình 2 bị thiếu ở nhóm này, Gini của Mô hình 2 (`0.11%`) có phương sai mẫu nhỏ cao, trong khi thẻ điểm con `S1` độc lập của Mô hình 1 vẫn duy trì khả năng phân tách hữu ích (`15.22%`).

![Độ ổn định Gini và KS có xử lý điểm trùng hàng tháng 2025](docs/images/val2025_gini_ks_stability.png)

---

## 5. Kiểm định Hồi tố PD theo Hạng `A–F` (PD Backtesting) & Chẩn đoán Hiệu chuẩn

### Mô hình 2 (`M3_Bal`) — PD Thực tế so với Dự báo theo Từng Hạng (`2025 Full`, `n = 29,184`)
Tỷ lệ vỡ nợ thực tế vẫn **đơn điệu nghiêm ngặt** từ Hạng A (`2.00%`) đến Hạng F (`36.51%`; tính đơn điệu nghiêm ngặt tương tự cũng đúng với Mô hình 1: `1.83% → 34.88%`). Lưu ý rằng cột `Light` phản ánh kiểm định Nhị thức thống kê theo từng hạng (`p < 0.01` dưới tác động của mức tăng vĩ mô H2 trên cỡ mẫu lớn), và được phân loại là `Amber` ở cấp độ quản trị danh mục vì khả năng xếp hạng (`Slope = 0.9735`) vẫn được duy trì nguyên vẹn:

| Hạng Rủi ro | Số lượng | Tỷ trọng Danh mục | Số Vỡ nợ | PD Dự báo TB | Tỷ lệ Nợ xấu Thực tế | Chênh lệch (`Obs - Pred`) | KTC 95% Jeffreys | `p` Nhị thức | Light |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (`>= 600`)** | 2,301 | 7.88% | 46 | 1.68% | **2.00%** | `+0.32 pp` | `[1.49%, 2.63%]` | 0.2237 | **Green** |
| **B (`580–599`)** | 9,322 | 31.94% | 360 | 2.93% | **3.86%** | `+0.93 pp` | `[3.48%, 4.27%]` | 0.0000 | Red |
| **C (`560–579`)** | 9,771 | 33.48% | 674 | 5.45% | **6.90%** | `+1.45 pp` | `[6.41%, 7.41%]` | 0.0000 | Red |
| **D (`540–559`)** | 5,151 | 17.65% | 595 | 9.95% | **11.55%** | `+1.60 pp` | `[10.70%, 12.45%]` | 0.0002 | Red |
| **E (`520–539`)** | 2,020 | 6.92% | 425 | 18.05% | **21.04%** | `+2.99 pp` | `[19.30%, 22.86%]` | 0.0006 | Red |
| **F (`< 520`)** | 619 | 2.12% | 226 | 30.30% | **36.51%** | `+6.21 pp` | `[32.79%, 40.36%]` | 0.0010 | Red |

### Chẩn đoán Hiệu chuẩn Danh mục (`E/O`, Hệ số chặn & Độ dốc)
*(`Brier Score` càng thấp cho thấy độ chính xác xác suất càng cao; hiệu chuẩn lý tưởng có `E/O = 1.00`, $\alpha = 0$, và $\beta = 1.00$.)*

| Nhóm | N | PD Dự báo | Tỷ lệ Nợ xấu Thực tế | Tỷ lệ `E/O` | Hệ số chặn Hiệu chuẩn ($\alpha$) | Độ dốc Hiệu chuẩn ($\beta$) | Điểm Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mô hình 2 — 2024 Q4 OOT** | 23,727 | 6.41% | 7.27% | 0.882 | +0.0508 | **0.9622** | 0.06368 |
| **Mô hình 2 — 2025 Full** | 29,184 | 6.54% | 7.97% | **0.821** | +0.1613 | **0.9735** | 0.06940 |
| **Mô hình 2 — 2025 H1** | 14,742 | 6.40% | 7.43% | 0.862 | +0.1843 | **1.0065** | 0.06484 |
| **Mô hình 2 — 2025 H2** | 14,442 | 6.68% | 8.52% | **0.784** | +0.1340 | **0.9401** | 0.07405 |
| **Mô hình 1 — 2025 Full** | 29,184 | 6.57% | 7.97% | **0.825** | +0.1764 | **0.9825** | 0.06973 |

![Hiệu chuẩn theo Hạng A-F năm 2025 và Theo dõi PD hàng tháng](docs/images/val2025_calibration_backtest.png)

**Vì sao `3` Cờ Hiệu chuẩn `Amber` Không Yêu cầu Phát triển lại Mô hình:**
1. **Độ dốc Duy trì Gần `1.00`:** `Cal_Slope_b = 0.9735` (Mô hình 2) và `0.9825` (Mô hình 1) xác nhận khoảng cách log-odds tương đối giữa khách hàng rủi ro thấp và rủi ro cao được duy trì hoàn toàn nguyên vẹn trong suốt năm 2025.
2. **Dịch chuyển Song song của Hệ số chặn (Parallel Intercept Shift):** Khi sự suy yếu vĩ mô trong H2 2025 đẩy tỷ lệ vỡ nợ thực tế từ `7.43%` (H1) lên `8.52%` (H2), `E/O` giảm từ `0.862` xuống `0.784`. Chỉ cần điều chỉnh hệ số chặn quy đổi điểm sang PD (`Offset`)—không thay đổi bất kỳ trọng số biến hay điểm số nguyên của các nhóm—là đủ nếu `2026 Q1 E/O` vẫn dưới `0.85`.
