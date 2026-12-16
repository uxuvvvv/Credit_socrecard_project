# Dự án Thẻ điểm Rủi ro Tín dụng Bán lẻ (Retail Credit Risk Scorecard) — Hướng dẫn Đọc & Tóm tắt

Chào mừng bạn đến với **Dự án Thẻ điểm Rủi ro Tín dụng Bán lẻ**. Tài liệu này giải thích **bài toán nghiệp vụ, nguồn dữ liệu, phương pháp luận từng bước, các phát hiện chính, hạn chế về quản trị mô hình và các sản phẩm bàn giao** bằng ngôn ngữ dễ hiểu dành cho người mới tiếp cận chấm điểm tín dụng bán lẻ.

---

## Tóm tắt 

- **Phạm vi & Dữ liệu:** Xây dựng trên **95,225 khách hàng bán lẻ đủ điều kiện theo chính sách** (dữ liệu (snapshot) năm `2024`, trong đó **Q4 `Oct–Dec 2024`, `23,727` dòng** được giữ riêng làm tập kiểm định ngoài thời gian (Out-of-Time - OOT)), sau đó triển khai qua [`scripts/predict.py`](scripts/predict.py) và được kiểm định độc lập trên **30,000 khoản giải ngân mới năm 2025 chưa từng thấy**.
- **Mô hình được chọn (Champion Model):** **`Model 2: Combined M3_Bal`** (`16` biến trên `13/14` nhóm nghiệp vụ, `Max VIF = 2.73`) đạt **Gini OOT 2024 `40.62%`** (KS điểm nguyên `30.00%`), **Gini kiểm định 2025 `41.24%`** (PSI `0.0084`), **Độ dốc hiệu chuẩn (Calibration Slope)** tốt (**`0.962` trên OOT 2024 / `0.974` năm 2025**)—vượt **`Model 1: Separated Modular`** **`+1.50 pp`** (OOT 2024) đồng thời ngang bằng các mô hình so sánh Lasso/Ridge/GBM dùng 28–32 biến.
- **Trạng thái Kiểm định & Vận hành:** **`CONDITIONALLY APPROVED — FIT FOR USE` (Phê duyệt có điều kiện — Đủ điều kiện sử dụng) (`8 Green`, `3 Amber`, `0 Red`)** trong giám sát ngoài thời gian năm 2025 (xem [VALIDATION_SUMMARY_2025.md](VALIDATION_SUMMARY_2025.md)). Triển khai **`Model 2 (M3_Bal)`** cho thẩm định tín dụng chung qua [`scripts/predict.py`](scripts/predict.py) và [Credit_Scorecard_Interactive.xlsx](data/scorecard/Credit_Scorecard_Interactive.xlsx); theo dõi tỷ lệ `E/O` của `2026 Q1` để xem xét hiệu chuẩn lại PD chỉ ở hệ số chặn (intercept-only recalibration).

---

## 1. Tổng quan Dự án, Nguồn Dữ liệu & Kỷ luật Thời gian

### Chúng ta đang giải quyết bài toán gì?
Khi tổ chức cho vay đánh giá một người vay, họ ước tính **Rủi ro Vỡ nợ (Default Risk)**: xác suất khách hàng **quá hạn từ 90 ngày trở lên (`90+ DPD`)** trong vòng **12 tháng** tới (`default_12m = 1`).

Thay vì triển khai một mô hình học máy dạng "hộp đen" khó giải thích, ngân hàng bán lẻ sử dụng **Thẻ điểm Tín dụng dựa trên Điểm số (Points-Based Credit Scorecards)** (theo cuốn *Intelligent Credit Scoring* của Naeem Siddiqi):
- Mỗi thuộc tính (ví dụ: tuổi, số dư tiền mặt, tỷ lệ sử dụng thẻ) được nhóm thành các khoảng sắp xếp theo mức độ rủi ro ("nhóm" - bins) với **điểm số nguyên**.
- Tổng các điểm này tạo thành một **Điểm Tín dụng (Credit Score)** minh bạch (**điểm càng cao = người vay càng an toàn**), dối ứng trực tiếp tới **Xác suất Vỡ nợ Hàm ý (Implied Probability of Default - PD)**.

### Ba Nguồn Dữ liệu & Từ điển Dữ liệu
Định nghĩa chi tiết đến từng cột được ghi trong **[Từ điển Dữ liệu (Data Dictionary)](DATA_DICTIONARY_SIMPLE.md)**.

| Nguồn Dữ liệu & Tệp Gốc | Cột Ngày Chính | Phạm vi Sau Làm sạch | Nội dung Ghi nhận |
| :--- | :--- | :--- | :--- |
| **Thông tin Khách hàng** ([`data/customer_info.csv`](DATA_DICTIONARY_SIMPLE.md#1-datacustomer_infocsv)) | `snapshot_date` | `95,225` khách hàng đủ điều kiện | Ngày chốt quan sát, nhân khẩu học, thu nhập kê khai, việc làm, nhà ở, sản phẩm vay, **và biến phụ thuộc (`default_12m`) + kết quả (`max_dpd_12m`)** *(lưu tại `data/cleaned/customer_info_cleaned.csv`)* |
| **Trung tâm Thông tin Tín dụng CIC (CIC Credit Bureau)** ([`data/cic_bureau.csv`](DATA_DICTIONARY_SIMPLE.md#2-datacic_bureaucsv)) | `cic_report_date` | `91,094` dòng sau làm sạch (`89,494` khớp với khách hàng đủ điều kiện) | Điểm tín dụng bên ngoài, nhóm nợ (`1–5`), hạn mức & tỷ lệ sử dụng thẻ, số lần tra cứu, và lịch sử quá hạn tại tất cả các tổ chức tín dụng |
| **Lịch sử Giao dịch** ([`data/transaction_history.csv`](DATA_DICTIONARY_SIMPLE.md#3-datatransaction_historycsv)) | `txn_date` | `2,692,649` dòng sau làm sạch (`2,660,445` dòng khớp với `91,502` khách hàng đủ điều kiện) | Dòng tiền vào/ra nội bộ trong 6 tháng, số dư, lương chuyển khoản, ứng tiền mặt qua ATM, và các khoản ghi nợ bị từ chối (`FAILED_NSF`) |

### Vì sao Kiểm soát Ngày tháng là Yếu tố Then chốt trong Chấm điểm Tín dụng
Kỷ luật thời gian là yếu tố phân biệt một thẻ điểm thẩm định hợp lệ với một thẻ điểm bị thổi phồng giả tạo:

| Kiểm soát Ngày | Ngăn chặn / Đảm bảo Điều gì | Cách Dự án Thực thi |
| :--- | :--- | :--- |
| **1. Mốc Chốt Tại Thời điểm (Point-in-Time Cut-Off) (`<= snapshot_date`)** | Ngăn chặn **rò rỉ thông tin tương lai (look-ahead leakage)**—tại thời điểm chấm điểm, mô hình không thể thấy các báo cáo CIC hoặc giao dịch xảy ra *sau* `snapshot_date`. | Các báo cáo CIC sau ngày snapshot bị loại bỏ *trước khi* khử trùng lặp để lấy lần tra cứu gần nhất (`0` dòng sau snapshot), và giao dịch được giới hạn trong 6 tháng kết thúc tại `snapshot_date`. |
| **2. Tách biệt Giai đoạn Quan sát và Giai đoạn Kết quả** | Đảm bảo các biến dự báo (`<= snapshot_date`) không bao giờ chồng lấn với cửa sổ vỡ nợ tương lai. | `default_12m` (`90+ DPD`) và `max_dpd_12m` được quan sát nghiêm ngặt trong **12 tháng *sau* `snapshot_date`**. |
| **3. Phân tách Ngoài Thời gian theo Thời gian (Temporal Out-of-Time - `OOT`)** | Kiểm tra liệu thẻ điểm có trụ vững với **các nhóm khách hàng tương lai (future cohorts)** và các thay đổi vĩ mô/cơ cấu danh mục, thay vì chỉ với phân tách ngẫu nhiên cùng kỳ. | `Jan–Sep 2024` tạo thành tập Huấn luyện (Train) (`80%`) và OOS (`20%`); **Q4 (`Oct–Dec 2024`)** được giữ nguyên, không đụng đến, làm tập OOT. |

### Hai Kiến trúc Thẻ điểm Cạnh tranh
- **Model 1 — Thẻ điểm Mô-đun Tách biệt theo 3 Nguồn (Separated 3-Source Modular Scorecards):** Xây dựng ba thẻ điểm con độc lập (Khách hàng, CIC, Giao dịch) và kết hợp chúng bằng công thức tổng hợp có trọng số, hỗ trợ cập nhật độc lập và phương án dự phòng khi thiếu nguồn dữ liệu (**Hồ sơ mỏng / Không có CIC (Thin-File / No CIC)** và **Khách hàng mới với ngân hàng / Không có giao dịch (New-to-Bank / No Txn)**).
- **Model 2 — Thẻ điểm Kết hợp (Combined Scorecard) (`M3_Bal`):** Gộp cả ba nguồn vào một thẻ điểm thống nhất để các mối quan hệ chéo giữa các nguồn được đánh giá đồng thời dưới giới hạn nghiêm ngặt về đa cộng tuyến.

---

## 2. Thuật ngữ Nhanh cho Người Mới Đọc

| Thuật ngữ | Ý nghĩa Dễ hiểu |
| :--- | :--- |
| **Vỡ nợ (Default) (`90+ DPD`)** | Người vay quá hạn từ 90 ngày trở lên trong vòng 12 tháng sau `snapshot_date` (`default_12m = 1`). |
| **WoE (Trọng số Bằng chứng - Weight of Evidence)** | Giá trị số cho mỗi nhóm, đo lường mức độ nhóm đó phân biệt người vay Tốt với người vay Xấu (`> 0` an toàn hơn, `< 0` rủi ro hơn). |
| **IV (Giá trị Thông tin - Information Value)** | Sức mạnh dự báo đơn biến tổng thể (`< 0.02` vô dụng, `0.02–0.10` yếu, `0.10–0.30` trung bình, `> 0.30` mạnh). |
| **Train / OOS / OOT** | **Train** (Huấn luyện, `Jan–Sep`, 80%) dùng để ước lượng mô hình; **OOS** (*Ngoài mẫu - Out-of-Sample*, `Jan–Sep`, 20%) kiểm tra trên khách hàng cùng kỳ chưa thấy; **OOT** (*Ngoài thời gian - Out-of-Time*, `Oct–Dec` Q4) kiểm tra trên các tháng tương lai. |
| **Gini & KS** | Các chỉ số đo khả năng xếp hạng (`0%` = ngẫu nhiên, `100%` = hoàn hảo). **Gini** đo khả năng xếp hạng tổng thể; **KS** đo mức phân tách lớn nhất giữa phân phối điểm của nhóm Tốt và nhóm Xấu. |
| **VIF (Hệ số Phóng đại Phương sai - Variance Inflation Factor)** | Đo mức độ chồng lấn (đa cộng tuyến) giữa các biến. Giữ `VIF <= 3.0` giúp tránh trọng số không ổn định. |
| **Exact-MLE** | Hồi quy Logistic Ước lượng Hợp lý Cực đại (Maximum Likelihood) tiêu chuẩn không phạt (`C = inf`), đảm bảo giá trị $p$ và trọng số thống kê rõ ràng. |
| **Dự báo Ngoài Phần (Out-of-Fold - OOF)** | Các dự báo kiểm định chéo được tạo trên các phần của tập Train được giữ lại khi ước lượng, giúp tránh quá khớp (overfitting) khi ước tính trọng số kết hợp. |
| **Loại bỏ Thử nghiệm (Ablation)** | Mô phỏng việc thiếu một nguồn dữ liệu trên toàn danh mục bằng cách đặt nguồn đó bằng 0 để đo lường mức cải thiện dự báo gia tăng của nó. |
| **PDO (Số điểm để Tỷ lệ Odds Tăng Gấp đôi - Points to Double Odds)** | Quy tắc thang điểm: **`600 @ 50:1` tỷ lệ Tốt:Xấu (PD `1.96%`)** với **`PDO = 20`** (+20 điểm làm tỷ lệ Tốt:Xấu tăng gấp đôi). |
| **Brier Score, Slope & Kiểm định HL** | Độ chính xác xác suất (**Brier**: càng thấp càng tốt), mức độ khớp khoảng cách rủi ro (**Độ dốc hiệu chuẩn - Calibration Slope**: `1.00` = lý tưởng), và kiểm định Hosmer-Lemeshow (`p > 0.05` = PD dự báo khớp với thực tế). |
| **PSI, CSI & Dịch chuyển Điểm** | **PSI (Chỉ số Ổn định Quần thể - Population Stability Index)** theo dõi độ trôi điểm tổng thể và **CSI (Chỉ số Ổn định Đặc tính - Characteristic Stability Index)** theo dõi độ trôi của biến (`< 0.10` = Xanh); **Dịch chuyển Điểm theo Đặc tính (Characteristic Points Shift)** đo mức thay đổi điểm trung bình theo từng biến (`OOT - Train`). |

---

## 3. Phương pháp luận Toàn trình (End-to-End)

```mermaid
flowchart LR
    A["3 Raw CSVs\n(97,500 Raw)"] --> B["NB 1: Cleaning & Split\n95,225 Eligible\nTrain / OOS / OOT"]
    B --> C["NB 2: Feature Eng.\n90 -> 39 Combined\n(40 Unique)"]
    C --> D["NB 3: WoE Binning\n37 Exported Features\n(0 unintended inversions)"]
    D --> E1["NB 4.1: Model 1\nSeparated (15 Feats)\n39.12% OOT Gini"]
    D --> E2["NB 4.2: Model 2\nCombined M3_Bal (16 Feats)\n40.62% OOT Gini"]
    E1 --> F["NB 5: Siddiqi Scorecard\nCSVs + Runtime Config\n+ Interactive Excel"]
    E2 --> F
    F --> G["NB 6 & predict.py\nDecoupled Batch Scoring\n(30,000 Unseen 2025)"]
    G --> H["NB 7: 2nd-Line Validation\n8 Green, 3 Amber, 0 Red\nConditionally Approved"]
```

### Giai đoạn 1 — Làm sạch Dữ liệu, Xác định Tổng thể & Tập Giữ lại theo Thời gian
- **Notebook:** [1. Cleaning_Data_and_EDA.ipynb](scripts/1.%20Cleaning_Data_and_EDA.ipynb)
- **Mục đích:** Làm sạch ba tệp CSV gốc, xác định tổng thể cho vay đủ điều kiện theo chính sách, khảo sát xu hướng rủi ro cơ sở (Phân tích Dữ liệu Khám phá - EDA), và cố định phân tách `train` / `oos` / `oot` ngay từ đầu.
- **Quy trình Chung:**
  1. Rà soát số dòng và mức độ bao phủ `customer_id` trên ba tệp CSV gốc.
  2. Loại bỏ các bản ghi CIC sau ngày snapshot (`cic_report_date > snapshot_date`) trước khi khử trùng lặp để giữ báo cáo hợp lệ gần nhất cho mỗi khách hàng.
  3. Sửa các bất thường số liệu (lỗi nhập đơn vị thu nhập, thâm niên công tác âm/không thể xảy ra) và chuẩn hóa nhãn biến phân loại.
  4. Loại trừ các Khoản Nợ Xấu (Non-Performing Loans - NPL) đang hiện hữu, cố định phân tách tập giữ lại, thực hiện EDA, và xuất `data/cleaned/*.csv`.
- **Biến Phụ thuộc so với Nguồn Loại trừ:** **Biến phụ thuộc (`default_12m`, cùng với `max_dpd_12m`) được lưu trong [`data/customer_info.csv`](DATA_DICTIONARY_SIMPLE.md#1-datacustomer_infocsv)** (`data/cleaned/customer_info_cleaned.csv` sau làm sạch) và đo lường vỡ nợ tương lai sau `snapshot_date`. Ngược lại, **2,275 khoản NPL hiện hữu bị loại trừ** được xác định từ **`cic_debt_group_current >= 3` trong [`data/cic_bureau.csv`](DATA_DICTIONARY_SIMPLE.md#2-datacic_bureaucsv)** (tình trạng CIC hiện tại *tại* `snapshot_date`, **không phải** biến phụ thuộc).

| Cơ cấu Tổng thể (`97,500` Gốc → `95,225` Đủ điều kiện) | Nguồn & Trường Sử dụng | Số Khách hàng | Tỷ lệ / Tỷ trọng | Cách Xử lý |
| :--- | :--- | :---: | :---: | :--- |
| **Loại trừ: NPL Hiện hữu (`cic_debt_group_current >= 3`)** | CIC (`data/cic_bureau.csv`, tình trạng tại snapshot) | 2,275 | 20.70% vỡ nợ | Loại trừ (đã vỡ nợ tại thời điểm snapshot) |
| **Đủ điều kiện: Tốt Sạch (Clean Good) (`0–29 DPD`)** | Thông tin Khách hàng (`data/customer_info.csv`, `max_dpd_12m`) | 86,120 | 90.44% tỷ trọng | Giữ lại (`default_12m = 0`) |
| **Đủ điều kiện: Không Xác định (Indeterminates) (`30–89 DPD`)** | Thông tin Khách hàng (`data/customer_info.csv`, `max_dpd_12m`) | 3,001 | 3.15% tỷ trọng | Giữ lại (`default_12m = 0`) |
| **Đủ điều kiện: Xấu / Vỡ nợ (`90+ DPD`)** | Thông tin Khách hàng (`data/customer_info.csv`, `default_12m`) | 6,104 | 6.41% vỡ nợ | Giữ lại (`default_12m = 1`) |

| Phân tách Tập Giữ lại Cố định | Kỳ Snapshot | Số Khách hàng | Số Vỡ nợ | Tỷ lệ Vỡ nợ | Mục đích |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train (80% Jan–Sep)** | `2024-01` – `2024-09` | 57,198 | 3,503 | **6.12%** | Sàng lọc biến, phân nhóm WoE, ước lượng mô hình |
| **OOS (20% Jan–Sep)** | `2024-01` – `2024-09` | 14,300 | 876 | **6.13%** | Kiểm tra khả năng khái quát hóa trên dữ liệu cùng kỳ chưa thấy |
| **OOT (Tập Giữ lại Q4)** | `2024-10` – `2024-12` | 23,727 | 1,725 | **7.27%** | Kiểm định tương lai, hoàn toàn không đụng đến |

<details>
<summary>Các Kiểm soát Kỹ thuật trong Làm sạch Dữ liệu ở Giai đoạn 1</summary>

- Giữ nguyên tỷ lệ sử dụng tín dụng vượt hạn mức (`> 1.0`) thay vì chuyển các giá trị cực đoan thành `NaN` (người vay vượt hạn mức có tỷ lệ vỡ nợ cao hơn và không nên rơi vào nhóm `Missing` trung tính).
- Tách biệt thu nhập kê khai `monthly_income_vnd` trong Thông tin Khách hàng với thu nhập ước tính từ lương chuyển khoản trong giao dịch (`monthly_income_verified_vnd` chỉ được dùng riêng cho mô hình Kết hợp).
- Làm sạch các giá trị `employment_tenure_months` không thể xảy ra, vượt quá `(age - 16) * 12`.

</details>

### Giai đoạn 2 — Tạo Biến (Feature Engineering) & Sàng lọc Chỉ trên Tập Huấn luyện
- **Notebook:** [2. Feature_Engineering_and_Screening.ipynb](scripts/2.%20Feature_Engineering_and_Screening.ipynb)
- **Mục đích:** Biến dữ liệu thô về khách hàng, CIC và 2.69M dòng giao dịch thành các chỉ báo rủi ro rõ ràng, sau đó loại bỏ các biến yếu hoặc trùng lặp **chỉ dựa trên tập huấn luyện**.
- **Quy trình Chung:**
  1. **Tạo biến độc lập cho từng bảng:**
     - *Thông tin Khách hàng (`customer_info` — 20 biến):* Thêm `income_per_dependent` (thu nhập trên mỗi người phụ thuộc), `tenure_to_age_ratio` (thâm niên công tác so với số năm trong độ tuổi lao động), và `limit_to_annual_income` (hạn mức tín dụng ngân hàng so với thu nhập kê khai hằng năm).
     - *CIC (`cic_bureau` — 25 biến):* Thêm `card_utilization` (dư nợ thẻ chia cho hạn mức thẻ), `cic_over_limit_flag` (dư nợ > hạn mức), `inq_3m_to_12m` (tốc độ tra cứu gần đây so với cả năm), `total_credit_accounts` (khoản vay + thẻ), và `has_cic_record`.
     - *Lịch sử Giao dịch (`transaction_history` — 39 biến):* Tổng hợp 6 tháng hoạt động ngân hàng trước `snapshot_date` thành dòng tiền, số dư, số lần nhận lương, ứng tiền mặt ATM, chi tiêu rủi ro cao, và các khoản thanh toán bị từ chối.
  2. **Tạo tỷ lệ chéo giữa các bảng (chỉ cho Mô hình Kết hợp — 6 biến):** Xây dựng các tỷ lệ về khả năng chi trả và xác minh giữa các bảng, bao gồm `dti_cic` (nợ CIC hằng tháng ÷ thu nhập đã xác minh), `outflow_to_income` (chi tiêu hằng tháng ÷ thu nhập đã xác minh), và `bal_to_income_months` (số dư bình quân tính theo số tháng thu nhập).
  3. **Lọc theo IV trên Train & tương quan:** Loại các biến yếu bằng ngưỡng `Train IV` phân tầng theo lĩnh vực (`>= 0.02 / 0.05 / 0.10`) và loại các cặp biến gần như giống hệt nhau (`|Spearman r| >= 0.95`), lưu vào `data/features/*.csv`.
- **Giải thích Các Biến Đặc thù của Dự án:**
  - **Giao dịch Thành công so với Bị từ chối (`SUCCESS` vs. `FAILED_NSF`):** `txn_status == "SUCCESS"` đánh dấu các khoản thanh toán đã hoàn tất, còn `FAILED_NSF` đánh dấu các khoản ghi nợ bị từ chối do *Không Đủ Số dư (Non-Sufficient Funds)*. Các khoản ghi nợ bị từ chối (`11,313` dòng / `48.32B VND`) bị loại khỏi tổng chi tiêu và chỉ được theo dõi trong các biến thể hiện khó khăn tài chính như `nsf_count` (số lần thất bại do NSF trong 6 tháng).
  - **Các Biến Số dư Tài khoản & Biến động:** `bal_end` là số dư cuối kỳ trước `snapshot_date` (sử dụng `txn_id`, mã giao dịch, để phân định các giao dịch cùng ngày); `bal_cv` đo mức dao động tương đối (`std / (mean + 1)`) thay vì độ phân tán tuyệt đối theo VND (`bal_std`, vốn tăng theo thu nhập); `bal_to_monthly_outflow` đo khả năng duy trì tiền mặt (cash runway) (số dư cuối kỳ ÷ chi tiêu thành công hằng tháng); và `bal_trend_3m` so sánh số dư 3 tháng gần nhất với 3 tháng trước đó.
  - **Mã Đặc biệt cho `card_utilization`:** Người vay có hồ sơ CIC nhưng **không có thẻ tín dụng nào** được mã hóa là `-1.0` (*Không có Thẻ Tín dụng - No Credit Card*), tách biệt với `NaN` thực sự (*Không có Hồ sơ CIC - No CIC Record*).

| Nhóm Biến | Ngưỡng IV trên Train | Lý do | Ban đầu | Còn lại Sau Lọc IV | Còn lại Sau Lọc `\|r\| < 0.95` |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Thông tin Khách hàng** (`customer_info`) | **`>= 0.02`** | Các trường hồ sơ đăng ký tĩnh có IV thấp hơn (`0.02–0.10`) nhưng rất quan trọng khi thiếu lịch sử CIC/giao dịch. | 20 | 11 | **11** |
| **CIC** (`cic_bureau`) | **`>= 0.05`** | Loại bỏ các trường CIC phụ gây nhiễu (`0.02–0.05`) trong khi giữ lại các tín hiệu rủi ro & tra cứu chính. | 25 | 12 | **10** |
| **Lịch sử Giao dịch** (`transaction_history`) | **`>= 0.10`** | 39 chỉ số dòng tiền tương quan với nhau (`IV` lên tới `> 0.40`), nên ngưỡng `0.10` chỉ giữ lại các tín hiệu từ trung bình đến mạnh. | 39 | 26 | **16** |
| **Tỷ lệ Chéo giữa các Bảng** *(chỉ Kết hợp)* | **`>= 0.05`** | Các tỷ lệ nợ trên thu nhập và chi tiêu sau khi ghép bảng; 4 biến đạt `IV >= 0.05` và 3 biến còn lại sau khi loại các biến gần trùng lặp. | 6 | 4 | **3** |
| **Tổng Nhóm Biến Kết hợp** | **Phân tầng (`0.02 / 0.05 / 0.10`)** | Nhóm biến ứng viên kết hợp đưa vào phân nhóm tối ưu ở Giai đoạn 3 (`10` Khách hàng + `10` CIC + `16` Giao dịch + `3` Chéo bảng). | **90** | **53** | **39** |

> **Ghi chú Bảng (`40` Biến Duy nhất so với `39` Biến Kết hợp):** `monthly_income_vnd` (`IV = 0.0851`) được giữ lại trong tệp độc lập `source1_customer_info.csv` (`11` biến) vì ở đó không có `total_credit`, trong khi ở `combined_features.csv` biến này bị loại bởi bộ lọc `|r| >= 0.95` so với `total_credit` của Lịch sử Giao dịch (`|r| = 0.978`, `IV = 0.1358` cao hơn)—còn lại `39` biến kết hợp (`40` biến duy nhất trên tất cả các bảng được xuất).

### Giai đoạn 3 — Phân nhóm WoE Tối ưu & Áp đặt Tính Đơn điệu
- **Notebook:** [3. Optimal_WoE_Binning.ipynb](scripts/3.%20Optimal_WoE_Binning.ipynb)
- **Mục đích:** Chuyển đổi các giá trị số và phân loại thô thành các nhóm Trọng số Bằng chứng (Weight of Evidence - WoE) rõ ràng, hợp logic nghiệp vụ, sẵn sàng cho mô hình thẻ điểm logistic.
- **Quy trình Chung:**
  1. Chạy công cụ phân nhóm tối ưu Quy hoạch Động (Dynamic Programming - DP) 1 chiều không ràng buộc chỉ trên `train` (tỷ trọng nhóm `>= 5%`, `>= 100` khách hàng xấu/nhóm, `Chi-Square p <= 0.05` và `|ΔWoE| >= 0.10` đối với biến số) và vẽ biểu đồ cho từng biến.
  2. Chẩn đoán các hình dạng không đơn điệu (nhiễu do lấy mẫu so với đỉnh mang tính cấu trúc so với nhiễu do cơ cấu sản phẩm).
  3. Loại các biến bị nhiễu, ước lượng lại các nhóm WoE chỉ trên Train với ràng buộc đơn điệu tường minh, áp dụng trên `train`/`oos`/`oot`, và xuất [woe_bin_rules.json](data/woe/woe_bin_rules.json) và [woe_iv_summary.csv](data/woe/woe_iv_summary.csv).
- **Từ `40` Biến Duy nhất (Giai đoạn 2) đến `37` Biến Được xuất:**
  - Loại **3 biến thể hiện Nghịch lý Simpson (Simpson's Paradox)** (nhiễu do cơ cấu sản phẩm theo `product_type`): `limit_to_annual_income`, `debt_to_annual_income`, và `inq_3m_to_12m`.
  - **Thay thế 1-đổi-1 `days_since_last_nsf` bằng biến nhị phân `has_nsf`** (`40 - 3 = 37` biến được xuất, giữ an toàn các dòng thiếu giao dịch ở dạng `NaN`); trước khi mô hình hóa ở NB 4.1/4.2, `has_nsf` bị loại vì trùng lặp hoàn toàn với `nsf_count` (`IV = 0.2514`). Trong `37` biến được xuất, `36` biến đơn điệu và `1` biến (`salary_count`, số lần nhận lương trong 6 tháng) được chủ ý giữ lại như một đỉnh cấu trúc không đơn điệu đã được ghi nhận (**0 trường hợp đảo chiều ngoài ý muốn**).

### Giai đoạn 4A — Model 1: Thẻ điểm Mô-đun Tách biệt theo 3 Nguồn
- **Notebook:** [4.1 Model_1_Separated_Scorecards.ipynb](scripts/4.1%20Model_1_Separated_Scorecards.ipynb)
- **Mục đích:** Xây dựng ba thẻ điểm nguồn độc lập (`S1` Thông tin Khách hàng, `S2` CIC, `S3` Lịch sử Giao dịch) và ước tính trọng số kết hợp tối ưu—bao gồm phương án dự phòng khi thiếu một nguồn.
- **Quy trình Chung:**
  1. So sánh các mô hình logistic exact-MLE chọn biến từng bước (stepwise) với `VIF <= 5.0` và ngưỡng nghiêm ngặt `VIF < 2.0` trong từng nguồn (tổng cộng `15` biến: `5 + 6 + 4`).
  2. Chạy **200 lần lấy mẫu lại bootstrap** trên **logit Ngoài Phần (OOF) 5-fold của tập Train** (làm tròn đến `0.05`) để xác định trọng số cho các chế độ **Đầy đủ 3 Nguồn (Full 3-Source)**, **Hồ sơ mỏng (Thin-File - No CIC)**, và **Khách hàng mới (New-to-Bank - No Txn)**.
  3. Hiệu chuẩn các phương án dự phòng 2 nguồn trên **các nhóm khách hàng Train thực sự thiếu nguồn**, tách biệt việc loại bỏ thử nghiệm (ablation) mô phỏng trên danh mục với việc đánh giá OOT trên nhóm thực sự thiếu nguồn, xác minh kiểm định chéo 5-fold + độ ổn định theo tháng, và xuất [model1_champion_spec.json](data/woe/model1_champion_spec.json).

| Thẻ điểm Con | Biến Được chọn (`VIF < 2.0`) | Số Biến | Max VIF | Gini OOT | Trọng số Đầy đủ | Trọng số Không CIC | Trọng số Không Giao dịch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thông tin Khách hàng (`S1_V2`)** | `age`, `employment_type`, `income_per_dependent`, `housing_status`, `product_type` | 5 | 1.27 | 24.50% | **15%** | **30%** | **40%** |
| **CIC (`S2_V2`)** | `cic_score`, `card_utilization`, `cic_credit_utilization_ratio`, `cic_num_inquiries_12m`, `cic_card_limit_vnd`, `cic_has_npl_history_36m` | 6 | 1.81 | 31.67% | **35%** | 0% | **60%** |
| **Giao dịch (`S3_V3`)** | `bal_end`, `nsf_count`, `cash_adv_count`, `high_risk_count` | 4 | 1.96 | 37.05% | **50%** | **70%** | 0% |

### Giai đoạn 4B — Model 2: Thẻ điểm Kết hợp (`M3_Bal`)
- **Notebook:** [4.2 Model_2_Combined_Scorecards.ipynb](scripts/4.2%20Model_2_Combined_Scorecards.ipynb)
- **Mục đích:** Xây dựng một thẻ điểm thống nhất duy nhất trên cả ba nguồn bằng cách nhóm các biến tương quan thành các trụ cột nghiệp vụ (business pillars) và đối sánh với các mô hình học máy có điều chuẩn (regularized).
- **Quy trình Chung:**
  1. Phân cụm các biến WoE theo `|r|` thành **14 trụ cột nghiệp vụ** và so sánh 7 chiến lược chọn biến exact-MLE dựa trên Gini với các ngưỡng VIF khác nhau (`< 2.0`, `<= 3.0`, `< 5.0`).
  2. Tinh chỉnh mô hình cơ sở `M3` (`VIF <= 3.0`, `12/14` trụ cột) chỉ dựa trên **Gini Train** và **Gini Kiểm định chéo 5-Fold trên Train** (giữ nguyên không đụng đến OOT) để tạo thành **`M3_Bal`** (`16` biến trên **13/14 trụ cột**, `Max VIF = 2.73`, `Max p = 0.0290`, **0 lần đổi dấu** trên cả 5 fold).
  3. Đối sánh `M3_Bal` với `Base M3`, `L1 (Lasso)`, `L2 (Ridge)`, và `HistGradientBoosting`, chạy kiểm định chéo 5-fold có điều kiện + kiểm tra độ ổn định theo tháng, và xuất [model2_champion_spec.json](data/woe/model2_champion_spec.json).

| Nhóm Nguồn | Biến Được Chọn trong `M3_Bal` (Tổng `16`, `13/14` Trụ cột) | Số lượng | Biến Dẫn dắt có IV Train Cao nhất |
| :--- | :--- | :---: | :--- |
| **Thông tin Khách hàng** | `age`, `housing_status`, `employment_tenure_months`, `income_per_dependent`, `product_type` | 5 | `age` (`0.0876`) |
| **CIC** | `cic_score`, `card_utilization`, `cic_num_dpd30_last_12m`, `cic_num_inquiries_12m`, `cic_card_limit_vnd` | 5 | `cic_score` (`0.2290`) |
| **Lịch sử Giao dịch** | `bal_to_monthly_outflow`, `nsf_count`, `bal_trend_3m`, `salary_count`, `cash_adv_count` | 5 | `bal_to_monthly_outflow` (`0.4237`) |
| **Ghép Chéo giữa các Bảng** | `dti_cic` | 1 | `dti_cic` (`0.1290`) |

<details>
<summary>Chi tiết Triển khai Kỹ thuật Giai đoạn 4B (Hoán đổi `Base M3` → `M3_Bal`)</summary>

- Mô hình cơ sở `M3` (`12/14` trụ cột) bỏ qua Trụ cột 14 (*Bộ đệm Thanh khoản Tài khoản - Account Liquidity Buffer*) vì `outflow_to_inflow` tương quan ở mức `r = 0.795` với mức số dư, khiến bất kỳ biến số dư nào cũng đẩy VIF vượt `VIF = 3.0`.
- Hoán đổi `outflow_to_inflow` của Trụ cột 13 bằng `bal_trend_3m` (xu hướng số dư 3 tháng) và thay `high_risk_count` (biến có giá trị `p` yếu nhất trong `M3` cơ sở) bằng `bal_to_monthly_outflow` (khả năng duy trì tiền mặt) đã mở khóa Trụ cột 14 trong khi vẫn giữ `16` biến và thu hẹp `Max VIF = 2.73` (`Max p = 0.0290`).

</details>

### Giai đoạn 5 — Chuyển đổi Thẻ điểm theo Siddiqi & Kiểm định cho Vận hành
- **Notebook:** [5. Scorecard_Conversion_and_Validation.ipynb](scripts/5.%20Scorecard_Conversion_and_Validation.ipynb)
- **Mục đích:** Chuyển đổi cả hai mô hình vô địch thành bảng điểm số nguyên, rà soát hiệu chuẩn và độ ổn định quần thể, và xuất các công cụ chấm điểm.
- **Quy trình Chung:**
  1. Quy đổi thang điểm cả hai mô hình vô địch về **tỷ lệ Tốt:Xấu `600 @ 50:1`, `PDO = 20`** dưới dạng điểm số nguyên dương được phân bổ, ánh xạ trực tiếp qua `Bin_Order` chính xác của DP (với các ngưỡng cắt `Lower_Bound` / `Upper_Bound` chính xác).
  2. Kiểm định các Hạng Rủi ro (Risk Grades) 20 điểm (`A`–`F`), Gains/Lift trên OOT Q4, KS tính theo `roc_curve` có xử lý giá trị bằng nhau (tie-aware), hiệu chuẩn (`Brier`, `Calibration Slope`, Hosmer-Lemeshow $\chi^2$), và độ ổn định (`10-Decile PSI`, `Feature CSI`, `Characteristic Points Shift`).
  3. Xuất các tệp CSV tra cứu, `scorecard_runtime_config.json`, hàm Python hỗ trợ `score_customer()` nhận giá trị thô hoặc nhãn nhóm, và [Credit_Scorecard_Interactive.xlsx](data/scorecard/Credit_Scorecard_Interactive.xlsx).

<details>
<summary>Chi tiết Kỹ thuật về Quy đổi Thang điểm & Tổng hợp Điểm ở Giai đoạn 5</summary>

- **Hằng số Siddiqi:** $\text{Factor} = 20 / \ln(2) = 28.8539$, $\text{Offset} = 600 - \text{Factor}\cdot\ln(50) = 487.1229$.
- **Tổng hợp Mô-đun của Model 1:** Kết hợp 3 điểm con số nguyên độc lập theo công thức $\text{Score} = \text{round}(c_0 + \gamma(w_1 S_1 + w_2 S_2 + w_3 S_3))$, trong đó chế độ Đầy đủ `15/35/50` sử dụng `c0 = -244.61`, `gamma = 1.4322`, giữ nguyên độ phân giải điểm đầy đủ của `S1` thay vì thu gọn trọng số khách hàng nhỏ thành 3 số nguyên.
- **Tra cứu `Bin_Order` Chính xác:** Loại bỏ xung đột khóa từ điển do làm tròn số thực và khớp giá trị thô của người nộp hồ sơ một cách xác định với các ngưỡng đã xuất.

</details>

### Giai đoạn 6 — Suy luận Vận hành Tách biệt (`predict.py`)
- **Notebook & CLI:** [6. Inference_and_Scoring.ipynb](scripts/6.%20Inference_and_Scoring.ipynb) & [`scripts/predict.py`](scripts/predict.py)
- **Mục đích:** Chấm điểm theo lô (batch) nhanh, độc lập trên dữ liệu thô không có nhãn, chỉ sử dụng NumPy/Pandas và 5 tệp cấu hình vận hành đã cố định (`woe_bin_rules.json`, các CSV thẻ điểm, hạng rủi ro, và [scorecard_runtime_config.json](data/scorecard/scorecard_runtime_config.json)).
- **Quy trình Chung & Kết quả:**
  1. **Rà soát Tính Tương đương trên Dữ liệu Thô Q4 2024:** Loại bỏ nhãn khỏi dữ liệu thô Q4 2024 và xác minh **điểm số khớp chính xác 100% (`23,727 / 23,727` dòng, chênh lệch điểm tối đa `0`)** và **`601 / 601` trường hợp loại trực tiếp do NPL (NPL knockouts)** so với các notebook phát triển (`1.84s`).
  2. **Chấm điểm Lô Dữ liệu 2025 Chưa thấy:** Chấm điểm `30,000` người nộp hồ sơ năm 2025 chưa từng thấy (`2.62s`, `0` trường hợp dùng giá trị dự phòng trung tính) vào `data/future_2025/scored_2025.csv` và `scored_2025_bins.csv`, bao gồm định tuyến tự động cho Model 1 (`Full`, `ThinFile`, `NTB`, `S1_Only`) và mã lý do từ chối (adverse-action reason codes) ở cấp độ biến.

### Giai đoạn 7 — Kiểm định Mô hình Độc lập Tuyến Phòng thủ Thứ 2 (2nd-Line) (Giám sát `2025`)
- **Notebook & Báo cáo Đầy đủ:** [7. Independent_Model_Validation.ipynb](scripts/7.%20Independent_Model_Validation.ipynb) & **[VALIDATION_SUMMARY_2025.md](VALIDATION_SUMMARY_2025.md)**
- **Mục đích:** Thực hiện rà soát độc lập sau triển khai đối với các thẻ điểm 2024 đã cố định trên 12 tháng kết quả thực tế năm 2025 (`outcomes_2025.csv`) bằng thẻ đánh giá quản trị chính thức **Xanh / Hổ phách / Đỏ (Green / Amber / Red)**.
- **Kết quả Chính (`8 Green`, `3 Amber`, `0 Red` — Phê duyệt có Điều kiện):**
  - **Độ Ổn định & Khả năng Phân biệt Đều đạt Xanh:** Model 2 đạt **PSI 10 nhóm thập phân vị `0.0084`**, **CSI biến tối đa `0.0151`**, **Gini `41.24%`**, **KS `30.07%`**, và tỷ lệ nợ xấu thực tế đơn điệu nghiêm ngặt từ `A → F` (`2.00% → 36.51%`). Các trường hợp loại trực tiếp do NPL hiện hữu (`816` tài khoản) có tỷ lệ vỡ nợ **`24.63%`** so với **`7.97%`** ở các tài khoản đủ điều kiện, khẳng định tính hợp lý của quy tắc loại trừ.
  - **Theo dõi Hiệu chuẩn (`3 Amber`):** Điều kiện vĩ mô suy yếu trong nửa cuối năm 2025 đẩy tỷ lệ `E/O` xuống `0.784` (`0.821` cả năm) trong khi **Độ dốc Hiệu chuẩn vẫn ở mức `0.9735` (Xanh)**—xác nhận đây là sự dịch chuyển hệ số chặn chứ không phải suy giảm chất lượng mô hình. Xem [VALIDATION_SUMMARY_2025.md](VALIDATION_SUMMARY_2025.md) để biết đầy đủ kết quả kiểm định ngược (backtesting) theo Hạng `A–F`, biểu đồ theo tháng và phân tích theo nhóm khách hàng.

---

## 4. Các Phát hiện Chính & Đối sánh

1. **Hành vi Giao dịch & Các Biến Dẫn dắt Biên độ Điểm:**
   Lịch sử Giao dịch đóng góp **`50%`** trọng số tối ưu của Model 1 (`35%` CIC, `15%` Thông tin Khách hàng). Trong **`M3_Bal`** (tổng biên độ điểm `136` trên 16 biến), chỉ năm biến đã chi phối hơn một nửa tổng biến động điểm (tỷ trọng `51.5%`):

| Các Biến Dẫn dắt Hàng đầu của Thẻ điểm `M3_Bal` | Nhóm Nguồn | Điểm Min–Max | Biên độ Điểm | Tỷ trọng |
| :--- | :--- | :---: | :---: | :---: |
| **`bal_to_monthly_outflow`** *(Khả năng duy trì tiền mặt)* | Lịch sử Giao dịch | `21 – 46` | **25 điểm** | **18.4%** |
| **`cic_num_dpd30_last_12m`** *(Số lần quá hạn 30+ ngày trong quá khứ)* | CIC | `26 – 38` | **12 điểm** | **8.8%** |
| **`nsf_count`** *(Số lần thanh toán bị từ chối)* | Lịch sử Giao dịch | `25 – 37` | **12 điểm** | **8.8%** |
| **`dti_cic`** *(Tỷ lệ nợ CIC trên thu nhập)* | Ghép Chéo giữa các Bảng | `30 – 41` | **11 điểm** | **8.1%** |
| **`cic_score`** *(Điểm tín dụng bên ngoài)* | CIC | `29 – 39` | **10 điểm** | **7.4%** |

![Biên độ Điểm theo Biến của Thẻ điểm](docs/images/scorecard_point_spread.png)

2. **`M3_Bal` Gọn nhẹ với 16 Biến Ngang bằng Học máy Phức tạp mà Không Quá khớp (và Vượt `Model 1` `+1.50 pp` Gini OOT):**

| Mô hình / Đối sánh (NB 4.2) | Số Biến | Max VIF | Gini Train | Gini OOS | Gini OOT | KS OOT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M3_Bal`: Thẻ điểm Kết hợp (Được chọn)** | **16** (`13/14` trụ cột) | **2.73** | 41.84% | **43.21%** | **40.62%** | **30.17%** |
| `M3`: Kết hợp Cơ sở (`12/14` trụ cột) | 16 (`12/14` trụ cột) | 2.61 | 41.70% | 43.38% | 40.09% | 29.33% |
| Tham chiếu 1: Logistic L1 (Lasso) | 32 | 12.63 | 42.33% | 43.49% | 40.60% | 29.19% |
| Tham chiếu 2: Logistic L2 (Ridge) | 28 | 4.95 | 41.93% | 43.39% | 40.64% | 29.55% |
| Tham chiếu 3: HistGradientBoosting | 28 | — | 47.60% | 42.17% | 40.07% | 29.81% |

3. **Các Nhóm Khách hàng Thực sự Thiếu Nguồn Có Hành vi Khác với Kết quả Loại bỏ Thử nghiệm Mô phỏng:**
   Người vay thực sự `No Txn` (Khách hàng mới với ngân hàng - New-to-Bank) vỡ nợ thường xuyên hơn nhiều (`10.88%` OOT) và mức phân tách dựa trên CIC yếu hơn (Gini OOT `16.17%–16.76%`) so với kết quả loại bỏ thử nghiệm trên toàn danh mục (`34.18%`). Hiệu chuẩn bộ trọng số `40/60/0` trên các dòng Train thực sự `No Txn` (tỷ lệ nợ xấu `8.77%`) khắc phục tình trạng dự báo thấp hơn thực tế của cách tiếp cận đơn giản (PD OOT `6.15%` → `8.75%` liên tục / `8.93%` điểm nguyên).

| Phân nhóm OOT Thực tế | Số Dòng OOT | Tỷ lệ Nợ xấu Thực tế | PD Dự phòng Hiệu chuẩn theo Nhóm | PD Kết hợp Đầy đủ | Gini OOT Dự phòng | Gini OOT Kết hợp Đầy đủ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Đầy đủ (Có CIC & Giao dịch)** | 21,407 | 7.10% | 6.24% | 6.24% | 39.65% | 39.65% |
| **Hồ sơ mỏng Thực tế (`No CIC`)** | 1,364 | 7.33% | 6.19% | 7.11% | 35.48% | 35.44% |
| **Khách hàng mới Thực tế (`No Txn`)** | 901 | **10.88%** | **8.75%** | 9.07% | 16.17% | 16.76% |

> *Ghi chú về Số lượng Nhóm:* Bảng trên không bao gồm **55 khách hàng OOT Q4** (`8` trường hợp vỡ nợ) thiếu *cả* dữ liệu CIC và Lịch sử Giao dịch (trên tổng số `23,727` dòng OOT Q4).

4. **Độ Ổn định Cao trước Biến động Vĩ mô Q4:** Cả hai thẻ điểm số nguyên đều đạt **Xanh** về PSI OOT 10 nhóm thập phân vị (`0.00309` cho `M3_Bal`; `0.00226` cho `Model 1`, thấp hơn nhiều so với `0.10`), và **toàn bộ 21 biến duy nhất** được sử dụng trong `Model 1` (15) và `Model 2` (16) đều có `OOT CSI <= 0.00373`. Tỷ lệ vỡ nợ cao hơn của Q4 (`7.27%` so với `6.12%` Train) phản ánh qua mức Dịch chuyển Điểm theo Đặc tính `-1.154 pt` trên `M3_Bal` (dẫn đầu bởi `bal_to_monthly_outflow` ở mức `-0.439 pts`) trong khi **Độ dốc Hiệu chuẩn OOT vẫn được duy trì (`0.962` cho `M3_Bal`; `0.972` cho `Model 1`)**.

![Kiểm định chéo 5-Fold và Độ ổn định theo Tháng với Cửa sổ Mở rộng](docs/images/cv_and_monthly_stability.png)

---

## 5. Kết quả Thẻ điểm Cuối cùng, Hạng Rủi ro & Khuyến nghị Triển khai

### So sánh Thẻ điểm Vô địch (Điểm Số nguyên, `600 @ 50:1`, `PDO = 20`)

| Thẻ điểm | Số Biến | Khoảng Điểm Quan sát *(Lý thuyết)* | Gini Train | Gini OOS | Gini OOT | KS OOT | Giá trị `p` HL trên OOS *(Độ dốc Hiệu chuẩn OOT)* | PSI OOT 10 Nhóm Thập phân vị |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 2: Kết hợp `M3_Bal`** | 16 (`13/14` trụ cột) | `491 – 619` *(`485 – 621`)* | 41.80% | **43.19%** | **40.62%** | **30.00%** *(30.17% liên tục)* | 0.5856 *(`Slope = 0.962`)* | **0.00309** (Xanh) |
| **Model 1: Mô-đun Tách biệt (`15/35/50`)** | 15 (`5+6+4`) | `495 – 613` *(`494 – 613`)* | 40.44% | **41.01%** | **39.12%** | **28.96%** *(29.23% liên tục)* | 0.4817 *(`Slope = 0.972`)* | **0.00226** (Xanh) |

> *Ghi chú về Hiệu chuẩn OOT:* Cả hai thẻ điểm đều vượt qua kiểm định mức độ phù hợp Hosmer-Lemeshow trên OOS (`p = 0.5856 / 0.4817`). Trên OOT Q4, `HL p = 0.0000` hoàn toàn do mức tăng tỷ lệ vĩ mô trên toàn danh mục (PD hàm ý `6.41%` so với thực tế `7.27%`), trong khi **Độ dốc Hiệu chuẩn OOT (`0.962` / `0.972`)** vẫn gần với `1.00`, chứng minh khoảng cách rủi ro giữa các mức điểm được giữ nguyên.

### Bảng Gains theo Hạng Rủi ro PDO 20 Điểm (`Model 2: Combined M3_Bal`, OOT Q4, Rủi ro nhất → An toàn nhất)

| Hạng Rủi ro | Khoảng PD Hàm ý | Tỷ trọng OOT | Tỷ lệ Nợ xấu Thực tế OOT | Lift theo Nhóm | Tỷ lệ Nợ xấu Tích lũy Bắt được (từ Hạng F trở lên) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **F (`< 520`)** | `> 24.24%` | 2.21% | **36.76%** | 5.06x | **11.19%** |
| **E (`520–539`)** | `13.79% – 24.24%` | 6.44% | **18.93%** | 2.60x | **27.94%** |
| **D (`540–559`)** | `7.41% – 13.79%` | 16.48% | **10.20%** | 1.40x | **51.07%** |
| **C (`560–579`)** | `3.85% – 7.41%` | 33.29% | **6.55%** | 0.90x | **81.04%** |
| **B (`580–599`)** | `1.96% – 3.85%` | 33.22% | **3.59%** | 0.49x | **97.45%** |
| **A (`>= 600`)** | `<= 1.96%` | 8.37% | **2.22%** | 0.30x | **100.00%** |

> **Kết luận về Mức độ Tập trung theo Chính sách:** Từ chối các Hạng **E–F (`Score < 540`)** chỉ ảnh hưởng đến **`8.65%`** người nộp hồ sơ Q4 nhưng tránh được **`27.94%`** tổng số trường hợp vỡ nợ (mức tập trung rủi ro **`3.23x`**).

![Phân phối Điểm và Tính Đơn điệu của Hạng Rủi ro](docs/images/score_dist_and_risk_grades.png)

### Ví dụ So sánh Hồ sơ Mẫu (`Model 2: Combined M3_Bal`)
Sử dụng hồ sơ cơ sở `score_customer()` đã được xác minh trong [5. Scorecard_Conversion_and_Validation.ipynb](scripts/5.%20Scorecard_Conversion_and_Validation.ipynb), việc thay đổi bốn chỉ báo rủi ro cốt lõi từ hành vi phổ biến lành mạnh sang tình trạng khó khăn tài chính làm điểm của người nộp hồ sơ giảm **-57 điểm** (từ Hạng B rủi ro thấp xuống Hạng E rủi ro cao):

| Hồ sơ (Cơ sở `M3_Bal`) | `bal_to_monthly_outflow` | `cic_num_dpd30_last_12m` | `nsf_count` | `cic_score` | Tổng Điểm | Hạng Rủi ro | PD Hàm ý |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hồ sơ Phổ biến Lành mạnh** | `> 4.98` (`46` điểm) | `0` (`38` điểm) | `0` (`37` điểm) | `691–745` (`37` điểm) | **591** | **B (580–599)** | **2.66%** |
| **Người vay Gặp Khó khăn** *(cùng hồ sơ cơ sở, 4 dấu hiệu rủi ro)* | `<= 0.96` (`21` điểm) | `3+` (`26` điểm) | `1+` (`25` điểm) | `<= 561` (`29` điểm) | **534** *(-57 điểm)* | **E (520–539)** | **16.46%** |

### Chiến lược Vận hành Được Khuyến nghị
- **Thẻ điểm Chính:** Triển khai **`Model 2 (M3_Bal)`** cho thẩm định tín dụng bán lẻ chung (Gini OOT cao hơn `+1.50 pp`, chỉ một bảng tra cứu duy nhất, và có sẵn các nhóm `Missing` / `No Credit Card`).
- **Phương án Mô-đun Thay thế:** Chỉ sử dụng **`Model 1 (Separated 15/35/50)`** khi yêu cầu quản trị đòi hỏi cập nhật các thẻ điểm con Khách hàng, CIC và Giao dịch theo các lộ trình riêng biệt.
- **Định tuyến khi Thiếu Nguồn (Người nộp hồ sơ `No Txn`):** Chấm điểm người nộp hồ sơ `No Txn` bằng bộ kết hợp đầy đủ 3 nguồn (cho phép nhóm `"Missing"` áp dụng mức phạt WoE âm) giữ được Gini OOT cao hơn một chút (`16.76%` so với `16.17%`) và bám sát rủi ro thực tế (PD `9.07%` so với thực tế `10.88%`), trong khi phương án dự phòng `40/60/0` hiệu chuẩn theo nhóm (PD `8.75%`–`8.93%`) khắc phục tình trạng dự báo thấp của cách tiếp cận đơn giản.

---

## 6. Hạn chế, Rủi ro & Giám sát Liên tục

- **Các Cửa sổ Hình thành Kết quả 12 Tháng Chồng lấn:** Do tất cả các snapshot đều thuộc năm `2024`, kết quả của tập Train `Jan–Sep` chồng lấn về mặt thời gian với các snapshot OOT `Oct–Dec`; các kiểm định ngược theo tháng với cửa sổ mở rộng (`Jul–Dec 2024`) nên được hiểu là kiểm tra độ ổn định hồi cứu thay vì mô phỏng huấn luyện lại hằng tháng trong thực tế.
- **Biến động Vĩ mô Q4 / Giám sát Hệ số Chặn:** Tỷ lệ vỡ nợ tăng từ `6.12%` (Train) lên `7.27%` (OOT Q4) mặc dù PSI ở mức Xanh (`0.00309`), đi kèm mức dịch chuyển đặc tính `-1.154 pt`. Giám sát tỷ lệ nợ xấu thực tế theo Hạng Rủi ro hằng quý và hiệu chuẩn lại hệ số chặn ánh xạ điểm sang PD nếu điều kiện vĩ mô xấu đi.
- **Khả năng Phân tách Yếu đối với Tài khoản `No Txn` (Khách hàng mới với ngân hàng):** Do các tài khoản thực sự `No Txn` có tỷ lệ vỡ nợ OOT `10.88%` với Gini chỉ `16.17%–16.76%`, cần áp dụng ngưỡng phê duyệt chặt chẽ hơn hoặc bổ sung xác minh thu nhập/tài sản bảo đảm cho phân khúc này.

---

## 7. Sản phẩm Bàn giao cho Vận hành & Hướng dẫn Nhanh

### Sản phẩm Bàn giao (`data/scorecard/`, `scripts/` & Báo cáo Kiểm định)

| Sản phẩm Bàn giao | Nội dung & Mục đích |
| :--- | :--- |
| [scorecard_model2_combined_m3.csv](data/scorecard/scorecard_model2_combined_m3.csv) | Bảng điểm `M3_Bal` 16 biến (`88` nhóm) với các ngưỡng cắt DP chính xác `Lower_Bound` / `Upper_Bound` |
| [scorecard_model1_separated_subscorecards.csv](data/scorecard/scorecard_model1_separated_subscorecards.csv) | Các thẻ điểm con `S1`/`S2`/`S3` gồm 15 biến (`83` nhóm) với ngưỡng chính xác |
| [scorecard_risk_grades.csv](data/scorecard/scorecard_risk_grades.csv) | Định nghĩa Hạng Rủi ro PDO 20 điểm (`A`–`F`, khoảng Odds & PD) |
| [scorecard_runtime_config.json](data/scorecard/scorecard_runtime_config.json) | Cấu hình vận hành tách biệt (hằng số Siddiqi, quy tắc NPL, giá trị dự phòng trung tính, công thức tổng hợp định tuyến tự động của Model 1) |
| [Credit_Scorecard_Interactive.xlsx](data/scorecard/Credit_Scorecard_Interactive.xlsx) | Công cụ tính toán tương tác với danh sách thả xuống (các tab `Overview`, `Combined_M3_Scorecard`, `Separated_Blend_Scorecard`, và các tab tra cứu hỗ trợ chế độ Đầy đủ, Hồ sơ mỏng và Khách hàng mới) |
| [`scripts/predict.py`](scripts/predict.py) | Công cụ dòng lệnh (CLI) chấm điểm theo lô độc lập cho vận hành (CSV thô → điểm, hạng, loại trực tiếp do NPL, mã lý do, mã nhóm) |
| [VALIDATION_SUMMARY_2025.md](VALIDATION_SUMMARY_2025.md) | Báo cáo kiểm định tuyến phòng thủ thứ 2 sau triển khai năm 2025 (kết luận `8 Green, 3 Amber, 0 Red`, kiểm định ngược theo Hạng `A–F` & biểu đồ) |

### Cách Tái lập & Sử dụng
1. **Chạy lại quy trình phát triển & kiểm định:** Thực thi các notebook theo thứ tự trong `scripts/`: **`1` → `2` → `3` → `4.1` & `4.2` → `5` → `6` → `7`**.
2. **Chấm điểm lô dữ liệu thô qua CLI:** Chạy `python scripts/predict.py` trên các tệp CSV `customer_info`, `cic_bureau`, và `transaction_history` (minh họa trong [6. Inference_and_Scoring.ipynb](scripts/6.%20Inference_and_Scoring.ipynb)).
3. **Chấm điểm tương tác trên Excel:** Mở [Credit_Scorecard_Interactive.xlsx](data/scorecard/Credit_Scorecard_Interactive.xlsx) (mở đầu ở tab `Overview`) và chọn thuộc tính của người nộp hồ sơ từ các danh sách thả xuống màu vàng.
4. **Chấm điểm bằng lập trình Python:** Gọi `score_customer()` trong [5. Scorecard_Conversion_and_Validation.ipynb](scripts/5.%20Scorecard_Conversion_and_Validation.ipynb) sử dụng giá trị thô của người nộp hồ sơ (`{"dti_cic": 0.049, ...}`) hoặc nhãn nhóm đã định dạng.
