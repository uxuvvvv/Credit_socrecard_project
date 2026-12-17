# Dự án Thẻ điểm Rủi ro Tín dụng Bán lẻ (Retail Credit Risk Scorecard)

Một quy trình chấm điểm tín dụng bán lẻ đầu-cuối (end-to-end) tuân thủ phương pháp Siddiqi (*Intelligent Credit Scoring*), so sánh **Thẻ điểm Kết hợp (Combined Scorecard) (`M3_Bal`, `16` biến)** với **Thẻ điểm Mô-đun Tách biệt 3 Nguồn (Separated 3-Source Modular Scorecard) (`15` biến)** trên **95,225 khách hàng đủ điều kiện theo chính sách (policy-eligible)**.

## Liên kết nhanh
- **[Tóm tắt Dự án  & Hướng dẫn Đọc (Executive Project Summary & Reader's Guide)](PROJECT_SUMMARY.md)** — Trình bày đầy đủ phương pháp luận (`NB 1–7`), các phát hiện, hạng rủi ro (risk grades) và chiến lược triển khai.
- **[Tóm tắt Thẩm định Mô hình Độc lập 2025 (2025 Independent Model Validation Summary)](VALIDATION_SUMMARY_2025.md)** — Bộ tài liệu giám sát sau triển khai của tuyến phòng thủ thứ 2 (2nd-line) trên `30,000` khoản giải ngân năm 2025 chưa từng được sử dụng (unseen) (`8 Green, 3 Amber, 0 Red` — Phê duyệt có điều kiện (Conditionally Approved)).
- **[Từ điển Dữ liệu (Data Dictionary)](DATA_DICTIONARY_SIMPLE.md)** — Định nghĩa các cột cho `customer_info.csv`, `cic_bureau.csv` và `transaction_history.csv`.
- **[Công cụ Chấm điểm Vận hành dạng Dòng lệnh (Production Scoring CLI)](scripts/predict.py)** — Công cụ suy luận (inference engine) độc lập, chuyển từ dữ liệu thô sang điểm số (chênh lệch `0` điểm so với môi trường phát triển).


## Cấu trúc Dự án
- `scripts/` — Các notebook tuần tự (`1` Làm sạch dữ liệu & Phân tích khám phá (EDA) → `2` Kỹ thuật tạo biến (Feature Engineering) → `3` Phân nhóm Trọng số bằng chứng Tối ưu (Optimal Weight of Evidence - WoE Binning) → `4.1` Mô hình Tách biệt (Separated Model) & `4.2` Mô hình Kết hợp (Combined Model) → `5` Chuyển đổi sang Thẻ điểm (Scorecard Conversion) → `6` Suy luận & Chấm điểm (Inference & Scoring) → `7` Thẩm định Độc lập (Independent Validation)) cùng với `predict.py`.
- `data/cleaned/`, `data/features/`, `data/woe/` — Các tập dữ liệu đã làm sạch và phân chia, các biến đã được tạo, quy tắc phân nhóm DP chính xác (`woe_bin_rules.json`), ma trận WoE được khớp trên tập Train, và đặc tả mô hình vô địch (champion specs).
- `data/scorecard/` — Các file CSV điểm số nguyên đã xuất, `scorecard_runtime_config.json` và `Credit_Scorecard_Interactive.xlsx`.
- `data/future_2025/` — Lô dữ liệu thẩm định năm 2025 chưa từng sử dụng (`30,000` khách hàng), `scored_2025.csv`, `scored_2025_bins.csv` và kết quả thực tế `outcomes_2025.csv`.
- `docs/images/` — Các biểu đồ đã xuất cho giai đoạn phát triển và giám sát thẩm định năm 2025.

## Nguồn Dữ liệu & Cách Tái tạo (Data Source & Reproduction)
Các tệp CSV dữ liệu thô và trung gian được lược bỏ khỏi GitHub do giới hạn dung lượng tệp, nhưng toàn bộ bộ dữ liệu đều có thể **tái tạo chính xác 100%** (reproducible) bằng các script cố định hạt giống ngẫu nhiên (deterministic seed) lưu trữ tại `docs/archive/data_gen/`:

```powershell
# Tái tạo bộ dữ liệu phát triển & OOT năm 2024 (SEED = 42) vào thư mục data/
python docs/archive/data_gen/data_gen.py

# Tái tạo bộ dữ liệu thẩm định sau triển khai năm 2025 (SEED = 2025) vào thư mục data/future_2025/
python docs/archive/data_gen/generate_2025_data.py
```

Sau đó, chạy tuần tự các Notebook từ `1` đến `6` sẽ tạo lại toàn bộ `data/cleaned/`, `data/features/`, `data/woe/`, `data/scorecard/` và `data/future_2025/scored_2025*.csv`.
