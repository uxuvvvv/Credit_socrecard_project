# Từ điển Dữ liệu (Data Dictionary)

## 1. `data/customer_info.csv`

| Cột | Kiểu dữ liệu | Mô tả |
| :--- | :--- | :--- |
| `customer_id` | string | Mã định danh duy nhất của khách hàng, dùng để nối (join) giữa các bảng. |
| `snapshot_date` | date | Ngày quan sát / ngày chốt chấm điểm (`YYYY-MM-DD`). |
| `age` | integer | Tuổi của khách hàng (tính theo năm) tại `snapshot_date`. |
| `gender` | string | Giới tính của khách hàng. |
| `marital_status` | string | Tình trạng hôn nhân của khách hàng (ví dụ: Single, Married, Divorced, Widowed). |
| `num_dependents` | integer (nullable) | Số người phụ thuộc về tài chính. |
| `education_level` | string | Trình độ học vấn cao nhất đã hoàn thành. |
| `region` | string | Khu vực địa lý nơi cư trú. |
| `housing_status` | string | Tình trạng nhà ở (ví dụ: Own_Outright, Mortgage, Rent, Living_With_Family). |
| `employment_type` | string | Phân loại hình thức việc làm chính (ví dụ: Salaried_Private, Salaried_State, Self_Employed, Freelance_Gig, Business_Owner). |
| `occupation_sector` | string | Ngành nghề / lĩnh vực nghề nghiệp của khách hàng. |
| `employment_tenure_months` | integer (nullable) | Thời gian làm việc tại công việc hoặc hoạt động kinh doanh hiện tại (tính theo tháng). |
| `monthly_income_vnd` | integer (nullable) | Thu nhập gộp hàng tháng do khách hàng kê khai (VND). |
| `bank_tenure_months` | integer | Thời gian quan hệ của khách hàng với ngân hàng (tính theo tháng). |
| `num_bank_products` | integer | Tổng số sản phẩm ngân hàng khách hàng hiện đang sử dụng. |
| `application_channel` | string | Kênh tiếp nhận (acquisition channel) mà qua đó sản phẩm tín dụng được khởi tạo. |
| `preferred_contact_channel` | string | Kênh liên lạc ưa thích của khách hàng. |
| `product_type` | string | Sản phẩm tín dụng chính khách hàng đang sử dụng tại ngân hàng (ví dụ: Credit_Card, Unsecured_Loan, Auto_Loan, Mortgage_Loan). |
| `existing_credit_limit_vnd` | integer | Hạn mức tín dụng hoặc số tiền vay ban đầu tại ngân hàng (VND). |
| `max_dpd_12m` | integer | Số ngày quá hạn (Days Past Due - DPD) tối đa ghi nhận trong 12 tháng sau `snapshot_date` (biến kết quả). |
| `default_12m` | integer | Biến mục tiêu nhị phân: `1` nếu khách hàng quá hạn từ 90 ngày trở lên (90+ DPD) trong vòng 12 tháng sau `snapshot_date`, `0` nếu ngược lại. |

---

## 2. `data/cic_bureau.csv`

| Cột | Kiểu dữ liệu | Mô tả |
| :--- | :--- | :--- |
| `customer_id` | string | Mã định danh khách hàng, dùng để nối với các bảng khác. |
| `cic_report_date` | date | Ngày truy xuất báo cáo tín dụng từ Trung tâm Thông tin Tín dụng (CIC) (`YYYY-MM-DD`). |
| `cic_score` | integer (nullable) | Điểm tín dụng do CIC cung cấp (điểm càng cao thể hiện rủi ro tín dụng càng thấp). |
| `cic_debt_group_current` | integer | Nhóm nợ CIC hiện tại trên tất cả các tổ chức tín dụng (`1` = Nợ đủ tiêu chuẩn (Standard), `2` = Nợ cần chú ý (Special Mention), `3` = Nợ dưới tiêu chuẩn (Substandard), `4` = Nợ nghi ngờ (Doubtful), `5` = Nợ có khả năng mất vốn (Loss)). |
| `cic_worst_debt_group_12m` | integer | Nhóm nợ CIC xấu nhất ghi nhận trong 12 tháng gần nhất (`1`–`5`). |
| `cic_worst_debt_group_36m` | integer | Nhóm nợ CIC xấu nhất ghi nhận trong 36 tháng gần nhất (`1`–`5`). |
| `cic_num_active_loans` | integer | Số khoản vay trả góp đang hoạt động trên tất cả các tổ chức tín dụng. |
| `cic_num_credit_cards` | integer | Số thẻ tín dụng đang hoạt động trên tất cả các tổ chức tín dụng. |
| `cic_num_credit_institutions` | integer | Số ngân hàng hoặc công ty tài chính khác nhau báo cáo có cấp tín dụng đang hoạt động. |
| `cic_num_closed_accounts_36m` | integer | Số tài khoản tín dụng đã đóng hoặc đã tất toán trong 36 tháng gần nhất. |
| `cic_guarantee_flag` | integer | Chỉ báo nhị phân (`1`/`0`) cho biết khách hàng có phải là người bảo lãnh hoặc người đồng ký cho một khoản vay khác hay không. |
| `cic_card_limit_vnd` | integer (nullable) | Tổng hạn mức thẻ tín dụng tuần hoàn (revolving) trên tất cả các tổ chức (VND). |
| `cic_card_balance_vnd` | integer (nullable) | Tổng dư nợ thẻ tín dụng hiện tại trên tất cả các tổ chức (VND). |
| `cic_total_credit_limit_vnd` | integer | Tổng hạn mức tín dụng và số tiền cấp tín dụng ban đầu trên tất cả các tổ chức (VND). |
| `cic_total_outstanding_debt_vnd` | integer | Tổng dư nợ hiện tại trên tất cả các khoản vay và thẻ tín dụng (VND). |
| `cic_credit_utilization_ratio` | float | Tỷ lệ sử dụng hạn mức tín dụng (Credit Utilization Ratio): tỷ lệ giữa tổng dư nợ và tổng hạn mức tín dụng. |
| `cic_monthly_debt_obligation_vnd` | integer (nullable) | Ước tính tổng nghĩa vụ trả nợ hàng tháng trên tất cả các tổ chức (VND). |
| `cic_num_inquiries_3m` | integer | Số lần tra cứu tín dụng chính thức (hard inquiry) tại CIC trong 3 tháng gần nhất. |
| `cic_num_inquiries_12m` | integer | Số lần tra cứu tín dụng chính thức (hard inquiry) tại CIC trong 12 tháng gần nhất. |
| `cic_months_since_oldest_account` | integer (nullable) | Tuổi của tài khoản tín dụng lâu đời nhất được báo cáo của khách hàng (tính theo tháng). |
| `cic_num_dpd30_last_12m` | integer | Số lần quá hạn từ 30 ngày trở lên (30+ DPD) trong 12 tháng gần nhất. |
| `cic_has_npl_history_36m` | integer | Cờ nhị phân (`1`/`0`) cho biết khách hàng có lịch sử nợ xấu (Non-Performing Loan - NPL) (nhóm nợ 3–5) trong 36 tháng gần nhất hay không. |

---

## 3. `data/transaction_history.csv`

| Cột | Kiểu dữ liệu | Mô tả |
| :--- | :--- | :--- |
| `txn_id` | string | Mã định danh giao dịch. |
| `customer_id` | string | Mã định danh khách hàng, dùng để nối với các bảng khác. |
| `txn_date` | date | Ngày hạch toán giao dịch (`YYYY-MM-DD`). |
| `txn_type` | string | Loại giao dịch (ví dụ: SALARY_CREDIT, TRANSFER_IN, CASH_DEPOSIT, LOAN_REPAYMENT, LIVING_EXPENSE, TRANSFER_OUT, CASH_ADVANCE_ATM, HIGH_RISK_SPEND, LATE_FEE_CHARGE). |
| `direction` | string | Chiều dòng tiền (`CREDIT` là tiền vào, `DEBIT` là tiền ra). |
| `channel` | string | Kênh thực hiện giao dịch (ví dụ: AUTO_DEBIT, MOBILE_APP, POS, ONLINE_ECOM, ATM, BRANCH). |
| `amount_vnd` | integer | Số tiền giao dịch (VND). |
| `txn_status` | string | Trạng thái quyết toán giao dịch (`SUCCESS` hoặc `FAILED_NSF`). |
| `balance_after_txn_vnd` | integer (nullable) | Số dư tài khoản (VND) ngay sau khi thực hiện giao dịch. |
| `is_international_txn` | integer | Cờ nhị phân (`1`/`0`) cho biết giao dịch có phải là giao dịch xuyên biên giới / quốc tế hay không. |
