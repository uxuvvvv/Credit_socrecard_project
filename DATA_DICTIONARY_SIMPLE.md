# Data Dictionary

## 1. `data/customer_info.csv`

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `customer_id` | string | Unique customer identifier used to join across tables. |
| `snapshot_date` | date | Observation / scoring cut-off date (`YYYY-MM-DD`). |
| `age` | integer | Customer age in years as of `snapshot_date`. |
| `gender` | string | Customer gender. |
| `marital_status` | string | Customer marital status (e.g., Single, Married, Divorced, Widowed). |
| `num_dependents` | integer (nullable) | Number of financial dependents. |
| `education_level` | string | Highest completed education level. |
| `region` | string | Geographic region of residence. |
| `housing_status` | string | Residential housing status (e.g., Own_Outright, Mortgage, Rent, Living_With_Family). |
| `employment_type` | string | Primary employment classification (e.g., Salaried_Private, Salaried_State, Self_Employed, Freelance_Gig, Business_Owner). |
| `occupation_sector` | string | Industry / occupation sector of the customer. |
| `employment_tenure_months` | integer (nullable) | Duration at current job or business in months. |
| `monthly_income_vnd` | integer (nullable) | Declared gross monthly income in VND. |
| `bank_tenure_months` | integer | Length of customer relationship with the bank in months. |
| `num_bank_products` | integer | Total number of banking products currently held by the customer. |
| `application_channel` | string | Acquisition channel through which the credit product was originated. |
| `preferred_contact_channel` | string | Customer's preferred communication channel. |
| `product_type` | string | Primary credit product held with the bank (e.g., Credit_Card, Unsecured_Loan, Auto_Loan, Mortgage_Loan). |
| `existing_credit_limit_vnd` | integer | Credit limit or original loan amount at the bank in VND. |
| `max_dpd_12m` | integer | Maximum days past due observed in the 12 months following `snapshot_date` (outcome variable). |
| `default_12m` | integer | Binary target flag: `1` if the customer reached 90+ DPD within 12 months after `snapshot_date`, `0` otherwise. |

---

## 2. `data/cic_bureau.csv`

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `customer_id` | string | Customer identifier used to join with other tables. |
| `cic_report_date` | date | Date the CIC credit bureau report was pulled (`YYYY-MM-DD`). |
| `cic_score` | integer (nullable) | Credit bureau score reported by CIC (higher indicates lower credit risk). |
| `cic_debt_group_current` | integer | Current CIC debt classification across all credit institutions (`1` = Standard, `2` = Special Mention, `3` = Substandard, `4` = Doubtful, `5` = Loss). |
| `cic_worst_debt_group_12m` | integer | Worst CIC debt group recorded in the past 12 months (`1`–`5`). |
| `cic_worst_debt_group_36m` | integer | Worst CIC debt group recorded in the past 36 months (`1`–`5`). |
| `cic_num_active_loans` | integer | Number of active installment loans across all credit institutions. |
| `cic_num_credit_cards` | integer | Number of active credit cards across all credit institutions. |
| `cic_num_credit_institutions` | integer | Number of distinct banks or finance companies reporting active credit facilities. |
| `cic_num_closed_accounts_36m` | integer | Number of credit accounts closed or paid off in the past 36 months. |
| `cic_guarantee_flag` | integer | Binary indicator (`1`/`0`) of whether the customer is a guarantor or co-signer on another loan. |
| `cic_card_limit_vnd` | integer (nullable) | Total revolving credit card limit across all institutions in VND. |
| `cic_card_balance_vnd` | integer (nullable) | Total current credit card balance across all institutions in VND. |
| `cic_total_credit_limit_vnd` | integer | Combined credit limits and original loan facilities across all institutions in VND. |
| `cic_total_outstanding_debt_vnd` | integer | Total current outstanding debt across all loans and credit cards in VND. |
| `cic_credit_utilization_ratio` | float | Ratio of total outstanding debt to total credit limit. |
| `cic_monthly_debt_obligation_vnd` | integer (nullable) | Estimated total monthly debt repayment obligation across all institutions in VND. |
| `cic_num_inquiries_3m` | integer | Number of hard credit bureau inquiries in the past 3 months. |
| `cic_num_inquiries_12m` | integer | Number of hard credit bureau inquiries in the past 12 months. |
| `cic_months_since_oldest_account` | integer (nullable) | Age of the customer's oldest reported credit account in months. |
| `cic_num_dpd30_last_12m` | integer | Number of 30+ days past due delinquency occurrences in the past 12 months. |
| `cic_has_npl_history_36m` | integer | Binary flag (`1`/`0`) indicating any Non-Performing Loan (debt group 3–5) history in the past 36 months. |

---

## 3. `data/transaction_history.csv`

| Column | Data Type | Description |
| :--- | :--- | :--- |
| `txn_id` | string | Transaction identifier. |
| `customer_id` | string | Customer identifier used to join with other tables. |
| `txn_date` | date | Transaction posting date (`YYYY-MM-DD`). |
| `txn_type` | string | Transaction category (e.g., SALARY_CREDIT, TRANSFER_IN, CASH_DEPOSIT, LOAN_REPAYMENT, LIVING_EXPENSE, TRANSFER_OUT, CASH_ADVANCE_ATM, HIGH_RISK_SPEND, LATE_FEE_CHARGE). |
| `direction` | string | Cashflow direction (`CREDIT` for inflow, `DEBIT` for outflow). |
| `channel` | string | Execution channel of the transaction (e.g., AUTO_DEBIT, MOBILE_APP, POS, ONLINE_ECOM, ATM, BRANCH). |
| `amount_vnd` | integer | Transaction amount in VND. |
| `txn_status` | string | Transaction settlement status (`SUCCESS` or `FAILED_NSF`). |
| `balance_after_txn_vnd` | integer (nullable) | Account balance in VND immediately after the transaction. |
| `is_international_txn` | integer | Binary flag (`1`/`0`) indicating whether the transaction was cross-border / international. |
