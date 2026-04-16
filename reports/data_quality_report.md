# Data Quality Report

## Dataset Overview
- **Source**: UCI Credit Card Clients
- **Rows**: 30,000
- **Columns**: 25
- **Time Period**: April-September 2005

## Completeness
| Metric | Value |
|--------|-------|
| Missing Values | 0 (0%) |
| Complete Rows | 30,000 (100%) |
| Duplicate Rows | 0 (0%) |

## Column Quality

| Column | Data Type | Unique Values | Missing | Outliers | Issues |
|--------|-----------|----------------|---------|----------|--------|
| ID | int64 | 30,000 | 0% | None | None |
| LIMIT_BAL | float64 | 81 | 0% | Yes* | High-value customers |
| SEX | int64 | 2 | 0% | None | Valid categories |
| EDUCATION | int64 | 7 | 0% | None | Needs consolidation |
| MARRIAGE | int64 | 4 | 0% | None | Needs consolidation |
| AGE | int64 | 56 | 0% | Yes* | Ages 21-79 normal |
| PAY_0 to PAY_6 | int64 | 11 | 0% | Yes* | -2 to 8 valid range |
| BILL_AMT1-6 | float64 | Many | 0% | Yes* | Large bills normal |
| PAY_AMT1-6 | float64 | Many | 0% | Yes* | Zero payments valid |

*Outliers retained as they represent legitimate credit behavior

## Class Distribution
- **Default (1)**: 6,636 (22.1%)
- **Non-Default (0)**: 23,364 (77.9%)
- **Imbalance Ratio**: 3.52:1

## Statistical Summary

### Credit Limit (LIMIT_BAL)
- Mean: ,484
- Median: ,000
- Std Dev: ,747
- Min: ,000
- Max: ,000,000

### Age
- Mean: 35.5 years
- Median: 34 years
- Std Dev: 9.2 years
- Min: 21 years
- Max: 79 years

### Payment Status (PAY_0)
- -2 (No consumption): 2,759 (9.2%)
- -1 (Paid fully): 5,866 (19.6%)
- 0 (Revolving credit): 14,724 (49.1%)
- 1 (1 month delay): 3,688 (12.3%)
- 2 (2 months delay): 1,402 (4.7%)
- 3+ (Severe delay): 1,561 (5.2%)

## Data Quality Actions Taken
1. **EDUCATION**: Consolidated 0,5,6 → 4 ("Others")
2. **MARRIAGE**: Consolidated 0 → 3 ("Others")
3. **Outliers**: Retained all (domain-relevant)
4. **Missing Values**: None to handle
5. **Duplicates**: None to remove

## Recommendations
- Monitor EDUCATION and MARRIAGE encoding
- Consider external data enrichment
- Validate temporal stability with newer data
