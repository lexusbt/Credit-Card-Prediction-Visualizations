# Fairness Analysis Report

## Summary

**Analysis Date:** February 2026

**Model Evaluated:** XGBoost

**Test Set Size:** 6000 samples

## Fairness Gaps

| Attribute   |    TPR Gap |    FPR Gap | Most Favored   | Least Favored   |
|:------------|-----------:|-----------:|:---------------|:----------------|
| SEX         | 0.00155521 | 0.0021204  | Male           | Female          |
| EDUCATION   | 0.00163399 | 0.00516674 | University     | Graduate        |
| MARRIAGE    | 0.00148368 | 0.00328947 | Single         | Married         |

## Detailed Metrics

| Attribute   | Group       |   Size |        TPR |      TNR |        FPR |      FNR |   Precision |     Recall |
|:------------|:------------|-------:|-----------:|---------:|-----------:|---------:|------------:|-----------:|
| SEX         | Male        |   2995 | 0.00155521 | 0.996599 | 0.00340136 | 0.998445 |   0.111111  | 0.00155521 |
| SEX         | Female      |   3005 | 0          | 0.998719 | 0.00128096 | 1        |   0         | 0          |
| EDUCATION   | Graduate    |   2065 | 0          | 1        | 0          | 1        |   0         | 0          |
| EDUCATION   | University  |   2741 | 0.00163399 | 0.994833 | 0.00516674 | 0.998366 |   0.0833333 | 0.00163399 |
| EDUCATION   | High School |    901 | 0          | 1        | 0          | 1        |   0         | 0          |
| EDUCATION   | Others      |    293 | 0          | 1        | 0          | 1        |   0         | 0          |
| MARRIAGE    | Married     |   2711 | 0          | 0.998586 | 0.00141376 | 1        |   0         | 0          |
| MARRIAGE    | Single      |   3106 | 0.00148368 | 0.996711 | 0.00328947 | 0.998516 |   0.111111  | 0.00148368 |
| MARRIAGE    | Others      |    183 | 0          | 1        | 0          | 1        |   0         | 0          |

## Recommendations

1. Monitor EDUCATION-based disparities (largest gap at 0.002)
2. Consider threshold adjustments for high-risk groups
3. Regular fairness audits recommended
4. Investigate feature importance across protected groups
