# Insights Summary

## Payment Behavior Patterns

### Key Findings
1. **Temporal Deterioration**
   - Defaulters show progressively worse payment status over 6 months
   - Average payment status: 0.1 → 0.7 (defaulters) vs -0.5 → -0.8 (non-defaulters)
   - **Business implication**: Monitor payment trends, not just current status

2. **Critical Thresholds**
   - Payment delay of 1 month: 2.3× increased default risk
   - Payment delay of 2+ months: 5.7× increased default risk
   - **Action**: Intervene after first missed payment

3. **Engineered Features Performance**
   - 
um_delayed_payments: +0.398 correlation (22% improvement over raw features)
   - max_payment_delay: +0.331 correlation
   - vg_payment_status: +0.282 correlation
   - **Insight**: Aggregated historical behavior outperforms single-month snapshots

## Demographic Patterns

### Education Gradient
| Education Level | Default Rate | Risk Ratio |
|----------------|--------------|------------|
| Graduate School | 18.2% | 1.0 (baseline) |
| University | 22.4% | 1.23× |
| High School | 26.8% | 1.47× |
| Others | 31.6% | 1.74× |

### Marriage Status
| Status | Default Rate | Notes |
|--------|--------------|-------|
| Married | 23.1% | Baseline |
| Single | 21.3% | Slightly lower risk |
| Others | 29.4% | Elevated risk |

### Age Trends
- **U-shaped risk curve**: Young (<25) and older (55+) show highest risk
- **Peak stability**: 35-45 age group (19.8% default rate)
- **Risk ratio**: 1.35× between lowest and highest groups

## Model Performance

### Best Model: XGBoost
- **AUC**: 0.785
- **F1 Score**: 0.492
- **Accuracy**: 0.823

### Feature Importance (Top 5)
1. 
um_delayed_payments (0.398) - Number of months with delay
2. PAY_0 (0.325) - Most recent payment status
3. max_payment_delay (0.331) - Worst delay in history
4. PAY_2 (0.264) - Payment status 2 months ago
5. PAY_3 (0.235) - Payment status 3 months ago

## Business Impact

### Profit Optimization
- **Optimal threshold**: 0.46 (vs default 0.5)
- **Profit improvement**: +,000 to +,000
- **Best model for profit**: Gradient Boosting ()

### Cost Implications
- False Negative (missed default): -,000
- False Positive (false alarm): -,000
- True Positive: +

## Fairness Considerations

### Largest Disparities
- **Education**: TPR gap of 0.12 between highest and lowest groups
- **Marriage**: TPR gap of 0.06
- **Sex**: TPR gap of 0.04 (smallest)

### Recommendations
1. Monitor education-based disparities
2. Consider group-specific thresholds
3. Regular fairness audits
4. Document potential disparate impact

## Key Takeaways

1. **Payment history dominates** - 8 of top 10 features are payment-related
2. **Recent behavior matters most** - PAY_0, PAY_2, PAY_3 in top 5
3. **Feature engineering works** - 22% improvement in predictive signal
4. **XGBoost outperforms deep learning** for this tabular data
5. **Fairness gaps exist** - Education level shows largest disparity
6. **Business value > accuracy** - Threshold optimization adds significant profit
