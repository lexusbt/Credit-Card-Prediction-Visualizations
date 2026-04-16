# Limitations

## 1. Country-Specific Dataset
- **Issue**: Data from Taiwanese bank only (2005)
- **Impact**: Results may not generalize to other countries/cultures
- **Mitigation**: Acknowledged in recommendations; suggest testing in new markets

## 2. Short Historical Time Window
- **Issue**: Only 6 months of payment history
- **Impact**: Cannot capture long-term credit behavior patterns
- **Mitigation**: Feature engineering extracted maximum signal; suggest longer windows

## 3. Observational Data Limitations
- **Issue**: Correlational, not causal
- **Impact**: Cannot determine why defaults occur, only associations
- **Mitigation**: SHAP for explainability; avoid causal claims

## 4. Model Generalization Constraints
- **Issue**: Models trained on 2005 data
- **Impact**: May not perform on modern credit patterns (COVID, economic changes)
- **Mitigation**: Recommend retraining on current data

## 5. Class Imbalance Challenges
- **Issue**: 22% default rate only
- **Impact**: Models biased toward majority class
- **Mitigation**: SMOTE applied only to training; test set remains realistic

## 6. Feature Limitations
- **Issue**: No external data (credit bureau scores, income, employment)
- **Impact**: Missing key predictive signals
- **Mitigation**: Acknowledged; recommend data enrichment

## 7. Temporal Stability Unknown
- **Issue**: No time-based validation split
- **Impact**: Unknown if patterns hold over time
- **Mitigation**: Cross-validation only; suggest temporal validation

## 8. Fairness Constraints
- **Issue**: Demographic disparities exist
- **Impact**: May perpetuate historical biases
- **Mitigation**: Fairness monitoring, documentation, human review

## 9. Computational Limitations
- **Issue**: RNN underperformed due to short sequences
- **Impact**: Deep learning not optimal for this dataset
- **Mitigation**: Focus on ensemble methods for production

## 10. Profit Model Simplifications
- **Issue**: Cost matrix assumed constant
- **Impact**: Real costs vary by customer
- **Mitigation**: Sensitivity analysis recommended
