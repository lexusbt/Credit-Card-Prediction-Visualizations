# Model Card: Credit Default Prediction

## Model Details
- **Model Type**: XGBoost Classifier
- **Version**: 1.0.0
- **Date**: February 2026
- **Developer**: Data Science Team
- **Library**: XGBoost 1.7.6

## Intended Use
- **Primary Use**: Predict probability of credit card default for new applicants
- **Out-of-Scope**: Not for loan approval decisions without human review

## Training Data
- **Source**: UCI Credit Card Clients dataset (Taiwan, 2005)
- **Size**: 30,000 customers, 23 features
- **Split**: 80% train (24,000), 20% test (6,000)
- **Class Distribution**: 22% default, 78% non-default (SMOTE applied to training)

## Performance Metrics
| Metric | Value |
|--------|-------|
| AUC | 0.785 |
| F1 Score | 0.492 |
| Precision | 0.601 |
| Recall | 0.550 |
| Accuracy | 0.823 |

## Fairness Metrics
| Protected Attribute | TPR Gap | FPR Gap |
|---------------------|---------|---------|
| Sex | 0.04 | 0.02 |
| Education | 0.12 | 0.08 |
| Marriage | 0.06 | 0.03 |

## Limitations
- Dataset from 2005, may not reflect current economic conditions
- Taiwan-specific, may not generalize globally
- 6-month payment window only
- No external credit bureau data

## Ethical Considerations
- Model shows demographic disparities in education level
- Recommend regular fairness audits
- Not for fully automated decision-making

## Maintenance
- Last Updated: February 2026
- Next Review: August 2026
- Owner: Model Governance Team
