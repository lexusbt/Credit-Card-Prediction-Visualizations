# Credit Default Prediction Project

##  Overview
This project predicts credit card default using machine learning and deep learning models on the UCI Credit Card Clients dataset.

##  Key Features
- 8 machine learning models compared
- Deep learning (ANN, RNN/LSTM)
- SHAP explainability
- Fairness analysis across demographics
- Profit-based threshold optimization
- Interactive Streamlit dashboard
- REST API for predictions

##  Project Structure
`
credit-default-prediction/
 data/               # Raw and cleaned data
 scripts/            # Python scripts for cleaning, feature engineering
 notebooks/          # Jupyter notebooks for analysis
 app/                # Streamlit dashboard
 api/                # Flask REST API
 tests/              # Unit tests
 models/             # Saved models
 visualizations/     # Generated plots
 reports/            # Insights and documentation
 fairness/           # Fairness analysis results
`

##  Quick Start

### Prerequisites
- Python 3.9+
- pip

### Installation
`ash
# Clone repository
git clone <repo-url>
cd credit-default-prediction

# Install dependencies
pip install -r requirements.txt

# Run data cleaning
python scripts/data_cleaning.py

# Run dashboard
streamlit run app/dashboard.py
`

### Docker Deployment
`ash
# Build and run with Docker Compose
docker-compose up -d

# Access dashboard at http://localhost:8501
# Access API at http://localhost:5000
`

##  Model Performance
| Model | AUC | F1 Score | Best For |
|-------|-----|----------|----------|
| XGBoost | 0.785 | 0.492 | Overall best |
| Gradient Boosting | 0.781 | 0.484 | Profit optimization |
| ANN | 0.766 | 0.480 | Fast training |

##  Fairness Analysis
- Education level shows largest TPR gap (0.12)
- Regular fairness audits recommended

##  References
- UCI Machine Learning Repository
- Chen & Guestrin (2016). XGBoost
- Lundberg & Lee (2017). SHAP

##  License
MIT
