# Fraud Detection in Financial Transactions

## 📌 Overview
This project implements an end-to-end fraud detection system for financial
transactions, with a strong focus on **business decision-making**, **cost-sensitive
evaluation**, and **production-ready code structure**.

The goal is not only to build predictive models, but to design a pipeline that
reflects real-world banking constraints such as fraud cost, customer friction,
and auditability.

---

## 🏦 Business Context
Financial fraud generates direct monetary losses for banks, while overly aggressive
controls can negatively impact customer experience through false positives.

The challenge is to balance:
- Fraud detection (recall)
- Customer friction (precision / false positives)
- Financial impact (cost-based decisions)

This project treats machine learning models as **decision support tools**, not
automatic decision-makers.

---

## 📊 Dataset
A public credit card transactions dataset was used.  
Due to privacy concerns, most features are anonymized. Only:
- `Amount` (transaction value)
- `Time` (relative time)

have direct business interpretation.

The dataset is **highly imbalanced**, reflecting real-world fraud scenarios.

---

## 🧠 Modeling Strategy

### Baseline
- Logistic Regression was used as a baseline model for interpretability.
- Initial evaluation highlighted that accuracy is not suitable for fraud problems.

### Threshold Optimization
- Model outputs are treated as **risk scores**.
- A decision threshold is optimized based on **total expected cost**, not default values.

### Cost Function
The decision process is driven by a custom cost function:

- False Negative (fraud not detected): high financial loss
- False Positive (legitimate transaction blocked): operational and customer cost

This allows threshold tuning based on economic impact rather than pure metrics.

---

## 🌳 Final Model
After evaluating multiple approaches:
- Logistic Regression
- Class-weight balancing
- Random Forest
- Gradient Boosting

**Random Forest** was selected as the final model, as it provided:
- Better risk ranking
- Lower total cost
- More stable behavior across thresholds
- Acceptable interpretability for regulated environments

---

## 🔍 Explainability
Explainability techniques were applied to ensure model transparency:
- Global feature importance
- Local explanations using SHAP values

These explanations support:
- Audit requirements
- Manual review processes
- Customer dispute handling

---

## 🧱 Project Structure

```text
fraud-detection/
├── src/
│   ├── data.py           # Data loading
│   ├── features.py       # Feature handling and scaling
│   ├── model.py          # Model abstraction
│   ├── threshold.py      # Decision logic
│   ├── cost.py           # Cost computation
│   ├── pipeline.py       # End-to-end pipeline
│   └── __init__.py
│
├── notebooks/
│   ├── exploration.ipynb # Detailed analysis and decisions
│
├── data/
│   └── creditcard.csv
│
├── main.py               # Production-like entry point
└── README.md
