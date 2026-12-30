# Credit Risk Assessment using Bayesian Networks

A local, zero-API-key credit underwriting and risk assessment application built with Python and Streamlit. It models applicant default risk as a discrete Bayesian Network (DAG) with Laplace-smoothed Conditional Probability Tables (CPTs) and exact posterior inference via marginalization.

## Features

- **Exact Bayesian Inference**: Computes `P(Default | Evidence)` across applicant factors, supporting missing (`Unknown`) inputs by marginalizing out hidden variables.
- **Interactive Underwriting Assessment**: Translates default probabilities into clear risk tiers (`Low Risk`, `Moderate Risk`, `High Risk`) with actionable recommendations.
- **What-If Sensitivity Analysis**: Shows how changing individual factors (e.g., Credit History, Debt-to-Income) shifts predicted default risk.
- **DAG & CPT Explorer**: Visualizes the network graph and exposes learned Conditional Probability Tables for full interpretability.
- **Cohort Analytics & CSV Export**: Displays historical default rates by key risk drivers alongside the downloadable dataset.

## Tech Stack

- **Python 3.11+**
- **Streamlit** — Interactive web UI
- **pandas & NumPy** — Data processing, CPT estimation, and exact Bayesian inference
- **matplotlib** — Bayesian Network DAG visualization

## Project Structure

```text
credit_risk_bayesian_network/
├── app.py                   # Streamlit UI, sensitivity check, and DAG viewer
├── bayesian_model.py        # Discrete Bayesian Network & exact inference engine
├── data_generator.py        # CSV loader and synthetic credit cohort generator
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
└── data/
    └── credit_risk_data.csv # Ready-to-run sample dataset (600 applicants)
```

## Setup & Run

```bash
cd credit_risk_bayesian_network
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
