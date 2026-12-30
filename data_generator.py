"""Dataset loader and synthetic credit-risk data generator."""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "credit_risk_data.csv"


def load_credit_data(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the credit risk CSV dataset, generating a synthetic fallback if missing."""
    if csv_path.exists():
        return pd.read_csv(csv_path)
    df = generate_synthetic_credit_data(n_samples=600)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def generate_synthetic_credit_data(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    """Generate a categorical credit-risk cohort suitable for Bayesian Network learning."""
    rng = np.random.default_rng(seed)
    income_levels = rng.choice(["Low", "Medium", "High"], size=n_samples, p=[0.30, 0.45, 0.25])
    employment = rng.choice(["Unstable", "Stable", "Tenured"], size=n_samples, p=[0.22, 0.50, 0.28])
    credit_history = rng.choice(["Poor", "Fair", "Good"], size=n_samples, p=[0.20, 0.35, 0.45])
    debt_to_income, loan_amount, default_status = [], [], []

    for inc, emp, ch in zip(income_levels, employment, credit_history):
        if inc == "Low":
            dti = rng.choice(["High", "Medium", "Low"], p=[0.50, 0.35, 0.15])
            amt = rng.choice(["Small", "Medium", "Large"], p=[0.35, 0.40, 0.25])
        elif inc == "Medium":
            dti = rng.choice(["High", "Medium", "Low"], p=[0.25, 0.45, 0.30])
            amt = rng.choice(["Small", "Medium", "Large"], p=[0.25, 0.50, 0.25])
        else:
            dti = rng.choice(["High", "Medium", "Low"], p=[0.12, 0.33, 0.55])
            amt = rng.choice(["Small", "Medium", "Large"], p=[0.20, 0.40, 0.40])

        p_def = 0.06
        if ch == "Poor":
            p_def += 0.38
        elif ch == "Fair":
            p_def += 0.14
        if dti == "High":
            p_def += 0.26
        elif dti == "Medium":
            p_def += 0.09
        if inc == "Low":
            p_def += 0.14
        if emp == "Unstable":
            p_def += 0.12
        elif emp == "Tenured":
            p_def -= 0.04
        if amt == "Large" and inc != "High":
            p_def += 0.10

        p_def = float(np.clip(p_def, 0.02, 0.94))
        default_status.append("Yes" if rng.random() < p_def else "No")
        debt_to_income.append(dti)
        loan_amount.append(amt)

    return pd.DataFrame({
        "applicant_id": [f"APP{i:04d}" for i in range(1, n_samples + 1)],
        "IncomeLevel": income_levels,
        "Employment": employment,
        "CreditHistory": credit_history,
        "DebtToIncome": debt_to_income,
        "LoanAmount": loan_amount,
        "Default": default_status,
    })
