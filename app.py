"""
Credit Risk Assessment with Bayesian Networks (Streamlit)
---------------------------------------------------------
An interactive, zero-API-key credit underwriting app powered by a discrete
Bayesian Network with Laplace-smoothed Conditional Probability Tables (CPTs)
and exact posterior inference over applicant financial profiles.
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from bayesian_model import CreditRiskBayesianNetwork
from data_generator import load_credit_data

st.set_page_config(
    page_title="Credit Risk Bayesian Network",
    page_icon="🏦",
    layout="wide",
)


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_credit_data()


@st.cache_resource
def get_trained_model(df: pd.DataFrame, alpha: float) -> CreditRiskBayesianNetwork:
    return CreditRiskBayesianNetwork(alpha=alpha).fit(df)


def draw_dag() -> plt.Figure:
    """Render the Bayesian Network DAG cleanly with matplotlib."""
    pos = {
        "IncomeLevel": (0.15, 0.72),
        "Employment": (0.15, 0.28),
        "DebtToIncome": (0.50, 0.80),
        "LoanAmount": (0.50, 0.50),
        "CreditHistory": (0.50, 0.20),
        "Default": (0.85, 0.50),
    }
    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    for parent, child in CreditRiskBayesianNetwork.EDGES:
        x1, y1 = pos[parent]
        x2, y2 = pos[child]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#4B5563", lw=1.8, shrinkA=28, shrinkB=28),
        )

    for node, (x, y) in pos.items():
        color = "#DC2626" if node == "Default" else "#1D4ED8"
        ax.scatter(x, y, s=2600, color=color, edgecolors="#FFFFFF", linewidths=2, zorder=3)
        ax.text(x, y, node, color="#FFFFFF", fontsize=9, fontweight="bold", ha="center", va="center", zorder=4)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.05, 0.95)
    ax.axis("off")
    ax.set_title("Credit Risk Bayesian Network Structure (DAG)", fontsize=12, fontweight="bold", pad=10)
    return fig


def main() -> None:
    df = get_data()

    st.title("🏦 Credit Risk Assessment — Bayesian Network")
    st.caption("Exact probabilistic inference P(Default | Evidence) with learned CPTs and zero paid APIs.")

    with st.sidebar:
        st.header("Model Settings")
        alpha = st.slider("Laplace Smoothing (α)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
        st.metric("Training Records", len(df))
        default_rate = (df["Default"] == "Yes").mean() * 100
        st.metric("Historical Default Rate", f"{default_rate:.1f}%")

    model = get_trained_model(df, alpha)

    tab_assess, tab_dag, tab_data = st.tabs(["🔍 Applicant Assessment", "🕸️ Network & CPTs", "📊 Cohort Explorer"])

    with tab_assess:
        st.subheader("Enter Applicant Evidence (set any field to 'Unknown' to marginalize it out)")
        c1, c2, c3 = st.columns(3)
        income = c1.selectbox("Income Level", ["Unknown"] + model.states["IncomeLevel"], index=2)
        employment = c2.selectbox("Employment Stability", ["Unknown"] + model.states["Employment"], index=2)
        credit_hist = c3.selectbox("Credit History", ["Unknown"] + model.states["CreditHistory"], index=2)

        c4, c5 = st.columns(2)
        dti = c4.selectbox("Debt-to-Income Ratio", ["Unknown"] + model.states["DebtToIncome"], index=2)
        loan_amt = c5.selectbox("Loan Amount", ["Unknown"] + model.states["LoanAmount"], index=2)

        evidence = {
            "IncomeLevel": income,
            "Employment": employment,
            "CreditHistory": credit_hist,
            "DebtToIncome": dti,
            "LoanAmount": loan_amt,
        }
        posteriors = model.predict_default_proba(evidence)
        p_yes = posteriors.get("Yes", 0.0)
        p_no = posteriors.get("No", 1.0 - p_yes)
        tier, action = model.decide_risk_tier(p_yes)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("P(Default = Yes)", f"{p_yes * 100:.1f}%")
        m2.metric("P(Default = No)", f"{p_no * 100:.1f}%")
        m3.metric("Risk Classification", tier)

        st.progress(min(max(p_yes, 0.0), 1.0))
        st.info(f"**Underwriting Recommendation:** {action}")

        # Sensitivity analysis: flip one variable at a time
        st.subheader("What-If Sensitivity Check")
        sens_rows = []
        for var in ["CreditHistory", "DebtToIncome", "IncomeLevel", "Employment", "LoanAmount"]:
            for state in model.states[var]:
                if state == evidence[var]:
                    continue
                alt_ev = dict(evidence)
                alt_ev[var] = state
                alt_p = model.predict_default_proba(alt_ev).get("Yes", 0.0)
                sens_rows.append({
                    "Factor Changed": var,
                    "New Value": state,
                    "Projected Default Prob (%)": round(alt_p * 100, 1),
                    "Change vs Baseline (pp)": round((alt_p - p_yes) * 100, 1),
                })
        sens_df = pd.DataFrame(sens_rows).sort_values("Projected Default Prob (%)")
        st.dataframe(sens_df, use_container_width=True, hide_index=True)

    with tab_dag:
        st.pyplot(draw_dag())
        selected_node = st.selectbox("Inspect Conditional Probability Table (CPT) for Node", model.NODES, index=5)
        st.dataframe(model.get_cpt_table(selected_node).round(4), use_container_width=True, hide_index=True)

    with tab_data:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Default Rate by Credit History (%)**")
            rate_ch = (df.groupby("CreditHistory")["Default"].apply(lambda s: (s == "Yes").mean() * 100)).round(1)
            st.bar_chart(rate_ch)
        with col_b:
            st.markdown("**Default Rate by Debt-to-Income (%)**")
            rate_dti = (df.groupby("DebtToIncome")["Default"].apply(lambda s: (s == "Yes").mean() * 100)).round(1)
            st.bar_chart(rate_dti)

        st.dataframe(df.head(50), use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Download Credit Dataset (CSV)",
            data=df.to_csv(index=False),
            file_name="credit_risk_data.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
