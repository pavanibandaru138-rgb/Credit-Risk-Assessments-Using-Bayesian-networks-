"""Discrete Bayesian Network for Credit Risk Assessment with Laplace-smoothed CPTs.

Implements exact posterior inference via marginalization/enumeration over a directed
acyclic graph (DAG) so the project runs reliably with only pandas and NumPy.
"""

from itertools import product
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class CreditRiskBayesianNetwork:
    """DAG-based Bayesian Network modeling applicant default probability."""

    # Directed edges: (parent, child)
    EDGES: List[Tuple[str, str]] = [
        ("IncomeLevel", "DebtToIncome"),
        ("IncomeLevel", "LoanAmount"),
        ("Employment", "CreditHistory"),
        ("CreditHistory", "Default"),
        ("DebtToIncome", "Default"),
        ("IncomeLevel", "Default"),
        ("LoanAmount", "Default"),
    ]

    NODES: List[str] = [
        "IncomeLevel",
        "Employment",
        "CreditHistory",
        "DebtToIncome",
        "LoanAmount",
        "Default",
    ]

    def __init__(self, alpha: float = 1.0):
        """Initialize with Laplace smoothing constant alpha."""
        self.alpha = alpha
        self.parents: Dict[str, List[str]] = {n: [] for n in self.NODES}
        for p, c in self.EDGES:
            self.parents[c].append(p)
        self.states: Dict[str, List[str]] = {}
        self.cpts: Dict[str, pd.DataFrame] = {}

    def fit(self, df: pd.DataFrame) -> "CreditRiskBayesianNetwork":
        """Estimate Conditional Probability Tables (CPTs) via smoothed MLE."""
        for node in self.NODES:
            self.states[node] = sorted(df[node].astype(str).unique().tolist())

        for node in self.NODES:
            node_states = self.states[node]
            node_parents = self.parents[node]

            if not node_parents:
                counts = df[node].value_counts().reindex(node_states, fill_value=0).astype(float)
                probs = (counts + self.alpha) / (counts.sum() + self.alpha * len(node_states))
                self.cpts[node] = pd.DataFrame({"state": node_states, "prob": probs.values})
            else:
                parent_combos = list(product(*[self.states[p] for p in node_parents]))
                grouped = df.groupby(node_parents + [node]).size().to_dict()
                rows = []
                for combo in parent_combos:
                    combo_counts = np.array(
                        [grouped.get(combo + (s,), 0) for s in node_states], dtype=float
                    )
                    probs = (combo_counts + self.alpha) / (
                        combo_counts.sum() + self.alpha * len(node_states)
                    )
                    for s, p in zip(node_states, probs):
                        row = {parent: val for parent, val in zip(node_parents, combo)}
                        row[node] = s
                        row["prob"] = float(p)
                        rows.append(row)
                self.cpts[node] = pd.DataFrame(rows)

        return self

    def _get_prob(self, node: str, assignment: Dict[str, str]) -> float:
        cpt = self.cpts[node]
        node_parents = self.parents[node]
        if not node_parents:
            match = cpt[cpt["state"] == assignment[node]]
            return float(match["prob"].iloc[0]) if not match.empty else 1e-6

        mask = cpt[node] == assignment[node]
        for p in node_parents:
            mask &= cpt[p] == assignment[p]
        match = cpt[mask]
        return float(match["prob"].iloc[0]) if not match.empty else 1e-6

    def _joint_prob(self, full_assignment: Dict[str, str]) -> float:
        prob = 1.0
        for node in self.NODES:
            prob *= self._get_prob(node, full_assignment)
        return prob

    def predict_default_proba(self, evidence: Dict[str, Optional[str]]) -> Dict[str, float]:
        """Compute exact posterior P(Default | evidence) via variable enumeration."""
        clean_ev = {k: v for k, v in evidence.items() if v is not None and v != "Unknown" and k in self.NODES}
        hidden_vars = [n for n in self.NODES if n != "Default" and n not in clean_ev]

        posteriors = {}
        for target_state in self.states["Default"]:
            total = 0.0
            hidden_domains = [self.states[v] for v in hidden_vars]
            for combo in product(*hidden_domains):
                assignment = dict(clean_ev)
                assignment["Default"] = target_state
                for var, val in zip(hidden_vars, combo):
                    assignment[var] = val
                total += self._joint_prob(assignment)
            posteriors[target_state] = total

        z = sum(posteriors.values())
        if z <= 0:
            return {s: 1.0 / len(self.states["Default"]) for s in self.states["Default"]}
        return {k: v / z for k, v in posteriors.items()}

    def decide_risk_tier(self, p_default: float) -> Tuple[str, str]:
        """Translate default probability into an actionable underwriting decision."""
        if p_default < 0.20:
            return "Low Risk", "Approve — Standard interest rate & terms."
        if p_default < 0.45:
            return "Moderate Risk", "Manual Review — Consider lower limit or collateral."
        return "High Risk", "Decline / Escalate — Require co-signer or higher down payment."

    def get_cpt_table(self, node: str) -> pd.DataFrame:
        """Return the learned CPT for display in the UI."""
        return self.cpts[node].copy()
