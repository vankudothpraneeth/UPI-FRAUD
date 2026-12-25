"""Evaluation: PR-AUC, recall at fixed FPR, precision@budget, savings."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# Stated assumptions for the cost-sensitive estimate (synthetic scenario only).
REVIEW_COST_INR = 150.0        # analyst cost per alert reviewed
FRAUD_RECOVERY_RATE = 0.80     # share of flagged fraud value assumed prevented


def recall_at_fpr(y: np.ndarray, score: np.ndarray, fpr: float = 0.01) -> float:
    neg = np.sort(score[y == 0])[::-1]
    if len(neg) == 0:
        return 0.0
    k = max(int(fpr * len(neg)) - 1, 0)
    threshold = neg[min(k, len(neg) - 1)]
    pos = score[y == 1]
    return float((pos >= threshold).mean()) if len(pos) else 0.0


def precision_at_budget(y: np.ndarray, score: np.ndarray, budget: int = 200) -> float:
    order = np.argsort(score)[::-1][:budget]
    return float(y[order].mean()) if len(order) else 0.0


def evaluate_scores(frame: pd.DataFrame, score_col: str) -> dict:
    y = frame["is_fraud"].to_numpy()
    s = frame[score_col].to_numpy()
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "recall_at_1pct_fpr": recall_at_fpr(y, s, 0.01),
        "precision_at_200_alerts": precision_at_budget(y, s, 200),
    }


def comparison_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for label, col in [("Rules only", "rules_score"),
                       ("Logistic regression", "logistic_score"),
                       ("Gradient boosting (ML)", "ml_score"),
                       ("Hybrid ML + rules", "hybrid_score")]:
        rows[label] = evaluate_scores(frame, col)
    return pd.DataFrame(rows).T.round(4)


def savings_estimate(frame: pd.DataFrame, score_col: str = "hybrid_score",
                     budget: int = 200) -> dict:
    """Illustrative prevented-loss estimate under stated assumptions."""
    top = frame.nlargest(budget, score_col)
    caught = top[top["is_fraud"] == 1]
    prevented = float(caught["amount_inr"].sum()) * FRAUD_RECOVERY_RATE
    review_cost = budget * REVIEW_COST_INR
    return {
        "alerts_reviewed": budget,
        "frauds_caught": int(len(caught)),
        "fraud_value_flagged_inr": float(caught["amount_inr"].sum()),
        "assumed_prevented_inr": prevented,
        "review_cost_inr": review_cost,
        "net_benefit_inr": prevented - review_cost,
        "assumptions": (f"{FRAUD_RECOVERY_RATE:.0%} of flagged fraud value prevented; "
                        f"Rs.{REVIEW_COST_INR:.0f} analyst cost per alert; synthetic data"),
    }


def failure_analysis(frame: pd.DataFrame, score_col: str = "hybrid_score",
                     budget: int = 200) -> pd.DataFrame:
    """Missed frauds by typology at the alert budget."""
    top_ids = set(frame.nlargest(budget, score_col)["txn_id"])
    frauds = frame[frame["is_fraud"] == 1].copy()
    frauds["caught"] = frauds["txn_id"].isin(top_ids)
    return (frauds.groupby("typology")["caught"]
            .agg(total="size", caught="sum")
            .assign(missed=lambda d: d["total"] - d["caught"],
                    catch_rate=lambda d: (d["caught"] / d["total"]).round(3))
            .sort_values("catch_rate"))
