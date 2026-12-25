"""Hybrid scoring: gradient boosting + logistic baseline + AML rules."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, build_features
from .generator import generate_transactions
from .rules import rule_hits, rules_score

HYBRID_ML_WEIGHT = 0.7


class FraudGuard:
    """Trains on the first 70% of time, evaluates/scores on the rest."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.gb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_depth=4, random_state=seed)
        self.lr = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        self.featured: pd.DataFrame | None = None
        self.train_idx: np.ndarray | None = None
        self.test_idx: np.ndarray | None = None

    def fit(self, df: pd.DataFrame | None = None) -> "FraudGuard":
        if df is None:
            df = generate_transactions(seed=self.seed)
        self.featured = build_features(df)
        split = int(len(self.featured) * 0.7)
        self.train_idx = np.arange(split)
        self.test_idx = np.arange(split, len(self.featured))
        X = self.featured[FEATURES].to_numpy()
        y = self.featured["is_fraud"].to_numpy()
        self.gb.fit(X[self.train_idx], y[self.train_idx])
        self.lr.fit(X[self.train_idx], y[self.train_idx])
        return self

    def scores(self, idx: np.ndarray | None = None) -> pd.DataFrame:
        """Rules / logistic / gradient-boosting / hybrid scores for rows."""
        if self.featured is None:
            raise RuntimeError("Call fit() first")
        if idx is None:
            idx = self.test_idx
        frame = self.featured.iloc[idx].copy()
        X = frame[FEATURES].to_numpy()
        frame["rules_score"] = rules_score(frame).to_numpy()
        frame["logistic_score"] = self.lr.predict_proba(X)[:, 1]
        frame["ml_score"] = self.gb.predict_proba(X)[:, 1]
        frame["hybrid_score"] = (
            HYBRID_ML_WEIGHT * frame["ml_score"]
            + (1 - HYBRID_ML_WEIGHT) * frame["rules_score"])
        return frame

    def explain(self, row: pd.Series) -> list[str]:
        """Human-readable top reasons for an alert (rules + feature signals)."""
        reasons = [why for _, _, why in rule_hits(row)]
        if row["payee_fan_in_24h"] >= 3 and not any("fan-in" in r for r in reasons):
            reasons.append(f"Payee fan-in: {int(row['payee_fan_in_24h'])} distinct payers in 24h")
        if row["amount_zscore"] >= 2.5 and not any("standard deviations" in r for r in reasons):
            reasons.append(f"Amount {row['amount_zscore']:.1f}σ above payer's typical amount")
        if row["payer_count_1h"] >= 3 and not any("one hour" in r for r in reasons):
            reasons.append(f"Velocity: {int(row['payer_count_1h'])} payments in the last hour")
        return reasons or ["Model score elevated on combined weak signals"]


def risk_band(score: float) -> str:
    if score >= 0.75:
        return "BLOCK / HOLD"
    if score >= 0.45:
        return "ALERT — analyst review"
    if score >= 0.20:
        return "MONITOR"
    return "ALLOW"
