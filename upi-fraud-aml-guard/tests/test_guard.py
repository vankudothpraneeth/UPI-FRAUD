import numpy as np
import pandas as pd
import pytest

from src.evaluate import (comparison_table, failure_analysis, precision_at_budget,
                          recall_at_fpr, savings_estimate)
from src.features import FEATURES, build_features
from src.generator import TYPOLOGIES, generate_transactions
from src.model import FraudGuard, risk_band
from src.rules import rule_hits, rules_score


@pytest.fixture(scope="module")
def df():
    return generate_transactions(n_legit=6000, seed=7)


@pytest.fixture(scope="module")
def guard(df):
    return FraudGuard(seed=7).fit(df)


def test_generator_deterministic_and_labelled(df):
    again = generate_transactions(n_legit=6000, seed=7)
    pd.testing.assert_frame_equal(df, again)
    rate = df["is_fraud"].mean()
    assert 0.005 < rate < 0.15  # fraud count is fixed; rate falls as n_legit grows
    assert set(df.loc[df.is_fraud == 1, "typology"]) <= set(TYPOLOGIES)
    assert (df["amount_inr"] > 0).all()


def test_features_causal_columns(df):
    featured = build_features(df)
    for col in FEATURES:
        assert col in featured.columns
        assert featured[col].notna().all()
    # First transaction can have no history.
    assert featured.iloc[0]["payer_count_24h"] == 0


def test_structuring_typology_below_threshold(df):
    s = df[df.typology == "structuring"]
    assert len(s) > 0 and (s["amount_inr"] < 10000).all()


def test_rules_fire_on_obvious_fraud(df):
    featured = build_features(df)
    scores = rules_score(featured)
    assert scores[df.set_index(featured.index)["is_fraud"] == 1].mean() > \
        scores[df.set_index(featured.index)["is_fraud"] == 0].mean()


def test_hybrid_beats_rules_pr_auc(guard):
    table = comparison_table(guard.scores())
    assert table.loc["Hybrid ML + rules", "pr_auc"] > table.loc["Rules only", "pr_auc"]
    assert table.loc["Hybrid ML + rules", "pr_auc"] > 0.5


def test_eval_math():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.4, 0.8, 0.1, 0.2])
    assert precision_at_budget(y, s, budget=2) == 0.5
    assert 0 <= recall_at_fpr(y, s, 0.34) <= 1


def test_savings_and_failure_analysis(guard):
    test = guard.scores()
    sav = savings_estimate(test)
    assert sav["alerts_reviewed"] == 200 and sav["frauds_caught"] > 0
    fa = failure_analysis(test)
    assert (fa["caught"] + fa["missed"] == fa["total"]).all()


def test_explain_and_bands(guard):
    test = guard.scores()
    top = test.nlargest(1, "hybrid_score").iloc[0]
    assert guard.explain(top)
    assert risk_band(0.9) == "BLOCK / HOLD"
    assert risk_band(0.1) == "ALLOW"


def test_api_score():
    from fastapi.testclient import TestClient
    from api import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/score", json={"amount_inr": 9500, "payer_count_1h": 8,
                                    "payee_fan_in_24h": 12, "payee_novelty": 1})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["hybrid_score"] <= 1 and body["reasons"]
