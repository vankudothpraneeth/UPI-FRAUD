"""v2 innovation tests: streaming, rings, feedback, thresholds, interventions."""
import numpy as np
import pandas as pd
import pytest

from src.generator import generate_transactions
from src.model import FraudGuard
from src.v2 import (StreamingScorer, adaptive_threshold_experiment,
                    case_narrative, feedback_loop_experiment,
                    intervention_simulation, ollama_narrative,
                    recommend_intervention, ring_evaluation,
                    scam_context_ablation, streaming_benchmark)


@pytest.fixture(scope="module")
def guard():
    return FraudGuard(seed=7).fit(generate_transactions(n_legit=6000, seed=7))


@pytest.fixture(scope="module")
def scored(guard):
    return guard.scores()


def test_generator_v2_signals():
    df = generate_transactions(n_legit=2000, seed=3)
    assert "call_in_progress" in df and "ring_id" in df
    fraud_call = df.loc[df.typology == "new_payee_high_value",
                        "call_in_progress"].mean()
    legit_call = df.loc[df.is_fraud == 0, "call_in_progress"].mean()
    assert fraud_call > legit_call
    assert (df.loc[df.ring_id != "", "typology"]
            .isin(["mule_fan_in", "mule_fan_out"]).all())


def test_streaming_matches_batch(guard, scored):
    scorer = StreamingScorer(guard)
    scorer.warm(guard.featured.iloc[guard.train_idx])
    events = scored.head(50)
    streamed = [scorer.score_event(r)["hybrid_score"]
                for r in events.to_dict("records")]
    assert np.max(np.abs(np.array(streamed)
                         - events["hybrid_score"].to_numpy())) < 1e-9


def test_streaming_benchmark(guard):
    bench = streaming_benchmark(guard)
    assert bench["events"] > 0
    assert bench["p95_latency_ms"] >= bench["p50_latency_ms"] > 0
    assert bench["throughput_txn_per_sec"] > 0
    assert bench["max_abs_diff_vs_batch"] < 1e-9


def test_ring_detection(guard, scored):
    result = ring_evaluation(guard, scored)
    assert result["rings_in_test_period"] > 0
    assert 0 <= result["node_precision"] <= 1
    assert 0 <= result["ring_recall"] <= 1
    for ring in result["rings"]:
        assert ring["max_fan_in"] >= 4 and len(ring["nodes"]) >= 4


def test_feedback_loop_no_leakage_shape(guard):
    fb = feedback_loop_experiment(guard, n_alert_labels=60,
                                  n_uncertain_labels=20)
    assert fb["labels_collected"] == 80
    assert fb["eval_rows"] > 0 and fb["eval_frauds"] > 0
    for phase in ("before", "after"):
        assert 0 <= fb[phase]["precision_at_200"] <= 1
        assert 0 <= fb[phase]["recall_at_1pct_fpr"] <= 1


def test_adaptive_thresholds(guard):
    ad = adaptive_threshold_experiment(guard)
    assert ad["global_false_positives"] >= 0
    assert ad["adaptive_false_positives"] >= 0
    assert abs(ad["global_recall"] - ad["adaptive_recall"]) < 0.05


def test_interventions_graduated(scored):
    assert recommend_intervention(0.1) == "ALLOW"
    assert recommend_intervention(0.3) == "STEP-UP AUTH"
    assert recommend_intervention(0.6) == "COOLING-OFF HOLD"
    assert recommend_intervention(0.9) == "BLOCK"
    scam = pd.Series({"scam_context": 1.0})
    assert recommend_intervention(0.35, scam) == "COOLING-OFF HOLD"
    sim = intervention_simulation(scored)
    assert sum(sim["action_counts"].values()) == len(scored)
    assert sim["graduated"]["legit_customers_touched"] >= 0


def test_scam_ablation_and_narrative(guard, scored):
    abl = scam_context_ablation(guard)
    assert "delta_pr_auc" in abl
    top = scored.nlargest(1, "hybrid_score").iloc[0]
    text = case_narrative(top, guard.explain(top))
    assert "CASE" in text and "synthetic" in text.lower()
    # Ollama unreachable -> None, never faked.
    assert ollama_narrative(text, host="http://localhost:9",
                            timeout=0.5) is None
