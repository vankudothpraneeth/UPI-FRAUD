"""Reproduce v2 metrics: python scripts_evaluate_v2.py

Writes results/v2_metrics.json. Latency numbers vary by machine; all
detection metrics are deterministic (seed 42).
"""
import json
from pathlib import Path

from src.evaluate import comparison_table
from src.model import FraudGuard
from src.v2 import (adaptive_threshold_experiment, feedback_loop_experiment,
                    intervention_simulation, ring_evaluation,
                    scam_context_ablation, streaming_benchmark)

if __name__ == "__main__":
    guard = FraudGuard().fit()
    test = guard.scores()
    rings = ring_evaluation(guard, test)
    metrics = {
        "data": {"rows": int(len(guard.featured)),
                 "fraud_rate": round(float(guard.featured["is_fraud"].mean()), 4),
                 "test_frauds": int(test["is_fraud"].sum()),
                 "note": "synthetic data, seed 42"},
        "v2_hybrid_table": comparison_table(test).to_dict(orient="index"),
        "streaming": streaming_benchmark(guard),
        "mule_rings": {k: v for k, v in rings.items() if k != "rings"},
        "feedback_loop": feedback_loop_experiment(guard),
        "adaptive_thresholds": adaptive_threshold_experiment(guard),
        "interventions": intervention_simulation(test),
        "scam_context_ablation": scam_context_ablation(guard),
    }
    print(json.dumps(metrics, indent=2))
    out = Path("results/v2_metrics.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nWrote {out}")
