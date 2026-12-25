"""v2 innovations — measured, not just described.

1. Real-time streaming scorer (online features + latency benchmark)
2. Mule-ring detection (graph components over suspicious edges)
3. Analyst feedback loop / active learning (no test leakage)
4. Adaptive per-user thresholds
5. Intervention recommender + scam-context ablation
6. Investigator case-narrative generator (templated; Ollama optional)

All data synthetic; every number here is reproducible via
``python scripts_evaluate_v2.py``.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .evaluate import precision_at_budget, recall_at_fpr
from .features import FEATURES, FEATURES_V1, FeatureState
from .model import HYBRID_ML_WEIGHT, FraudGuard, risk_band
from .rules import rule_hits

# ---------------------------------------------------------------- streaming

class StreamingScorer:
    """Event-by-event scorer with online feature state.

    Warm it with history (``warm``), then ``score_event`` per transaction:
    features from state -> ML + rules -> hybrid -> state update. Identical
    feature code to batch (``FeatureState``), so no train/serve skew.
    """

    def __init__(self, guard: FraudGuard):
        self.guard = guard
        self.state = FeatureState()
        self.scored = 0

    def warm(self, df: pd.DataFrame) -> None:
        for row in df.sort_values("timestamp").to_dict("records"):
            self.state.transform(row)  # advance window pruning consistently
            self.state.update(row)

    def score_event(self, row: dict) -> dict:
        feats = self.state.transform(row)
        series = {**feats, "amount_inr": float(row["amount_inr"])}  # dict: faster than Series in hot path
        x = np.array([[feats[f] for f in FEATURES]], dtype=float)
        ml = float(self.guard.gb.predict_proba(x)[0, 1])
        rules = min(sum(w for _, w, _ in rule_hits(series)), 1.0)
        hybrid = HYBRID_ML_WEIGHT * ml + (1 - HYBRID_ML_WEIGHT) * rules
        self.state.update(row)
        self.scored += 1
        return {"hybrid_score": hybrid, "ml_score": ml, "rules_score": rules,
                "band": risk_band(hybrid),
                "intervention": recommend_intervention(hybrid, series),
                "reasons": self.guard.explain(series)}


def streaming_benchmark(guard: FraudGuard) -> dict:
    """Score the whole test period event-by-event; measure latency."""
    featured = guard.featured
    scorer = StreamingScorer(guard)
    scorer.warm(featured.iloc[guard.train_idx])
    test_raw = featured.iloc[guard.test_idx]
    latencies_ms, scores = [], []
    t_start = time.perf_counter()
    for row in test_raw.to_dict("records"):
        t0 = time.perf_counter()
        out = scorer.score_event(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        scores.append(out["hybrid_score"])
    elapsed = time.perf_counter() - t_start
    lat = np.array(latencies_ms)
    y = test_raw["is_fraud"].to_numpy()
    s = np.array(scores)
    batch = guard.scores()["hybrid_score"].to_numpy()
    return {
        "events": int(len(test_raw)),
        "p50_latency_ms": round(float(np.percentile(lat, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(lat, 95)), 3),
        "p99_latency_ms": round(float(np.percentile(lat, 99)), 3),
        "throughput_txn_per_sec": round(len(test_raw) / elapsed, 1),
        "streaming_recall_at_1pct_fpr": round(recall_at_fpr(y, s), 4),
        "max_abs_diff_vs_batch": float(np.max(np.abs(s - batch))),
    }

# ---------------------------------------------------------------- mule rings

def detect_rings(scored: pd.DataFrame, score_threshold: float = 0.45,
                 min_fan_in: int = 4) -> list[dict]:
    """Hub-centric mule-ring detection over suspicious edges.

    A payee receiving suspicious payments from >= ``min_fan_in`` distinct
    payers is a suspected mule hub; its ring is the hub plus those payers,
    extended with accounts sharing a device with ring members. Hub-centric
    rings (rather than one giant connected component) keep separate rings
    separate even when they share victims or cash-out accounts.
    """
    suspicious = scored[scored["hybrid_score"] >= score_threshold]
    fan_in = suspicious.groupby("payee_id")["payer_id"].nunique()
    hubs = fan_in[fan_in >= min_fan_in].index.tolist()
    device_payers = suspicious.groupby("device_id")["payer_id"].unique()
    payer_devices = suspicious.groupby("payer_id")["device_id"].unique()
    rings = []
    for hub in hubs:
        inbound = suspicious[suspicious["payee_id"] == hub]
        nodes = {hub} | set(inbound["payer_id"])
        # Shared-device extension: other suspicious payers on ring devices.
        for member in list(nodes):
            for device in payer_devices.get(member, []):
                nodes |= set(device_payers.get(device, []))
        outbound = suspicious[suspicious["payer_id"] == hub]
        edges = pd.concat([inbound, outbound]).drop_duplicates("txn_id")
        rings.append({
            "nodes": sorted(nodes),
            "hubs": [hub],
            "max_fan_in": int(fan_in[hub]),
            "txns": int(len(edges)),
            "value_inr": float(edges["amount_inr"].sum()),
            "mean_score": round(float(edges["hybrid_score"].mean()), 3),
        })
    return sorted(rings, key=lambda r: -r["value_inr"])


def ring_evaluation(guard: FraudGuard, scored: pd.DataFrame) -> dict:
    """Node- and ring-level precision/recall vs ground-truth rings.

    Ground truth: mule + its fan-in victims (from generator ring_id over
    the full dataset; cash-out ids are not labelled ring members).
    """
    rings = detect_rings(scored)
    flagged = set().union(*[set(r["nodes"]) for r in rings]) if rings else set()
    full = guard.featured
    truth_rows = full[full["ring_id"] != ""]
    truth_nodes, truth_rings = set(), {}
    for ring_id, grp in truth_rows.groupby("ring_id"):
        members = set(grp.loc[grp["typology"] == "mule_fan_in", "payer_id"])
        members |= set(grp.loc[grp["typology"] == "mule_fan_in", "payee_id"])
        truth_rings[ring_id] = members
        truth_nodes |= members
    # Only rings with activity in the scored (test) period are detectable.
    test_ring_ids = set(scored.loc[scored["ring_id"] != "", "ring_id"])
    detectable = {k: v for k, v in truth_rings.items() if k in test_ring_ids}
    detectable_nodes = set().union(*detectable.values()) if detectable else set()
    tp_nodes = len(flagged & detectable_nodes)
    node_precision = tp_nodes / len(flagged) if flagged else 0.0
    node_recall = tp_nodes / len(detectable_nodes) if detectable_nodes else 0.0
    rings_found = sum(
        1 for members in detectable.values()
        if any(len(members & set(r["nodes"])) >= max(3, len(members) // 2)
               for r in rings))
    return {
        "rings_detected": len(rings),
        "rings_in_test_period": len(detectable),
        "rings_found": rings_found,
        "ring_recall": round(rings_found / len(detectable), 4) if detectable else 0.0,
        "flagged_nodes": len(flagged),
        "node_precision": round(node_precision, 4),
        "node_recall": round(node_recall, 4),
        "rings": rings,
    }

# ------------------------------------------------------- analyst feedback loop

def feedback_loop_experiment(guard: FraudGuard, n_alert_labels: int = 150,
                             n_uncertain_labels: int = 50) -> dict:
    """Analyst feedback loop / active learning, cold-start protocol.

    Honest protocol (no test leakage): the deployed model starts cold,
    trained on only the first 20% of time. Analysts label 200 cases from
    the next period (top alerts + most uncertain; labels simulated from
    ground truth). The model retrains on cold-start data + upweighted
    feedback and is judged on the final 30% of time, which neither the
    base model nor the analysts ever saw. (With a fully-trained base
    model this synthetic data is already saturated — recall@1%FPR 1.0 —
    so the cold-start setting is where feedback value is measurable,
    exactly as in a real new deployment.)
    """
    featured = guard.featured
    n = len(featured)
    cold_end, feedback_end = int(n * 0.2), int(n * 0.7)
    X_all = featured[FEATURES].to_numpy()
    y_all = featured["is_fraud"].to_numpy()

    def train(X, y, w=None):
        model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_depth=4,
            random_state=guard.seed)
        model.fit(X, y, sample_weight=w)
        return model

    base = train(X_all[:cold_end], y_all[:cold_end])
    pool = guard.scores(np.arange(cold_end, feedback_end))
    eval_set = guard.scores(np.arange(feedback_end, n))

    def hybrid(frame, model):
        ml = model.predict_proba(frame[FEATURES].to_numpy())[:, 1]
        return (HYBRID_ML_WEIGHT * ml
                + (1 - HYBRID_ML_WEIGHT) * frame["rules_score"].to_numpy())

    pool = pool.assign(_score=hybrid(pool, base))
    top = pool.nlargest(n_alert_labels, "_score")
    rest = pool.drop(top.index)
    uncertain = rest.iloc[(rest["_score"] - 0.5).abs().argsort()
                          [:n_uncertain_labels]]
    labelled = pd.concat([top, uncertain])
    X_fb, y_fb = labelled[FEATURES].to_numpy(), labelled["is_fraud"].to_numpy()
    weights = np.concatenate([np.ones(cold_end), np.full(len(X_fb), 5.0)])
    retrained = train(np.vstack([X_all[:cold_end], X_fb]),
                      np.concatenate([y_all[:cold_end], y_fb]), weights)
    y_eval = eval_set["is_fraud"].to_numpy()
    before, after = hybrid(eval_set, base), hybrid(eval_set, retrained)
    return {
        "protocol": "cold-start base (first 20% of time); analyst labels "
                    "from middle period; evaluated on final 30% (unseen)",
        "labels_collected": int(len(labelled)),
        "labelled_frauds": int(y_fb.sum()),
        "eval_rows": int(len(eval_set)),
        "eval_frauds": int(y_eval.sum()),
        "before": {"precision_at_100": round(precision_at_budget(y_eval, before, 100), 4),
                   "precision_at_200": round(precision_at_budget(y_eval, before, 200), 4),
                   "recall_at_1pct_fpr": round(recall_at_fpr(y_eval, before), 4)},
        "after": {"precision_at_100": round(precision_at_budget(y_eval, after, 100), 4),
                  "precision_at_200": round(precision_at_budget(y_eval, after, 200), 4),
                  "recall_at_1pct_fpr": round(recall_at_fpr(y_eval, after), 4)},
    }


# ------------------------------------------------------- adaptive thresholds

def adaptive_threshold_experiment(guard: FraudGuard,
                                  target_recall: float = 0.98) -> dict:
    """Per-user thresholds vs one global threshold at the same recall.

    Each payer's threshold is offset by how risky their *legit* history
    looks (mean hybrid score on train-period legit txns): naturally
    noisy-but-legit users get a higher bar, quiet users a lower one.
    Offsets come from train only; the shared base threshold is then swept
    so both methods hit the same test recall, and false positives are
    compared (an oracle-matched comparison, labelled as such).
    """
    train_scored = guard.scores(guard.train_idx)
    legit = train_scored[train_scored["is_fraud"] == 0]
    baseline = legit.groupby("payer_id")["hybrid_score"].mean()
    median_base = float(baseline.median())
    test = guard.scores()
    offsets = test["payer_id"].map(baseline).fillna(median_base).to_numpy() - median_base
    y = test["is_fraud"].to_numpy()
    s = test["hybrid_score"].to_numpy()

    def fp_at_recall(effective_score):
        # Sweep threshold on effective score to hit target recall.
        fraud_scores = np.sort(effective_score[y == 1])[::-1]
        k = max(int(np.ceil(target_recall * len(fraud_scores))) - 1, 0)
        thr = fraud_scores[k]
        flagged = effective_score >= thr
        recall = float((flagged & (y == 1)).sum() / max((y == 1).sum(), 1))
        return int((flagged & (y == 0)).sum()), recall

    global_fp, global_recall = fp_at_recall(s)
    best_k = 2.0  # fixed a priori, not tuned on the test period
    adaptive_fp, adaptive_recall = fp_at_recall(s - best_k * offsets)
    return {
        "target_recall": target_recall,
        "global_false_positives": global_fp,
        "global_recall": round(global_recall, 4),
        "adaptive_false_positives": adaptive_fp,
        "adaptive_recall": round(adaptive_recall, 4),
        "adaptive_k": best_k,
        "fp_reduction_pct": round(100 * (global_fp - adaptive_fp) / global_fp, 1)
        if global_fp else 0.0,
        "note": "offsets from train legit history; base threshold oracle-matched "
                "to equal recall for comparison",
    }

# ------------------------------------------------------------- interventions

# Stated simulation assumptions (synthetic scenario only).
INTERVENTIONS = {
    "ALLOW": {"fraud_prevented": 0.0, "legit_friction_inr": 0},
    "STEP-UP AUTH": {"fraud_prevented": 0.50, "legit_friction_inr": 20},
    "COOLING-OFF HOLD": {"fraud_prevented": 0.85, "legit_friction_inr": 75},
    "BLOCK": {"fraud_prevented": 0.98, "legit_friction_inr": 200},
}


def recommend_intervention(score: float, row: pd.Series | None = None) -> str:
    """Graduated response instead of binary block/allow."""
    if row is not None and row.get("scam_context", 0) > 0 and score >= 0.30:
        # Victim likely on a call with the scammer: a cooling-off hold
        # breaks the script even at moderate scores.
        return "COOLING-OFF HOLD" if score < 0.75 else "BLOCK"
    if score >= 0.75:
        return "BLOCK"
    if score >= 0.45:
        return "COOLING-OFF HOLD"
    if score >= 0.20:
        return "STEP-UP AUTH"
    return "ALLOW"


def intervention_simulation(scored: pd.DataFrame) -> dict:
    """Cost-benefit of graduated interventions vs block-everything-alerted."""
    def simulate(actions: pd.Series) -> dict:
        prevented = friction = 0.0
        legit_touched = frauds_stopped = 0
        for (_, r), action in zip(scored.iterrows(), actions):
            spec = INTERVENTIONS[action]
            if r["is_fraud"]:
                prevented += spec["fraud_prevented"] * r["amount_inr"]
                frauds_stopped += spec["fraud_prevented"] > 0
            else:
                friction += spec["legit_friction_inr"]
                legit_touched += action != "ALLOW"
        return {"assumed_prevented_inr": round(prevented),
                "legit_friction_inr": round(friction),
                "net_inr": round(prevented - friction),
                "legit_customers_touched": int(legit_touched),
                "frauds_intervened": int(frauds_stopped)}

    graduated = scored.apply(
        lambda r: recommend_intervention(r["hybrid_score"], r), axis=1)
    binary = scored["hybrid_score"].apply(
        lambda s: "BLOCK" if s >= 0.45 else "ALLOW")
    counts = graduated.value_counts().to_dict()
    return {"action_counts": {k: int(v) for k, v in counts.items()},
            "graduated": simulate(graduated),
            "binary_block_alerts": simulate(binary),
            "assumptions": "step-up prevents 50% of fraud value, cooling-off 85%, "
                           "block 98%; legit friction Rs.20/75/200 per touched "
                           "customer; synthetic data"}

# ------------------------------------------------------- scam-context ablation

def scam_context_ablation(guard: FraudGuard) -> dict:
    """Train with vs without the scam-context features; measure the delta."""
    from sklearn.metrics import average_precision_score
    featured = guard.featured
    y = featured["is_fraud"].to_numpy()
    results = {}
    for label, cols in [("without_scam_context", FEATURES_V1),
                        ("with_scam_context", FEATURES)]:
        model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_depth=4,
            random_state=guard.seed)
        X = featured[cols].to_numpy()
        model.fit(X[guard.train_idx], y[guard.train_idx])
        s = model.predict_proba(X[guard.test_idx])[:, 1]
        results[label] = {
            "pr_auc": round(float(average_precision_score(y[guard.test_idx], s)), 4),
            "recall_at_1pct_fpr": round(recall_at_fpr(y[guard.test_idx], s), 4),
        }
    results["delta_pr_auc"] = round(
        results["with_scam_context"]["pr_auc"]
        - results["without_scam_context"]["pr_auc"], 4)
    return results

# ------------------------------------------------------------ case narrative

def case_narrative(row: pd.Series, reasons: list[str],
                   ring: dict | None = None) -> str:
    """Investigator-ready templated case summary for one alert.

    Deterministic template (always available, never fabricated). An
    optional Ollama rewrite can be layered on top in the UI when a local
    server is reachable; it is labelled and falls back to this text.
    """
    ts = pd.Timestamp(row["timestamp"]).strftime("%d %b %Y, %H:%M")
    lines = [
        f"CASE {row.get('txn_id', 'simulated')} — {risk_band(float(row['hybrid_score']))} "
        f"(hybrid risk {float(row['hybrid_score']):.2f})",
        f"On {ts}, {row['payer_id']} attempted ₹{float(row['amount_inr']):,.0f} "
        f"to {row['payee_id']}. Recommended action: "
        f"{recommend_intervention(float(row['hybrid_score']), row)}.",
        "Evidence: " + "; ".join(reasons) + ".",
    ]
    if row.get("scam_context", 0) > 0:
        lines.append("Scam context: payer was on a call while paying a "
                     "first-time payee — consistent with a coached-transfer "
                     "social-engineering script; a cooling-off hold is "
                     "recommended to break the call.")
    if ring:
        lines.append(
            f"Network: payee sits in a suspected mule ring of "
            f"{len(ring['nodes'])} accounts (hub fan-in {ring['max_fan_in']}, "
            f"₹{ring['value_inr']:,.0f} across {ring['txns']} suspicious "
            f"transactions). Freeze review advised for hub accounts: "
            f"{', '.join(ring['hubs'][:3])}.")
    lines.append("Data note: synthetic demonstration data; verify against "
                 "core-banking records before any customer action.")
    return "\n".join(lines)


def ollama_narrative(template_text: str, host: str = "http://localhost:11434",
                     model: str = "llama3.2", timeout: float = 5.0) -> str | None:
    """Optional Ollama rewrite; returns None if unreachable (never faked)."""
    try:
        import requests
        resp = requests.post(
            f"{host}/api/generate",
            json={"model": model, "stream": False,
                  "prompt": "Rewrite this fraud case note in clear prose, "
                            "keeping every fact and number unchanged:\n\n"
                            + template_text},
            timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", "").strip() or None
    except Exception:
        return None
