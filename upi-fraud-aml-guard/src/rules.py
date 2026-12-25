"""AML / fraud rules engine — transparent, auditable rule hits per transaction."""
from __future__ import annotations

import pandas as pd

# (rule name, weight, human explanation)
RULE_DEFS = [
    ("structuring_below_threshold", 0.35,
     "Amount just below the Rs.10,000 reporting threshold (structuring pattern)"),
    ("rapid_velocity", 0.30, "5+ payments from this payer within one hour"),
    ("mule_fan_in", 0.35, "Payee received from 5+ distinct payers in 24h (mule fan-in)"),
    ("small_then_large", 0.40, "Tiny test payment followed quickly by a large payment"),
    ("new_payee_high_value", 0.30, "First payment to this payee and amount above Rs.20,000"),
    ("device_location_mismatch", 0.30, "Unrecognised device and location"),
    ("amount_anomaly", 0.25, "Amount is 4+ standard deviations above payer's history"),
    ("night_high_value", 0.15, "High-value payment in night hours (00:00-05:00)"),
    ("scam_context_call", 0.35,
     "Payer is on a call while paying a first-time payee (scam-in-progress pattern)"),
]


def rule_hits(row: pd.Series) -> list[tuple[str, float, str]]:
    hits = []
    checks = {
        "structuring_below_threshold": row["just_below_threshold"] > 0 and row["payer_count_1h"] >= 2,
        "rapid_velocity": row["payer_count_1h"] >= 5,
        "mule_fan_in": row["payee_fan_in_24h"] >= 5,
        "small_then_large": row["small_then_large"] > 0,
        "new_payee_high_value": row["payee_novelty"] > 0 and row["amount_inr"] > 20000,
        "device_location_mismatch": row["device_mismatch"] > 0 and row["location_mismatch"] > 0,
        "amount_anomaly": row["amount_zscore"] >= 4,
        "night_high_value": row["is_night"] > 0 and row["amount_inr"] > 10000,
        "scam_context_call": row.get("scam_context", 0) > 0 and row["amount_inr"] > 5000,
    }
    for name, weight, why in RULE_DEFS:
        if checks[name]:
            hits.append((name, weight, why))
    return hits


def rules_score(df: pd.DataFrame) -> pd.Series:
    """Normalised 0-1 rules score for each row (vectorised; same logic
    as ``rule_hits`` — a test asserts the two agree)."""
    w = {name: weight for name, weight, _ in RULE_DEFS}
    scam = df["scam_context"] if "scam_context" in df else 0
    score = (
        w["structuring_below_threshold"]
        * ((df["just_below_threshold"] > 0) & (df["payer_count_1h"] >= 2))
        + w["rapid_velocity"] * (df["payer_count_1h"] >= 5)
        + w["mule_fan_in"] * (df["payee_fan_in_24h"] >= 5)
        + w["small_then_large"] * (df["small_then_large"] > 0)
        + w["new_payee_high_value"]
        * ((df["payee_novelty"] > 0) & (df["amount_inr"] > 20000))
        + w["device_location_mismatch"]
        * ((df["device_mismatch"] > 0) & (df["location_mismatch"] > 0))
        + w["amount_anomaly"] * (df["amount_zscore"] >= 4)
        + w["night_high_value"]
        * ((df["is_night"] > 0) & (df["amount_inr"] > 10000))
        + w["scam_context_call"] * ((scam > 0) & (df["amount_inr"] > 5000))
    )
    return score.clip(upper=1.0).rename("rules_score")
