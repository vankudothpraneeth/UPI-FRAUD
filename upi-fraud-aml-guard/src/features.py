"""Causal feature engineering: every feature uses only prior transactions.

The same ``FeatureState`` powers batch feature building *and* the v2
real-time streaming scorer, so online and offline features cannot drift
apart (a common production bug this design removes by construction).
"""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import timedelta

import numpy as np
import pandas as pd

FEATURES_V1 = [
    "log_amount", "hour", "is_night", "device_mismatch", "location_mismatch",
    "payee_novelty", "payer_count_1h", "payer_amount_1h", "payer_count_24h",
    "amount_zscore", "minutes_since_last", "payee_fan_in_24h",
    "payer_fan_out_24h", "shared_device_users", "just_below_threshold",
    "small_then_large",
]
# v2 adds the scam-context signal: payer is on a call while paying a
# first-time payee — the classic "stay on the line and transfer" pattern.
FEATURES = FEATURES_V1 + ["call_in_progress", "scam_context"]


class FeatureState:
    """Online per-payer/payee/device state, updated event by event."""

    def __init__(self):
        self.payer_hist: dict[str, deque] = defaultdict(deque)
        self.payee_payers: dict[str, deque] = defaultdict(deque)
        self.seen_payees: dict[str, set] = defaultdict(set)
        self.device_users: dict[str, set] = defaultdict(set)
        self.payer_stats: dict[str, list] = defaultdict(lambda: [0, 0.0, 0.0])
        self.last_ts: dict[str, pd.Timestamp] = {}
        self.last_amount: dict[str, float] = {}

    def transform(self, row) -> dict:
        """Features for one event from current state (no update yet)."""
        ts = pd.Timestamp(row["timestamp"])
        payer, payee, amount = row["payer_id"], row["payee_id"], float(row["amount_inr"])
        hist = self.payer_hist[payer]
        while hist and (ts - hist[0][0]) > timedelta(hours=24):
            hist.popleft()
        last_hour = [h for h in hist if (ts - h[0]) <= timedelta(hours=1)]
        pp = self.payee_payers[payee]
        while pp and (ts - pp[0][0]) > timedelta(hours=24):
            pp.popleft()
        cnt, mean, m2 = self.payer_stats[payer]
        std = np.sqrt(m2 / cnt) if cnt > 1 else 0.0
        novelty = 0.0 if payee in self.seen_payees[payer] else 1.0
        minutes_since = (
            min((ts - self.last_ts[payer]).total_seconds() / 60.0, 10080.0)
            if payer in self.last_ts else 10080.0)
        call = 1.0 if row.get("call_in_progress", False) else 0.0
        return {
            "log_amount": float(np.log1p(amount)),
            "hour": float(ts.hour),
            "is_night": 1.0 if ts.hour < 5 else 0.0,
            "device_mismatch": 0.0 if row["device_match"] else 1.0,
            "location_mismatch": 0.0 if row["location_match"] else 1.0,
            "payee_novelty": novelty,
            "payer_count_1h": float(len(last_hour)),
            "payer_amount_1h": float(np.log1p(sum(h[1] for h in last_hour))),
            "payer_count_24h": float(len(hist)),
            "amount_zscore": float((amount - mean) / std) if std > 0 else 0.0,
            "minutes_since_last": float(minutes_since),
            "payee_fan_in_24h": float(len({p for _, p in pp})),
            "payer_fan_out_24h": float(len({h[2] for h in hist})),
            "shared_device_users": float(len(self.device_users[row["device_id"]])),
            "just_below_threshold": 1.0 if 9000 <= amount < 10000 else 0.0,
            "small_then_large": 1.0 if (
                payer in self.last_amount and self.last_amount[payer] <= 10
                and amount >= 5000 and minutes_since <= 60) else 0.0,
            "call_in_progress": call,
            "scam_context": call * novelty,
        }

    def update(self, row) -> None:
        """Fold one event into state (call AFTER scoring it)."""
        ts = pd.Timestamp(row["timestamp"])
        payer, payee, amount = row["payer_id"], row["payee_id"], float(row["amount_inr"])
        self.payer_hist[payer].append((ts, amount, payee))
        self.payee_payers[payee].append((ts, payer))
        self.seen_payees[payer].add(payee)
        self.device_users[row["device_id"]].add(payer)
        stats = self.payer_stats[payer]
        stats[0] += 1
        delta = amount - stats[1]
        stats[1] += delta / stats[0]
        stats[2] += delta * (amount - stats[1])
        self.last_ts[payer] = ts
        self.last_amount[payer] = amount


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df sorted by time with causal FEATURES columns added."""
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    if "call_in_progress" not in out.columns:
        out["call_in_progress"] = False
    state = FeatureState()
    rows = []
    for row in out.to_dict("records"):
        rows.append(state.transform(row))
        state.update(row)
    feats = pd.DataFrame(rows, index=out.index)
    for name in FEATURES:
        out[name] = feats[name].to_numpy(dtype=float)
    return out
