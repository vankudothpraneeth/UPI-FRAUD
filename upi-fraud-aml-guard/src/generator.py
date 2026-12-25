"""Deterministic synthetic UPI transaction generator.

IMPORTANT: every record is synthetic. Typologies are inspired by publicly
reported fraud patterns (mule accounts, structuring, rapid movement); no real
bank, NPCI, or customer data is used anywhere in this project.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

TYPOLOGIES = (
    "mule_fan_in",
    "mule_fan_out",
    "rapid_small_then_large",
    "new_payee_high_value",
    "device_location_mismatch",
    "structuring",
)

COLUMNS = [
    "txn_id", "timestamp", "payer_id", "payee_id", "amount_inr",
    "device_id", "device_match", "location_match", "channel",
    "is_fraud", "typology", "call_in_progress", "ring_id",
]


def generate_transactions(
    n_legit: int = 18000,
    n_users: int = 300,
    days: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate labelled synthetic UPI transactions (~4% fraud)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-11-01")
    users = [f"user_{i:04d}" for i in range(n_users)]
    merchants = [f"merchant_{i:03d}" for i in range(60)]
    # Each user has a home device and a small set of regular payees.
    home_device = {u: f"dev_{i:04d}" for i, u in enumerate(users)}
    regular_payees = {
        u: list(rng.choice(users + merchants, size=8, replace=False)) for u in users
    }
    user_scale = {u: float(rng.lognormal(mean=6.2, sigma=0.7)) for u in users}

    rows: list[dict] = []

    def add(ts, payer, payee, amount, device_match=True, location_match=True,
            fraud=0, typology="legit"):
        device = home_device.get(payer, f"dev_{payer}")
        if not device_match:
            device = f"dev_unknown_{rng.integers(0, 9999):04d}"
        rows.append({
            "timestamp": ts, "payer_id": payer, "payee_id": payee,
            "amount_inr": round(float(max(amount, 1.0)), 2),
            "device_id": device, "device_match": bool(device_match),
            "location_match": bool(location_match),
            "channel": str(rng.choice(["p2p", "p2m"], p=[0.55, 0.45])),
            "is_fraud": int(fraud), "typology": typology,
        })

    # ---- Legit traffic: daytime-weighted, regular payees, user-typical amounts
    for _ in range(n_legit):
        payer = str(rng.choice(users))
        payee = str(rng.choice(regular_payees[payer])) if rng.random() < 0.85 \
            else str(rng.choice(users + merchants))
        if payee == payer:
            continue
        day = int(rng.integers(0, days))
        hour = int(np.clip(rng.normal(14, 4.5), 0, 23))
        ts = start + timedelta(days=int(day), hours=int(hour),
                                  minutes=int(rng.integers(0, 60)))
        amount = rng.lognormal(mean=np.log(user_scale[payer]), sigma=0.8)
        add(ts, payer, payee, amount,
            device_match=rng.random() > 0.01,
            location_match=rng.random() > 0.03)

    # ---- Fraud typologies -------------------------------------------------
    mules = [f"mule_{i:03d}" for i in range(25)]
    for mule in mules:
        home_device[mule] = f"dev_{mule}"

    # 1) Mule fan-in: many victims -> one mule, then fan-out to cash-out ids.
    for mule in mules:
        base_day = int(rng.integers(2, days - 2))
        victims = rng.choice(users, size=int(rng.integers(6, 12)), replace=False)
        t0 = start + timedelta(days=base_day, hours=int(rng.integers(0, 20)))
        total = 0.0
        for i, victim in enumerate(victims):
            amt = float(rng.uniform(2000, 25000))
            total += amt
            add(t0 + timedelta(minutes=int(i * rng.integers(2, 15))),
                str(victim), mule, amt, fraud=1, typology="mule_fan_in")
        # Fan-out: rapid onward movement in chunks shortly after.
        remaining = total * float(rng.uniform(0.85, 0.98))
        for j in range(int(rng.integers(3, 7))):
            chunk = remaining / (j + 2)
            add(t0 + timedelta(hours=1, minutes=int(j * rng.integers(3, 20))),
                mule, f"cashout_{rng.integers(0, 40):03d}", chunk,
                fraud=1, typology="mule_fan_out")

    # 2) Rapid small-then-large: Rs.1 test payment, then a large drain.
    for _ in range(45):
        victim = str(rng.choice(users))
        payee = f"fraudster_{rng.integers(0, 60):03d}"
        t0 = start + timedelta(days=int(rng.integers(1, days - 1)),
                                  hours=int(rng.integers(0, 24)))
        add(t0, victim, payee, float(rng.uniform(1, 10)),
            fraud=1, typology="rapid_small_then_large")
        add(t0 + timedelta(minutes=int(rng.integers(2, 25))), victim, payee,
            float(rng.uniform(15000, 90000)),
            fraud=1, typology="rapid_small_then_large")

    # 3) New-payee high value.
    for _ in range(55):
        victim = str(rng.choice(users))
        ts = start + timedelta(days=int(rng.integers(1, days)),
                                  hours=int(rng.integers(0, 24)))
        add(ts, victim, f"newpayee_{rng.integers(0, 500):03d}",
            float(rng.uniform(20000, 120000)),
            fraud=1, typology="new_payee_high_value")

    # 4) Device/location mismatch (account takeover style), often at night.
    for _ in range(55):
        victim = str(rng.choice(users))
        ts = start + timedelta(days=int(rng.integers(1, days)),
                                  hours=int(rng.choice([0, 1, 2, 3, 4, 23])))
        add(ts, victim, f"takeover_{rng.integers(0, 80):03d}",
            float(rng.uniform(5000, 60000)), device_match=False,
            location_match=False, fraud=1,
            typology="device_location_mismatch")

    # 5) Structuring (AML): repeated payments just below a Rs.10,000 threshold.
    for _ in range(35):
        payer = str(rng.choice(users))
        payee = f"structured_{rng.integers(0, 50):03d}"
        t0 = start + timedelta(days=int(rng.integers(1, days - 1)),
                                  hours=int(rng.integers(6, 20)))
        for k in range(int(rng.integers(4, 9))):
            add(t0 + timedelta(minutes=int(k * rng.integers(8, 40))),
                payer, payee, float(rng.uniform(9000, 9950)),
                fraud=1, typology="structuring")

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "txn_id", [f"txn_{i:06d}" for i in range(len(df))])

    # ---- v2 signals (separate RNG so v1 rows/amounts are unchanged) -------
    # call_in_progress: simulated "victim is on a call with the scammer"
    # context signal (in a real deployment: telecom/device metadata with
    # consent). Common in social-engineering typologies, rare in legit use.
    rng2 = np.random.default_rng(seed + 999)
    call_prob = df["typology"].map({
        "legit": 0.02, "new_payee_high_value": 0.60,
        "rapid_small_then_large": 0.50, "mule_fan_in": 0.40,
        "mule_fan_out": 0.05, "device_location_mismatch": 0.10,
        "structuring": 0.05,
    }).fillna(0.02).to_numpy()
    df["call_in_progress"] = rng2.random(len(df)) < call_prob

    # ring_id: ground-truth mule ring each fan-in/fan-out txn belongs to
    # ("" for non-ring rows). Used only to *evaluate* ring detection.
    def _ring(row):
        if row["typology"] == "mule_fan_in":
            return f"ring_{row['payee_id']}"
        if row["typology"] == "mule_fan_out":
            return f"ring_{row['payer_id']}"
        return ""
    df["ring_id"] = df.apply(_ring, axis=1)
    return df[COLUMNS]
