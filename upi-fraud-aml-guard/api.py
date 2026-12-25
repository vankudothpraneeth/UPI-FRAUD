"""Optional FastAPI scoring service: uvicorn api:app --port 8000"""
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import FEATURES
from src.model import FraudGuard, risk_band
from src.rules import rule_hits
from src.v2 import case_narrative, recommend_intervention

app = FastAPI(title="UPI Fraud & AML Guard", version="2.0.0")
_guard = FraudGuard().fit()


class TxnIn(BaseModel):
    amount_inr: float = Field(gt=0)
    payee_fan_in_24h: float = 0
    payer_count_1h: float = 0
    payee_novelty: float = 0
    device_mismatch: float = 0
    location_mismatch: float = 0
    is_night: float = 0
    amount_zscore: float = 0
    call_in_progress: float = 0  # v2 scam-context signal


@app.get("/health")
def health():
    return {"status": "ok", "data": "synthetic", "version": "2.0.0"}


@app.post("/score")
def score(txn: TxnIn):
    row = pd.Series({f: 0.0 for f in FEATURES})
    row.update(txn.model_dump())
    row["log_amount"] = np.log1p(txn.amount_inr)
    row["amount_inr"] = txn.amount_inr
    row["just_below_threshold"] = float(9000 <= txn.amount_inr < 10000)
    row["scam_context"] = float(txn.call_in_progress and txn.payee_novelty)
    ml = float(_guard.gb.predict_proba(
        row[FEATURES].to_numpy(dtype=float).reshape(1, -1))[0, 1])
    rules = min(sum(w for _, w, _ in rule_hits(row)), 1.0)
    hybrid = 0.7 * ml + 0.3 * rules
    row["hybrid_score"] = hybrid
    row["payer_id"], row["payee_id"] = "api-payer", "api-payee"
    row["timestamp"] = pd.Timestamp.now()
    row["txn_id"] = "api"
    reasons = _guard.explain(row)
    return {"hybrid_score": round(hybrid, 4), "ml_score": round(ml, 4),
            "rules_score": round(rules, 4), "band": risk_band(hybrid),
            "intervention": recommend_intervention(hybrid, row),
            "reasons": reasons,
            "case_narrative": case_narrative(row, reasons)}
