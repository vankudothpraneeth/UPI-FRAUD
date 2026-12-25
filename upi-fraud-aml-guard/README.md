# 🛡️ UPI Fraud & AML Guard — v2

<!-- ⚠️ Replace USERNAME below with your GitHub username after pushing, so the CI badge works. -->
[![CI](https://github.com/USERNAME/upi-fraud-aml-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/USERNAME/upi-fraud-aml-guard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B)
![Licence: MIT](https://img.shields.io/badge/Licence-MIT-green)

A hybrid **ML + AML-rules** fraud-detection system for UPI-style transactions.
**v2** adds what closed bank/vendor systems typically don't show: a real-time
streaming scorer with measured latency, graph mule-ring detection scored
against ground truth, an analyst feedback loop with a leakage-free protocol,
adaptive per-user thresholds, graduated interventions (step-up auth /
cooling-off hold / block), a scam-context signal, and investigator case
narratives — every claim measured and reproducible from this repo.

> **Honesty note:** all data is **synthetic**, generated in this repo. The project
> is *inspired by* real reported incidents (below); it is not trained on real
> bank/NPCI data and is not a production fraud system.

## Why this project — the real-world incident

Parliament was informed on **21 December 2026** that UPI frauds worth
**₹1,701.29 crore across 19.45 lakh cases** were reported in April–November 2026
(RBI data tabled in the Lok Sabha, Unstarred Question No. 85) — already more
than the whole of FY26 (₹1,300.43 crore, 17.25 lakh cases). The same reply notes
that **NPCI provides banks an AI/ML fraud-monitoring solution** that generates
alerts and declines suspicious transactions. This project builds a
portfolio-scale version of that idea, end to end.

Sources:
- [Lok Sabha Unstarred Question No. 85 (PDF, sansad.in)](https://sansad.in/getFile/lsapps/loksabhaquestions/annex/189/AU85_UNXANq.pdf?source=lsapps)
- [The Hindu BusinessLine, 21 Dec 2026](https://www.thehindubusinessline.com/money-and-banking/upi-frauds-worth-1701-cr-reported-in-first-8-months-of-fy27/article71841151.ece)
- [The Wire, Dec 2026](https://thewire.in/economy/record-high-in-upi-frauds-over-19-lakh-consumers-lost-rs-1700-crore-from-april-to-november-2026)

![Security-ops overview — intervention bands and alert queue](screenshots/overview.png)

**Console tour:** the Ops overview opens purpose-first — problem, who it's for, headline outcome, and a one-click **Score a suspicious payment** demo — above watch-floor numbers, the four intervention bands (allow / step-up auth / cooling-off hold / block), and the top of the alert queue. Sidebar pages badge the v2 systems (mule rings, streaming scorer, feedback & thresholds, interventions) alongside the simulator, alert queue, evaluation and incident context. Risk gauges, score-coloured queue rows and a mule-ring network graph make risk readable at a glance; tooltips and empty states guide first use.

![Evaluation dashboard](screenshots/evaluation.png)

![Transaction simulator](screenshots/simulator.png)

![Alert queue](screenshots/alerts.png)

![Mule-ring explorer](screenshots/rings.png)

![Streaming demo](screenshots/streaming.png)

## What it does

- **Synthetic generator** (`src/generator.py`) — deterministic, ~18,700
  transactions over 30 days, ~4% fraud across six typologies: mule fan-in,
  mule fan-out, rapid small-then-large, new-payee high value,
  device/location mismatch, and AML structuring below ₹10,000.
- **Causal features** (`src/features.py`) — velocity windows (1h/24h),
  per-payer amount z-score, payee novelty, graph features (payee fan-in,
  payer fan-out, shared device), night flag, just-below-threshold flag.
  Every feature uses only *prior* transactions — no leakage.
- **AML rules engine** (`src/rules.py`) — 9 transparent rules with weights and
  human explanations (structuring, rapid velocity, mule fan-in, …).
- **Hybrid model** (`src/model.py`) — gradient boosting + logistic baseline,
  time-based 70/30 split, hybrid score = 0.7·ML + 0.3·rules, risk bands
  (ALLOW / MONITOR / ALERT / BLOCK-HOLD), per-alert reasons.
- **Evaluation** (`src/evaluate.py`) — PR-AUC, ROC-AUC, recall at 1% FPR,
  precision@200-alert budget, cost-sensitive savings under stated assumptions,
  failure analysis by typology.
- **Streamlit app** — simulator, alert queue with case narratives, mule-ring
  explorer, streaming replay, feedback-loop experiment, interventions,
  evaluation dashboard, incident context.
- **FastAPI service** (`api.py`) — `POST /score` returns score, intervention,
  reasons and a case narrative.
- **v2 innovations** (`src/v2.py`) — streaming scorer, ring detection,
  feedback loop, adaptive thresholds, interventions, narratives (below).

## Measured results (synthetic hold-out, reproducible)

Reproduce with `python scripts_evaluate.py` (seed 42, 18,704 rows, 183 test-period frauds):

| Approach | PR-AUC | ROC-AUC | Recall @1% FPR | Precision@200 |
|---|---|---|---|---|
| Rules only | 0.5233 | 0.8589 | 0.5738 | 0.445 |
| Logistic regression | 0.9297 | 0.9925 | 0.9235 | 0.795 |
| Gradient boosting (ML) | 0.9918 | 0.9993 | 0.9945 | 0.905 |
| Hybrid ML + rules (v2) | 0.9895 | 0.9990 | 0.9891 | 0.905 |

At a 200-alert budget the hybrid catches **181 of 183** test frauds; under the
stated assumptions (80% of flagged value prevented, ₹150 analyst cost/alert)
that is ≈ ₹33.8 lakh prevented vs ₹30,000 review cost on synthetic data.
Weakest typology: **mule fan-in** (93.1% catch rate) — early fan-in payments
look legit until the network forms.

**Read these numbers correctly:** synthetic typologies are more separable than
real fraud, so absolute scores are optimistic. The transferable proof is the
method — causal features, time split, alert-budget metrics, failure analysis.
Note the hybrid trails pure ML slightly on PR-AUC here; its value is
explainability and catching rule-defined AML patterns (structuring) even when
the model has not seen them.

## How this differs from existing bank systems

Banks and NPCI already run fraud monitoring — but as closed vendor systems:
scores without reasons, one global threshold for every customer, binary
block/allow, batch alert queues, and no public evaluation. v2 is built
around the opposite choices, each implemented and measured:

| Closed vendor norm | This project (v2) | Measured result (synthetic) |
|---|---|---|
| Opaque score | Every alert carries rule + model reasons and an investigator case narrative | Narrative per alert/API response; optional Ollama rewrite, labelled, never faked |
| Batch / near-real-time queues | Event-by-event streaming scorer, online features identical to batch (no train/serve skew) | p50 latency 0.97 ms, p95 2.67 ms, ~315 txn/sec single-thread (clean-unzip run); streaming scores match batch to 1e-16 |
| Single-transaction view | Graph mule-ring detection (hub fan-in + shared-device links), scored vs ground-truth rings | 3 of 4 test-period rings found (ring recall 0.75), node precision 1.00, node recall 0.70 |
| Static model, vendor retrains | Analyst feedback loop / active learning with a leakage-free cold-start protocol | 200 analyst labels: precision@200 0.89 → 0.90, recall@1%FPR 0.973 → 0.984 on unseen final period |
| One global threshold | Adaptive per-user thresholds offset by each payer's legit-history risk | At 98.4% recall: 7 → 4 false positives (−42.9%) vs global threshold |
| Binary block/allow | Graduated interventions: allow / step-up auth / cooling-off hold / block, incl. scam-context escalation | Intervenes on 179/183 frauds vs 171 for binary blocking; touches 4 legit customers (assumptions stated in code) |
| No scam-context signal | "On a call while paying a first-time payee" feature + rule, with ablation | PR-AUC 0.9914 → 0.9918 (+0.0004) — small here because other signals already separate; the rule still escalates to a cooling-off hold that breaks the scammer's script |
| Unverifiable claims | Open, reproducible evaluation | `python scripts_evaluate_v2.py` regenerates every number above into `results/v2_metrics.json` |

### v1 vs v2 (same data, same split)

| Metric | v1 | v2 |
|---|---|---|
| Hybrid PR-AUC | 0.9865 | **0.9895** |
| Hybrid recall @1% FPR | 0.9836 | **0.9891** |
| Precision@200 | 0.90 | **0.905** |
| Frauds caught in top 200 | 180/183 | **181/183** |
| Mule fan-in catch rate | 89.7% | **93.1%** |
| Streaming / rings / feedback / adaptive thresholds / interventions | — | measured above |

Latency varies by machine/load (p99 spikes under CPU contention); rerun
`python scripts_evaluate_v2.py` on your machine for local numbers. All
detection metrics are deterministic and reproduced exactly from a clean unzip.

## Quickstart

```bash
git clone <your-repo-url>
cd upi-fraud-aml-guard
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (default port 8501) — sample data loads
instantly, no key or GPU needed.

Reproduce evaluation / run tests / API:

```bash
python scripts_evaluate.py
python scripts_evaluate_v2.py   # v2 innovations -> results/v2_metrics.json
pip install -r requirements-dev.txt && python -m pytest -q
uvicorn api:app --port 8000     # POST /score, GET /health
```

## Deploy free on Streamlit Community Cloud

1. Push this repo to GitHub (replace `USERNAME` in the CI badge above).
2. Go to share.streamlit.io → New app → your repo → branch `main` → `app.py`.
3. Deploy — core requirements are light, so it installs as-is.

## Deploy with Docker

```bash
docker compose up --build       # http://localhost:8501
```

## Project structure

```
app.py                  Streamlit security-ops console (overview, simulator,
                        alerts, rings, streaming, feedback, interventions,
                        eval, context) + .streamlit/config.toml dark theme
api.py                  FastAPI scoring service
scripts_evaluate.py     Reproduce README metrics
src/generator.py        Synthetic UPI transactions + fraud typologies
src/features.py         Causal feature engineering
src/rules.py            AML rules engine
src/model.py            Hybrid ML + rules scoring, explanations
src/evaluate.py         PR-AUC, recall@FPR, precision@budget, savings
src/v2.py               Streaming, rings, feedback loop, adaptive
                        thresholds, interventions, case narratives
scripts_evaluate_v2.py  Reproduce v2 metrics -> results/v2_metrics.json
tests/                  Test suite (v1 + v2)
```

## Skills demonstrated

Python · pandas · scikit-learn (gradient boosting, logistic regression) ·
feature engineering without leakage · graph/velocity features · AML rules ·
imbalanced classification evaluation (PR-AUC, alert budgets) · explainable
alerts · Streamlit · FastAPI · Docker · CI

Suggested GitHub topics: `fraud-detection` `aml` `upi` `machine-learning`
`scikit-learn` `streamlit` `fastapi` `fintech`

## Limitations

- Synthetic data only; real fraud is adversarial and less separable, and the
  scam-context signal is simulated (a real deployment needs consented
  telecom/device metadata).
- Streaming is single-process in-memory state — a production version needs a
  stream processor, durable state and exactly-once semantics.
- No device fingerprinting or bank integration; interventions are simulated
  under stated assumptions, not measured on real customers.
- Docker image not built in the author's dev environment (no Docker there);
  first build happens on your machine/CI.

## Licence

MIT — see [LICENSE](LICENSE).
