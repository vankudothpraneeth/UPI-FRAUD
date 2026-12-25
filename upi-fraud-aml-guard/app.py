"""UPI Fraud & AML Guard v2 — banking security-ops console (synthetic data).

Design identity: a dark fraud-operations centre — near-black navy, signal-red
accents, mono data labels, risk gauges, an alert queue and intervention bands.
Deliberately unlike a generic light dashboard: this is a watch-floor screen.
v2 systems (streaming, mule rings, feedback, interventions) are first-class
pages in the sidebar, badged V2.
"""
import math
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.evaluate import comparison_table, failure_analysis, savings_estimate
from src.features import FEATURES
from src.model import FraudGuard, risk_band
from src.rules import rule_hits
from src.v2 import (StreamingScorer, adaptive_threshold_experiment,
                    case_narrative, feedback_loop_experiment,
                    intervention_simulation, recommend_intervention,
                    ring_evaluation, scam_context_ablation)

BG, PANEL, LINE = "#070d1a", "#0e1a2e", "#1e3a5f"
RED, AMBER, GREEN, CYAN, TEXT = "#f43f5e", "#f59e0b", "#22c55e", "#38bdf8", "#e6edf7"

st.set_page_config(page_title="UPI Fraud & AML Guard — security ops",
                   page_icon="🛡️", layout="wide")

st.markdown("""
<style>
  .stApp { background: #070d1a; }
  section[data-testid="stSidebar"] { background: #04070f; border-right: 2px solid #f43f5e; }
  section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
  section[data-testid="stSidebar"] .stRadio label { padding:.35rem .5rem; border-radius:.4rem;
          font-family: ui-monospace, Menlo, monospace; font-size:.86rem; }
  h1, h2, h3 { color:#f1f5f9; letter-spacing:-.01em; }
  .hero { background: linear-gradient(115deg,#0e1a2e 55%,#3b0a1e 100%);
          border:1px solid #1e3a5f; border-left:6px solid #f43f5e; border-radius:14px;
          padding:26px 30px 22px; margin-bottom:14px; }
  .hero .eyebrow { font-family: ui-monospace, Menlo, monospace; letter-spacing:.24em;
          font-size:.7rem; text-transform:uppercase; color:#fb7185; }
  .hero h1 { font-size:2.3rem; line-height:1.1; margin:.35rem 0 .5rem; }
  .hero p { color:#b6c4d8; max-width:66ch; margin:0; font-size:1.0rem; }
  .live { display:inline-block; background:#f43f5e; color:#fff; border-radius:4px;
          padding:1px 8px; font-family:ui-monospace,Menlo,monospace; font-size:.68rem;
          font-weight:800; letter-spacing:.14em; }
  .trio { display:flex; gap:12px; flex-wrap:wrap; margin:4px 0 16px; }
  .trio .card { flex:1 1 240px; background:#0e1a2e; border:1px solid #1e3a5f;
          border-top:4px solid #38bdf8; border-radius:10px; padding:14px 16px; }
  .trio .card b { font-family:ui-monospace,Menlo,monospace; font-size:.68rem;
          letter-spacing:.18em; text-transform:uppercase; color:#fb7185; }
  .trio .card p { margin:.4rem 0 0; color:#dbe7f5; font-size:.94rem; }
  .bands { display:flex; border-radius:10px; overflow:hidden; border:1px solid #1e3a5f; margin:6px 0 4px; }
  .band { flex:1; padding:12px 10px; text-align:center; color:#04101f; }
  .band .a { font-weight:900; font-size:.92rem; letter-spacing:.04em; }
  .band .r { font-family:ui-monospace,Menlo,monospace; font-size:.72rem; }
  .band .d { font-size:.76rem; margin-top:3px; }
  div[data-testid="stMetric"] { background:#0e1a2e; border:1px solid #1e3a5f;
          border-left:5px solid #f43f5e; border-radius:10px; padding:12px 14px; }
  div[data-testid="stMetric"] * { color:#e6edf7 !important; }
  div[data-testid="stButton"] button { background:#e11d48; color:#fff; font-weight:800; border:none;
          border-radius:8px; padding:.65rem 1.4rem; font-size:1rem; }
  div[data-testid="stButton"] button:hover { background:#f43f5e; color:#fff; }
  .queue-row { display:flex; gap:14px; align-items:center; background:#0e1a2e;
          border:1px solid #1e3a5f; border-radius:10px; padding:10px 14px; margin-bottom:8px;
          font-family:ui-monospace,Menlo,monospace; font-size:.86rem; color:#dbe7f5; flex-wrap:wrap; }
  .score { font-size:1.25rem; font-weight:900; min-width:64px; text-align:center;
          border-radius:8px; padding:4px 0; color:#04101f; }
  .empty { border:2px dashed #1e3a5f; border-radius:12px; padding:22px; text-align:center;
          color:#93b4d8; background:#0a1526; }
  .synth { background:#2a1a05; border:1px solid #92600a; color:#fcd34d; border-radius:8px;
          padding:8px 14px; font-size:.88rem; margin-bottom:12px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    guard = FraudGuard().fit()
    return guard, guard.scores()


guard, test = load()


@st.cache_resource
def load_rings():
    return ring_evaluation(guard, test)


@st.cache_resource
def load_feedback():
    return (feedback_loop_experiment(guard),
            adaptive_threshold_experiment(guard))


def score_colour(score: float) -> str:
    return RED if score >= 0.75 else AMBER if score >= 0.45 else \
        "#eab308" if score >= 0.20 else GREEN


def risk_gauge(score: float, title: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"valueformat": ".2f"},
        title={"text": title},
        gauge={"axis": {"range": [0, 1], "tickcolor": TEXT},
               "bar": {"color": score_colour(score)},
               "bgcolor": PANEL,
               "steps": [{"range": [0, 0.20], "color": "#14532d"},
                         {"range": [0.20, 0.45], "color": "#713f12"},
                         {"range": [0.45, 0.75], "color": "#7c2d12"},
                         {"range": [0.75, 1], "color": "#881337"}]}))
    fig.update_layout(height=250, margin=dict(l=22, r=22, t=54, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", font={"color": TEXT})
    return fig


def intervention_bands(active: str | None = None) -> None:
    bands = [("ALLOW", "score < 0.20", "payment sails through", GREEN),
             ("STEP-UP AUTH", "0.20 – 0.45", "extra PIN / biometric check", "#eab308"),
             ("COOLING-OFF HOLD", "0.45 – 0.75", "delay breaks the scammer's script", AMBER),
             ("BLOCK", "≥ 0.75", "stopped, analyst case opened", RED)]
    html = ['<div class="bands">']
    for name, rng, desc, colour in bands:
        glow = "box-shadow: inset 0 0 0 3px #fff;" if name == active else "opacity:.82;"
        html.append(f'<div class="band" style="background:{colour};{glow}">'
                    f'<div class="a">{name}</div><div class="r">{rng}</div>'
                    f'<div class="d">{desc}</div></div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)
    st.caption("Graduated interventions (v2) instead of binary block/allow — friction "
               "proportional to risk. A payer on a call to a new payee escalates to a "
               "cooling-off hold even at moderate scores.")


def build_row(amount, fan_in, velocity, new_payee, device_bad, night, on_call):
    row = pd.Series({f: 0.0 for f in FEATURES})
    row.update({
        "log_amount": np.log1p(amount), "hour": 2 if night else 14,
        "is_night": float(night), "device_mismatch": float(device_bad),
        "location_mismatch": float(device_bad),
        "payee_novelty": float(new_payee), "payer_count_1h": velocity,
        "payer_amount_1h": np.log1p(amount * max(velocity, 1)),
        "payer_count_24h": velocity + 2, "amount_zscore": 3.5,
        "minutes_since_last": 5, "payee_fan_in_24h": fan_in,
        "just_below_threshold": float(9000 <= amount < 10000),
        "call_in_progress": float(on_call),
        "scam_context": float(on_call and new_payee),
    })
    row["amount_inr"] = amount
    row["payer_id"], row["payee_id"] = "you (simulated)", "new payee (simulated)"
    row["timestamp"] = pd.Timestamp.now()
    row["txn_id"] = "simulated"
    return row


def score_row(row):
    ml = float(guard.gb.predict_proba(
        row[FEATURES].to_numpy(dtype=float).reshape(1, -1))[0, 1])
    rules = min(sum(w for _, w, _ in rule_hits(row)), 1.0)
    hybrid = 0.7 * ml + 0.3 * rules
    row["hybrid_score"] = hybrid
    return ml, rules, hybrid


def show_verdict(row, ml, rules, hybrid):
    action = recommend_intervention(hybrid, row)
    gcol, mcol = st.columns([1.15, 1])
    gcol.plotly_chart(risk_gauge(hybrid, f"Hybrid risk — {risk_band(hybrid)}"),
                      use_container_width=True)
    mcol.metric("Recommended intervention", action,
                help="Graduated response: allow / step-up auth / cooling-off hold / block.")
    mcol.metric("ML score / AML-rules score", f"{ml:.2f} / {rules:.2f}",
                help="Hybrid = 0.7·ML + 0.3·rules. Rules keep structuring-type AML patterns visible even if the model hasn't seen them.")
    intervention_bands(active=action)
    st.markdown("**Why — every alert carries its reasons:**")
    for reason in guard.explain(row):
        st.write(f"- {reason}")
    st.markdown("**Investigator case narrative (templated, never faked):**")
    st.code(case_narrative(row, guard.explain(row)), language=None)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🛡️ Fraud Ops Console")
    st.caption("UPI Fraud & AML Guard — v2")
    page = st.radio("Navigate", [
        "Ops overview", "Score a transaction", "Alert queue",
        "Mule rings · V2", "Streaming scorer · V2",
        "Feedback & thresholds · V2", "Interventions · V2",
        "Model & evaluation", "Real-world context"],
        help="V2 pages are the systems closed vendor tools don't show: streaming, rings, feedback, graduated interventions.")
    st.divider()
    st.markdown("**Who it's for** — bank fraud/AML analysts and risk teams who "
                "need reasons, not just scores.")
    st.markdown("**Honest limit** — synthetic data only; not trained on real "
                "bank/NPCI data, not a production fraud system.")

st.markdown('<div class="synth">⚠️ <b>Synthetic data only</b> — inspired by real reported '
            'UPI fraud, never trained on real bank data. Detection scores are optimistic; '
            'the transferable proof is the method.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- pages
if page == "Ops overview":
    sav = savings_estimate(test)
    st.markdown("""
    <div class="hero">
      <div class="eyebrow"><span class="live">● OPS</span>&nbsp; UPI Fraud &amp; AML Guard · v2</div>
      <h1>Stop UPI fraud &amp; money<br>laundering in real time.</h1>
      <p>Hybrid ML + transparent AML rules score every payment, explain every alert,
      expose mule rings as a graph, learn from analyst labels, and respond with
      graduated interventions — the opposite of a closed vendor black box.</p>
    </div>
    <div class="trio">
      <div class="card"><b>The problem</b><p>₹1,701.29 crore of UPI fraud in Apr–Nov 2026 alone
      (RBI data to Parliament) — scams, mule accounts and structuring at payment speed.</p></div>
      <div class="card"><b>Who it's for</b><p>Fraud &amp; AML analysts triaging alerts, and risk
      teams who must justify every block to a customer and a regulator.</p></div>
      <div class="card"><b>Headline outcome</b><p>181 of 183 synthetic test frauds caught inside a
      200-alert budget — each with reasons and a case narrative.</p></div>
    </div>""", unsafe_allow_html=True)

    cta, note = st.columns([1.1, 2])
    demo = cta.button("▶  Score a suspicious payment", key="demo_top",
                      help="₹95,000 at 2 a.m. to a new payee, unrecognised device, payer on a call — the classic scam pattern.")
    note.caption("← **Primary demo action.** One click scores the classic scam pattern "
                 "(new payee, night, unknown device, payer on a call). "
                 "Tune it yourself on **Score a transaction**.")
    if demo:
        row = build_row(95000, 8, 6, True, True, True, True)
        ml, rules, hybrid = score_row(row)
        show_verdict(row, ml, rules, hybrid)

    st.subheader("Watch-floor numbers (synthetic test period)")
    cols = st.columns(4)
    cols[0].metric("Frauds caught in top 200 alerts", f"{sav['frauds_caught']} / 183",
                   help="Alert-budget metric: what an analyst team actually reviews.")
    cols[1].metric("Assumed prevented", f"₹{sav['assumed_prevented_inr']:,.0f}",
                   help=sav["assumptions"])
    cols[2].metric("Net after review cost", f"₹{sav['net_benefit_inr']:,.0f}",
                   help="Prevented value minus analyst review cost, under stated assumptions.")
    alert_rate = float((test["hybrid_score"] >= 0.45).mean())
    cols[3].metric("Payments flagged ≥ 0.45", f"{alert_rate:.1%}",
                   help="Share of test-period payments routed to hold/block review.")

    st.subheader("Intervention bands")
    intervention_bands()

    st.subheader("Top of the alert queue — right now")
    st.caption("Highest hybrid scores in the test period. Full queue with case narratives "
               "is on the Alert queue page.")
    for _, r in test.nlargest(5, "hybrid_score").iterrows():
        action = recommend_intervention(r["hybrid_score"], r)
        st.markdown(
            f'<div class="queue-row"><div class="score" style="background:{score_colour(r["hybrid_score"])}">'
            f'{r["hybrid_score"]:.2f}</div><div><b>{r["txn_id"]}</b> · ₹{r["amount_inr"]:,.0f}<br>'
            f'{r["payer_id"]} → {r["payee_id"]}</div><div style="margin-left:auto"><b>{action}</b></div></div>',
            unsafe_allow_html=True)

elif page == "Score a transaction":
    st.title("Score a transaction live")
    st.caption("Defaults are the classic scam pattern. Turn the signals off one by one "
               "and watch the gauge fall — that is the explanation working.")
    c1, c2, c3 = st.columns(3)
    amount = c1.number_input("Amount (₹)", 1, 500000, 95000,
                             help="Try ₹9,500 — just below the ₹10,000 structuring threshold.")
    fan_in = c2.slider("Payee fan-in (distinct payers, 24h)", 0, 30, 8,
                       help="Many strangers paying one account = mule fan-in signal.")
    velocity = c3.slider("Payer payments in last hour", 0, 20, 6,
                         help="Rapid-fire payments suggest a coached victim or a drained account.")
    c4, c5, c6, c7 = st.columns(4)
    new_payee = c4.checkbox("New payee", value=True)
    device_bad = c5.checkbox("Unrecognised device", value=True)
    night = c6.checkbox("Night hours (00:00–05:00)", value=True)
    on_call = c7.checkbox("Payer on a call (scam context)", value=True,
                          help="On a call + first-time payee = likely being coached by a scammer.")
    if st.button("Score transaction", key="score_sim"):
        row = build_row(amount, fan_in, velocity, new_payee, device_bad, night, on_call)
        ml, rules, hybrid = score_row(row)
        show_verdict(row, ml, rules, hybrid)
    else:
        st.markdown('<div class="empty">👆 Set the payment signals, then press '
                    '<b>Score transaction</b> to see the risk gauge, intervention and reasons.</div>',
                    unsafe_allow_html=True)

elif page == "Alert queue":
    st.title("Alert queue")
    st.caption("Top 25 by hybrid score (test period). Expand any alert for its reasons "
               "and investigator case narrative — no opaque scores.")
    rings = load_rings()["rings"]
    ring_by_node = {}
    for ring in rings:
        for node in ring["nodes"]:
            ring_by_node.setdefault(node, ring)
    alerts = test.nlargest(25, "hybrid_score")
    if alerts.empty:
        st.markdown('<div class="empty">✅ Queue clear — no alerts in this period.</div>',
                    unsafe_allow_html=True)
    for _, r in alerts.iterrows():
        action = recommend_intervention(r["hybrid_score"], r)
        st.markdown(
            f'<div class="queue-row"><div class="score" style="background:{score_colour(r["hybrid_score"])}">'
            f'{r["hybrid_score"]:.2f}</div><div><b>{r["txn_id"]}</b> · ₹{r["amount_inr"]:,.0f} · '
            f'{r["payer_id"]} → {r["payee_id"]}</div>'
            f'<div style="margin-left:auto"><b>{action}</b></div></div>',
            unsafe_allow_html=True)
        with st.expander(f"Case file — {r['txn_id']}"):
            st.write("**Reasons:** " + "; ".join(guard.explain(r)))
            st.code(case_narrative(r, guard.explain(r),
                                   ring_by_node.get(r["payee_id"])), language=None)
            st.caption(f"Ground truth (synthetic): "
                       f"{'FRAUD — ' + r['typology'] if r['is_fraud'] else 'legit'}")

elif page.startswith("Mule rings"):
    st.title("Mule-ring explorer · V2")
    st.caption("Graph components over suspicious edges: single-transaction scoring "
               "misses the network; this page exposes it, scored against ground truth.")
    result = load_rings()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rings detected", result["rings_detected"])
    c2.metric("Ring recall (test period)", f"{result['ring_recall']:.1%}",
              f"{result['rings_found']}/{result['rings_in_test_period']} rings")
    c3.metric("Node precision", f"{result['node_precision']:.3f}",
              help="Of accounts flagged as ring members, how many truly are.")
    c4.metric("Node recall", f"{result['node_recall']:.3f}",
              help="Of true ring accounts, how many the graph found.")
    st.caption("Ground truth = generator ring labels (mule + fan-in victims). "
               "Edges enter the graph at hybrid score ≥ 0.45; shared-device "
               "links connect accounts; a component needs a fan-in hub ≥ 4.")
    if result["rings"]:
        ring = result["rings"][0]
        hub = ring["hubs"][0] if ring["hubs"] else ring["nodes"][0]
        others = [n for n in ring["nodes"] if n != hub]
        pos = {hub: (0.0, 0.0)}
        for i, node in enumerate(others):
            ang = 2 * math.pi * i / max(len(others), 1)
            pos[node] = (math.cos(ang), math.sin(ang))
        ex, ey = [], []
        for node in others:
            ex += [pos[hub][0], pos[node][0], None]
            ey += [pos[hub][1], pos[node][1], None]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines",
                                 line={"color": "#7c2d12", "width": 1.5},
                                 hoverinfo="skip", name="suspicious edge"))
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in ring["nodes"]], y=[pos[n][1] for n in ring["nodes"]],
            mode="markers+text", text=ring["nodes"], textposition="top center",
            textfont={"color": TEXT, "size": 10},
            marker={"size": [30 if n == hub else 16 for n in ring["nodes"]],
                    "color": [RED if n == hub else AMBER for n in ring["nodes"]],
                    "line": {"color": "#fff", "width": 1}},
            name="accounts"))
        fig.update_layout(title=f"Largest ring — hub {hub} (red) collects from "
                                f"{len(others)} accounts · ₹{ring['value_inr']:,.0f} · "
                                f"{ring['txns']} suspicious txns",
                          height=460, showlegend=False,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PANEL,
                          font={"color": TEXT},
                          xaxis={"visible": False}, yaxis={"visible": False, "scaleanchor": "x"})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.markdown('<div class="empty">🕸️ No rings detected at the current threshold.</div>',
                    unsafe_allow_html=True)
    for i, ring in enumerate(result["rings"][:10], 1):
        with st.expander(
                f"Ring {i}: {len(ring['nodes'])} accounts · hub(s) "
                f"{', '.join(ring['hubs'][:3])} · ₹{ring['value_inr']:,.0f} · "
                f"{ring['txns']} suspicious txns"):
            st.write(f"Max fan-in {ring['max_fan_in']} · mean score "
                     f"{ring['mean_score']:.2f}")
            st.write("Accounts: " + ", ".join(ring["nodes"]))

elif page.startswith("Streaming"):
    st.title("Real-time streaming scorer · V2")
    st.write("Replays test-period transactions one at a time through the "
             "online feature state — the same code path as batch, so no "
             "train/serve skew — and measures per-transaction latency.")
    n_events = st.slider("Events to replay", 100, 2000, 200, step=100,
                         help="Each event is scored individually, as a live payment would be.")
    if st.button("Run streaming replay", key="stream_run"):
        scorer = StreamingScorer(guard)
        scorer.warm(guard.featured.iloc[guard.train_idx])
        events = test.head(n_events)
        latencies, rows = [], []
        start = time.perf_counter()
        for row in events.to_dict("records"):
            t0 = time.perf_counter()
            out = scorer.score_event(row)
            latencies.append((time.perf_counter() - t0) * 1000)
            rows.append({"txn_id": row["txn_id"],
                         "amount_inr": row["amount_inr"],
                         "score": round(out["hybrid_score"], 3),
                         "intervention": out["intervention"],
                         "fraud (truth)": row["is_fraud"]})
        elapsed = time.perf_counter() - start
        lat = np.array(latencies)
        c1, c2, c3 = st.columns(3)
        c1.metric("p50 latency", f"{np.percentile(lat, 50):.2f} ms",
                  help="Median per-transaction scoring time on this machine.")
        c2.metric("p95 latency", f"{np.percentile(lat, 95):.2f} ms")
        c3.metric("Throughput", f"{n_events / elapsed:,.0f} txn/sec",
                  help="Single-thread, in-memory state. Production needs a stream processor — stated, not hidden.")
        st.dataframe(pd.DataFrame(rows).tail(20), width="stretch")
    else:
        st.markdown('<div class="empty">⚡ Press <b>Run streaming replay</b> to score '
                    'payments one-by-one and measure live latency.</div>',
                    unsafe_allow_html=True)

elif page.startswith("Feedback"):
    st.title("Analyst feedback loop · V2")
    st.write("Cold-start protocol: base model trained on the first 20% of "
             "time; analyst labels simulated on the middle period (top "
             "alerts + most uncertain); retrained model judged on the "
             "final 30%, which nobody saw. No test leakage.")
    if st.button("Run feedback-loop experiment", key="feedback_run"):
        with st.spinner("Retraining with analyst labels…"):
            fb, ad = load_feedback()
        st.write(f"Labels collected: **{fb['labels_collected']}** "
                 f"({fb['labelled_frauds']} frauds) · evaluated on "
                 f"{fb['eval_rows']} untouched rows "
                 f"({fb['eval_frauds']} frauds)")
        st.dataframe(pd.DataFrame(
            {"before feedback": fb["before"], "after feedback": fb["after"]}).T,
            width="stretch")
        st.subheader("Adaptive per-user thresholds")
        st.caption("One global threshold punishes unusual-but-legit customers. "
                   "Per-user offsets are learned from each payer's legit history.")
        st.write(f"At {ad['target_recall']:.0%} recall: global threshold → "
                 f"**{ad['global_false_positives']}** false positives; "
                 f"per-user adaptive → **{ad['adaptive_false_positives']}** "
                 f"({ad['fp_reduction_pct']}% fewer). {ad['note']}.")
    else:
        st.markdown('<div class="empty">🔁 Press <b>Run feedback-loop experiment</b> — '
                    '200 simulated analyst labels, judged on data nobody saw.</div>',
                    unsafe_allow_html=True)

elif page.startswith("Interventions"):
    st.title("Graduated interventions · V2")
    st.caption("Friction proportional to risk, instead of binary block/allow.")
    intervention_bands()
    sim = intervention_simulation(test)
    st.write("Actions across the test period: " +
             ", ".join(f"{k} {v}" for k, v in sim["action_counts"].items()))
    st.dataframe(pd.DataFrame(
        {"graduated (v2)": sim["graduated"],
         "binary block alerts": sim["binary_block_alerts"]}).T,
        width="stretch")
    st.caption(sim["assumptions"])
    st.subheader("Scam-context ablation")
    st.caption("Does the 'on a call to a new payee' signal actually earn its place? "
               "Train with vs without it and compare — measured, not asserted.")
    if st.button("Run ablation (train with vs without scam signal)", key="ablation_run"):
        with st.spinner("Training both models…"):
            abl = scam_context_ablation(guard)
        st.dataframe(pd.DataFrame(
            {k: v for k, v in abl.items() if isinstance(v, dict)}).T,
            width="stretch")
        st.write(f"PR-AUC delta from scam-context signal: "
                 f"**{abl['delta_pr_auc']:+.4f}**")
    else:
        st.markdown('<div class="empty">🧪 Press <b>Run ablation</b> to measure the '
                    'scam-context signal instead of trusting it.</div>',
                    unsafe_allow_html=True)

elif page == "Model & evaluation":
    st.title("Model & evaluation")
    st.caption("Rules vs ML vs hybrid on a time-based hold-out — the model never "
               "sees the future it is judged on.")
    st.dataframe(comparison_table(test), width="stretch")
    sav = savings_estimate(test)
    c1, c2, c3 = st.columns(3)
    c1.metric("Frauds caught in top 200 alerts", sav["frauds_caught"])
    c2.metric("Assumed prevented (₹)", f"{sav['assumed_prevented_inr']:,.0f}")
    c3.metric("Net benefit after review cost (₹)",
              f"{sav['net_benefit_inr']:,.0f}")
    st.caption(sav["assumptions"])
    st.subheader("Failure analysis — catch rate by typology")
    st.caption("Where it fails, in the open: early mule fan-in payments look legit "
               "until the network forms.")
    st.dataframe(failure_analysis(test), width="stretch")
    fig = px.histogram(test, x="hybrid_score", color="is_fraud", nbins=40,
                       labels={"is_fraud": "fraud (1) / legit (0)"},
                       color_discrete_sequence=[CYAN, RED])
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PANEL,
                      font={"color": TEXT})
    st.plotly_chart(fig, width="stretch")

else:  # context
    st.title("Why this project exists")
    st.markdown(
        "Parliament was informed on **21 December 2026** that UPI frauds worth "
        "**₹1,701.29 crore across 19.45 lakh cases** were reported in April–November "
        "2026 (RBI data, Lok Sabha Unstarred Question No. 85), already exceeding the "
        "whole of FY26. NPCI provides banks an AI/ML fraud-monitoring solution that "
        "generates alerts and declines suspicious transactions. This project is a "
        "portfolio-scale, synthetic-data version of that idea — and v2 pushes past "
        "the standard closed vendor model: transparent explanations, graph ring "
        "detection, an analyst feedback loop, adaptive per-user thresholds, "
        "graduated interventions and a reproducible evaluation.\n\n"
        "Sources: [Lok Sabha Q85 PDF](https://sansad.in/getFile/lsapps/loksabhaquestions/annex/189/AU85_UNXANq.pdf?source=lsapps) · "
        "[The Hindu BusinessLine](https://www.thehindubusinessline.com/money-and-banking/upi-frauds-worth-1701-cr-reported-in-first-8-months-of-fy27/article71841151.ece) · "
        "[The Wire](https://thewire.in/economy/record-high-in-upi-frauds-over-19-lakh-consumers-lost-rs-1700-crore-from-april-to-november-2026)")

st.divider()
st.caption("Honest limits: synthetic data only (real fraud is adversarial and less separable) · "
           "streaming is single-process in-memory state · interventions simulated under stated "
           "assumptions · Docker image defined, first build on your machine/CI.")
