"""
Predictive Maintenance Dashboard (ACC Carnival Project Exhibition)

Run with:  streamlit run app.py
Needs in the same folder: simulate.py (SENSORS, FEATURES, add_features, build_dataset)
and model.joblib (created by train.py).
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from simulate import FEATURES, SENSORS, add_features, build_dataset

st.set_page_config(page_title="Predictive Maintenance Demo", page_icon="🛠️", layout="wide")

MODEL_PATH = Path(__file__).parent / "model.joblib"
FAULT_LEN = 120      # hours from fault injection to breakdown
WARMUP = 30          # healthy readings generated before the demo starts
VISIBLE = 120        # points shown on the live chart

FAULT_LABELS = {
    "bearing": "Bearing wear",
    "overheat": "Overheating",
    "electrical": "Electrical fault",
}
SENSOR_LABELS = {
    "temp": "Temperature (°C)",
    "vib": "Vibration (mm/s)",
    "current": "Current (A)",
    "pressure": "Pressure (bar)",
}


# ----------------------------------------------------------------------------
# Model and fleet data (cached)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    model.n_jobs = 1  # much faster for single-row predictions
    return model


@st.cache_data(show_spinner="Simulating a fresh fleet of unseen machines...")
def score_fleet(n_machines=60, seed=123):
    """Run the model over brand-new machines (different seed from training)."""
    model = load_model()
    df = add_features(build_dataset(n_machines=n_machines, seed=seed))
    df = df.sort_values(["machine", "hour"]).reset_index(drop=True)
    df["prob"] = model.predict_proba(df[FEATURES])[:, 1]
    df["prob_s"] = df.groupby("machine")["prob"].transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )
    return df[["machine", "hour", "rul", "prob_s"]]


model = load_model()


# ----------------------------------------------------------------------------
# Live machine simulation
# ----------------------------------------------------------------------------
def read_sensors(rng, p, mode):
    """Same physics as simulate.py: baseline + noise, plus drift once a fault is active."""
    temp = 60 + rng.normal(0, 1.5)
    vib = 2.0 + rng.normal(0, 0.2)
    cur = 10 + rng.normal(0, 0.4)
    pres = 5 + rng.normal(0, 0.1)
    if mode is not None and p > 0:
        if mode == "bearing":
            vib += 6 * p**2 + rng.normal(0, 0.3 * p)
            temp += 8 * p
        elif mode == "overheat":
            temp += 30 * p
            pres += 1.5 * p
        else:  # electrical
            cur += rng.normal(0, 2.5 * p) + 3 * p
            vib += 1.0 * p
    return temp, vib, cur, pres


def reset_machine():
    s = st.session_state
    rng = np.random.default_rng()
    s.rng = rng
    s.hist = []
    for h in range(WARMUP):
        t, v, c, pr = read_sensors(rng, 0, None)
        s.hist.append(dict(machine=0, hour=h, temp=t, vib=v, current=c, pressure=pr))
    s.hour = WARMUP
    s.fault = None
    s.fault_start = None
    s.broken = False
    s.running = False
    s.probs = []
    s.alert_hour = None
    s.lead_time = None


def init_state():
    if "hist" not in st.session_state:
        st.session_state.tally = dict(unplanned=0, planned=0, unneeded=0)
        reset_machine()


init_state()


def current_prob():
    s = st.session_state
    if not s.probs:
        return 0.0
    return float(np.mean(s.probs[-3:]))


def step(threshold):
    s = st.session_state
    p = 0.0 if s.fault is None else (s.hour - s.fault_start) / FAULT_LEN
    if p >= 1.0:
        s.broken = True
        s.running = False
        s.tally["unplanned"] += 1
        return
    t, v, c, pr = read_sensors(s.rng, p, s.fault)
    s.hist.append(dict(machine=0, hour=s.hour, temp=t, vib=v, current=c, pressure=pr))
    s.hour += 1
    feats = add_features(pd.DataFrame(s.hist[-40:]))
    prob = float(model.predict_proba(feats[FEATURES].tail(1))[0, 1])
    s.probs.append(prob)
    if s.fault is not None and s.alert_hour is None and current_prob() >= threshold:
        s.alert_hour = s.hour
        s.lead_time = max(FAULT_LEN - (s.hour - 1 - s.fault_start), 0)


# ----------------------------------------------------------------------------
# Button callbacks
# ----------------------------------------------------------------------------
def toggle_run():
    s = st.session_state
    if not s.broken:
        s.running = not s.running


def inject_fault():
    s = st.session_state
    if s.broken or s.fault is not None:
        return
    s.fault = s.fault_choice
    s.fault_start = s.hour
    s.alert_hour = None
    s.lead_time = None
    s.running = True


def do_maintenance():
    s = st.session_state
    if s.broken:
        pass  # breakdown was already counted as unplanned
    elif s.fault is not None:
        s.tally["planned"] += 1
    else:
        s.tally["unneeded"] += 1
    reset_machine()


def full_reset():
    st.session_state.tally = dict(unplanned=0, planned=0, unneeded=0)
    reset_machine()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    speed = st.slider("Simulation speed (seconds per hour)", 0.05, 1.0, 0.2, 0.05)
    threshold = st.slider("Alert threshold", 0.40, 0.95, 0.60, 0.05,
                          help="Lower = earlier alerts but more false alarms.")
    st.subheader("Cost assumptions")
    c_break = st.number_input("Unplanned breakdown cost", 1000, 100000, 10000, 500)
    c_plan = st.number_input("Planned maintenance cost", 100, 50000, 2000, 100)
    c_false = st.number_input("Extra cost per false alarm", 0, 10000, 500, 100)
    st.caption("All costs are illustrative assumptions for the simulation.")
    st.button("Reset everything", on_click=full_reset)

# Advance the simulation before drawing (so the screen shows the latest state)
if st.session_state.running and not st.session_state.broken:
    step(threshold)

s = st.session_state

# ----------------------------------------------------------------------------
# Header and controls
# ----------------------------------------------------------------------------
st.title("🛠️ Predictive Maintenance: catch failures before they happen")
st.caption("Simulated sensor data · Random Forest model · Trained on 150 run-to-failure machines")

tab_live, tab_cost = st.tabs(["Live monitor", "Cost impact"])

with tab_live:
    c1, c2, c3, c4 = st.columns([1, 1.4, 1.2, 1.2])
    c1.button("⏸ Pause" if s.running else "▶ Start", on_click=toggle_run,
              disabled=s.broken)
    c2.selectbox("Failure mode", list(FAULT_LABELS), format_func=FAULT_LABELS.get,
                 key="fault_choice", label_visibility="collapsed")
    c3.button("💥 Inject fault", on_click=inject_fault,
              disabled=s.broken or s.fault is not None, type="primary")
    c4.button("🔧 Perform maintenance", on_click=do_maintenance)

    prob = current_prob()

    # Status banner
    if s.broken:
        st.error("🚨 BREAKDOWN: unplanned downtime. The machine failed before maintenance was done.")
    elif s.alert_hour is not None and s.fault is not None:
        st.warning(f"⚠️ FAILURE PREDICTED: schedule maintenance now. "
                   f"The model raised this alert about {s.lead_time} hours before breakdown.")
    elif s.fault is not None:
        st.info("Fault injected. The model is analysing the sensor trends...")
    else:
        st.success("✅ Machine healthy. Press Start, then Inject fault.")

    left, right = st.columns([2.3, 1])

    # Live sensor chart
    with left:
        data = pd.DataFrame(s.hist[-VISIBLE:])
        fig = make_subplots(rows=2, cols=2, subplot_titles=[SENSOR_LABELS[k] for k in SENSORS],
                            vertical_spacing=0.16, horizontal_spacing=0.08)
        colors = ["#e4572e", "#2e86ab", "#f6a721", "#6a994e"]
        for i, sensor in enumerate(SENSORS):
            fig.add_trace(
                go.Scatter(x=data["hour"], y=data[sensor], mode="lines",
                           line=dict(color=colors[i], width=2), showlegend=False),
                row=i // 2 + 1, col=i % 2 + 1,
            )
        if s.fault_start is not None:
            for r in (1, 2):
                for cc in (1, 2):
                    fig.add_vline(x=s.fault_start, line_dash="dot", line_color="gray", row=r, col=cc)
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig)

    # Health gauge
    with right:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "valueformat": ".0f"},
            title={"text": "Failure risk (next 48 h)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#222"},
                "steps": [
                    {"range": [0, 30], "color": "#8fd694"},
                    {"range": [30, threshold * 100], "color": "#ffd166"},
                    {"range": [threshold * 100, 100], "color": "#ef476f"},
                ],
            },
        ))
        gauge.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=10))
        st.plotly_chart(gauge)

        hours_since = 0 if s.fault_start is None else min(s.hour - s.fault_start, FAULT_LEN)
        st.metric("Hours since fault", hours_since)
        st.metric("Model warning lead time",
                  f"{s.lead_time} h" if s.lead_time is not None else "-")

    # Session scoreboard
    st.subheader("Your session")
    t = s.tally
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Breakdowns (unplanned)", t["unplanned"])
    m2.metric("Failures prevented (planned)", t["planned"])
    m3.metric("Unnecessary maintenance", t["unneeded"])
    session_cost = t["unplanned"] * c_break + t["planned"] * c_plan + t["unneeded"] * (c_plan + c_false)
    m4.metric("Session cost", f"{session_cost:,.0f}")

# ----------------------------------------------------------------------------
# Cost impact tab (uses unseen simulated machines)
# ----------------------------------------------------------------------------
with tab_cost:
    st.subheader("Fleet-level impact: with vs without prediction")
    scored = score_fleet()
    n_fleet = scored["machine"].nunique()

    missed = detected = false_alarms = 0
    lead_times = []
    for _, g in scored.groupby("machine"):
        alerts = g[g["prob_s"] >= threshold]
        if alerts.empty:
            missed += 1
            continue
        first_rul = alerts["rul"].iloc[0]
        if first_rul < 6:           # alert too late to act
            missed += 1
        else:
            detected += 1
            lead_times.append(first_rul)
            if first_rul > 72:      # alert far too early = wasted maintenance
                false_alarms += 1

    cost_without = n_fleet * c_break
    cost_with = missed * c_break + detected * c_plan + false_alarms * c_false
    saving = cost_without - cost_with
    pct = 100 * saving / cost_without if cost_without else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Machines simulated", n_fleet)
    k2.metric("Failures caught in time", f"{detected}/{n_fleet}")
    k3.metric("Median warning time", f"{int(np.median(lead_times))} h" if lead_times else "-")
    k4.metric("Cost reduction", f"{pct:.0f}%")

    bar = go.Figure(go.Bar(
        x=["Without prediction\n(run to failure)", "With prediction\n(planned maintenance)"],
        y=[cost_without, cost_with],
        marker_color=["#ef476f", "#06d6a0"],
        text=[f"{cost_without:,.0f}", f"{cost_with:,.0f}"],
        textposition="outside",
    ))
    bar.update_layout(height=380, yaxis_title="Total cost", margin=dict(t=20))
    st.plotly_chart(bar)

    st.caption(
        f"Based on {n_fleet} unseen simulated machines and the cost assumptions in the sidebar. "
        f"Missed failures: {missed}. Premature alerts: {false_alarms}. "
        "Results come from simulation, not real factory data."
    )

# ----------------------------------------------------------------------------
# Keep the simulation ticking
# ----------------------------------------------------------------------------
if s.running and not s.broken:
    time.sleep(speed)
    st.rerun()