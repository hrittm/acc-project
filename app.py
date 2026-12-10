"""
Predictive Maintenance Control Room (v2)       Run:  streamlit run app.py

Needs in the same folder:  simulate.py, model.joblib, model_rul.joblib, model_diag.joblib
(all created by:  python train.py).  Live hardware tab: hw_stream.py + hw_model.joblib
(committed; rebuilt automatically if missing) + hw_live.csv (written by the tab's stream or by
python hw_tools.py live --port COM3).  Optional: metrics.json, plots/, cmapss_results.json.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import hw_stream
from simulate import FEATURES, SENSORS, add_features, build_dataset

st.set_page_config(page_title="Predictive Maintenance Control Room", page_icon="🛠️", layout="wide")

BASE = Path(__file__).parent
N_MACHINES = 12
FAULT_RANGE = (90, 150)   # hours from fault start to breakdown (random per machine)
WARMUP = 30
VISIBLE = 120
RUL_CAP = 150
AUTO_FAULT_P = 0.006      # per machine per tick, when autopilot is on
NAMES = [f"M-{i + 1:02d}" for i in range(N_MACHINES)]

FAULT_LABELS = {"bearing": "Bearing wear", "overheat": "Overheating", "electrical": "Electrical fault"}
ACTIONS = {
    "bearing": "Inspect and lubricate or replace the bearing",
    "overheat": "Check cooling and ventilation, reduce the load",
    "electrical": "Inspect windings, connectors and power supply",
}
SENSOR_LABELS = {"temp": "Temperature (°C)", "vib": "Vibration (mm/s)",
                 "current": "Current (A)", "pressure": "Pressure (bar)"}
STAT_WORDS = {"mean": "level", "std": "variability", "slope": "trend"}
SENSOR_NAMES = {"temp": "Temperature", "vib": "Vibration", "current": "Current", "pressure": "Pressure"}
HW_ACTIONS = {
    "healthy": "Normal operation",
    "unbalance": "Rotor unbalance: check the shaft or blade for added weight or damage",
    "overload": "Overload or friction: check for obstruction, seized bearing or excess load",
    "loose": "Loose mounting: tighten bolts and mounts",
}
HW_FEATURE_WORDS = {"rms_x": "X vibration", "rms_y": "Y vibration", "rms_z": "Z vibration",
                    "peak": "Vibration peak", "crest": "Crest factor",
                    "current_a": "Motor current", "temp_c": "Temperature"}
HW_SCENARIOS = {k: v["title"] for k, v in hw_stream.SCENARIOS.items()}


def hw_pretty(col):
    if col.endswith("_mean"):
        return f"{HW_FEATURE_WORDS[col[:-5]]} (avg)"
    if col.endswith("_std"):
        return f"{HW_FEATURE_WORDS[col[:-4]]} (variability)"
    return HW_FEATURE_WORDS[col]


# ----------------------------------------------------------------------------
# Models (cached)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_models():
    def _load():
        return (
            joblib.load(BASE / "model.joblib"),
            joblib.load(BASE / "model_rul.joblib"),
            joblib.load(BASE / "model_diag.joblib"),
        )

    try:
        fail, rul, diag = _load()
    except FileNotFoundError:
        return None
    except Exception:
        subprocess.run([sys.executable, str(BASE / "train.py")], cwd=BASE, check=True)
        fail, rul, diag = _load()
    for m in (fail, rul, diag):
        m.n_jobs = 1   # much faster for tiny batches
    return fail, rul, diag


models = load_models()
if models is None:
    st.error("Model files not found. Run `python train.py` in this folder first.")
    st.stop()
fail_model, rul_model, diag_model = models


@st.cache_resource
def get_explainer():
    try:
        import shap
        return shap.TreeExplainer(fail_model)
    except Exception:
        return None


@st.cache_resource
def load_hw_bundle():
    """The committed hardware model; trained from synthetic sessions if it is missing."""
    return hw_stream.ensure_model(BASE / hw_stream.MODEL_NAME)


@st.cache_resource
def get_hw_explainer():
    try:
        import shap
        return shap.TreeExplainer(load_hw_bundle()["risk"])
    except Exception:
        return None


def shap_pos(sv):
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def pretty(feature):
    sensor, stat = feature.rsplit("_", 1)
    return f"{SENSOR_NAMES[sensor]} {STAT_WORDS[stat]}"


@st.cache_data
def png(path):
    return Path(path).read_bytes()


def show_png(rel, **kw):
    p = BASE / rel
    if p.exists():
        st.image(png(str(p)), **kw)


def load_json(name):
    p = BASE / name
    return json.load(open(p)) if p.exists() else None


@st.cache_data(show_spinner="Simulating a fresh fleet of unseen machines...")
def score_fleet(n_machines=60, seed=123):
    df = add_features(build_dataset(n_machines=n_machines, seed=seed))
    df = df.sort_values(["machine", "hour"]).reset_index(drop=True)
    df["prob"] = fail_model.predict_proba(df[FEATURES])[:, 1]
    df["prob_s"] = df.groupby("machine")["prob"].transform(lambda x: x.rolling(3, min_periods=1).mean())
    return df[["machine", "hour", "rul", "prob_s"]]


# ----------------------------------------------------------------------------
# Fleet simulation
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
        else:
            cur += rng.normal(0, 2.5 * p) + 3 * p
            vib += 1.0 * p
    return temp, vib, cur, pres


def new_machine(i):
    rng = np.random.default_rng()
    hist = []
    for h in range(WARMUP):
        t, v, c, p = read_sensors(rng, 0, None)
        hist.append(dict(machine=i, hour=h, temp=t, vib=v, current=c, pressure=p))
    return dict(id=i, name=f"M-{i + 1:02d}", rng=rng, hist=hist, hour=WARMUP, fault=None,
                fault_start=None, fault_len=int(rng.integers(*FAULT_RANGE)), broken=False,
                probs=[], ruls=[], true_ruls=[], diags=[], alert_hour=None, lead_time=None, last_X=None)


def init_state():
    s = st.session_state
    if "fleet" not in s:
        s.fleet = [new_machine(i) for i in range(N_MACHINES)]
        s.tally = dict(unplanned=0, planned=0, unneeded=0)
        s.running = False
    if "work_orders" not in s:
        s.work_orders = []   # maintenance log; survives Start/Pause reruns, cleared by Reset
    # sel_name is also the Fleet selectbox's widget key, and Streamlit drops a
    # widget's state once that widget stops rendering (any other view). Mirror
    # the last selection in _sel_name_last so switching tabs keeps the machine.
    if "sel_name" not in s:
        s.sel_name = s.get("_sel_name_last", NAMES[0])
    s._sel_name_last = s.sel_name


init_state()
s = st.session_state


def sel_i():
    return NAMES.index(s.sel_name)


def sm_prob(m):
    return float(np.mean(m["probs"][-3:])) if m["probs"] else 0.0


def sm_rul(m):
    return float(np.mean(m["ruls"][-3:])) if m["ruls"] else float(RUL_CAP)


def sm_diag(m):
    return np.mean(m["diags"][-5:], axis=0) if m["diags"] else np.zeros(len(diag_model.classes_))


def status_of(m, thr):
    if m["broken"]:
        return "BROKEN"
    p = sm_prob(m)
    return "CRITICAL" if p >= thr else ("WARNING" if p >= 0.30 else "HEALTHY")


def rul_text(m):
    r = sm_rul(m)
    return f"{RUL_CAP - 5}+ h" if r >= RUL_CAP - 5 else f"{r:.0f} h"


def diag_name(m):
    d = sm_diag(m)
    return diag_model.classes_[int(np.argmax(d))] if d.sum() > 0 else None


def top_driver(m):
    """The feature with the largest positive SHAP push toward failure in the last window.

    None when there is no explanation to give (no window scored yet, shap missing,
    or nothing pushes toward failure).
    """
    if m["last_X"] is None:
        return None
    explainer = get_explainer()
    if explainer is None:
        return None
    try:
        vals = pd.Series(shap_pos(explainer.shap_values(m["last_X"]))[0], index=FEATURES)
    except Exception:
        return None
    vals = vals.dropna()
    if vals.empty or float(vals.max()) <= 0:
        return None
    return pretty(str(vals.idxmax()))


# Threshold below which the app shows no diagnosis at all (same gate as the detail view).
DIAG_MIN_RISK = 0.25


def work_order(m, c_break, c_plan):
    """One row for the maintenance log, built from what the app knows at dispatch time."""
    risk = 0.0 if m["broken"] else sm_prob(m)
    if m["broken"]:
        status = "Unplanned breakdown"
        saved = 0.0          # breakdown already happened; a visit now saves nothing
    elif m["fault"] is not None:
        status = "Planned maintenance"
        saved = float(c_break) - float(c_plan)
    else:
        status = "Unnecessary visit"
        saved = 0.0          # no fault existed, so nothing was avoided
    # Diagnosis and driver are only meaningful once the risk has actually risen.
    explained = m["broken"] or risk >= DIAG_MIN_RISK
    fault = diag_name(m) if explained else None
    driver = top_driver(m) if explained else None
    return {
        "Timestamp (UTC)": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S"),
        "Machine": m["name"],
        "Fault type (predicted)": FAULT_LABELS.get(fault, fault) if fault else "No fault predicted",
        "Top sensor driver": driver or "—",
        "Cost saved (USD)": round(float(saved), 2),
        "Status": status,
    }


def inject(m, mode):
    m["fault"] = mode
    m["fault_start"] = m["hour"]
    m["alert_hour"] = None
    m["lead_time"] = None


def fast_features(m, w=12):
    """Same numbers as simulate.add_features for the latest reading, but much faster."""
    arr = np.array([[h[k] for k in SENSORS] for h in m["hist"][-(w + 1):]])
    win = arr[-w:]
    out = []
    for j in range(len(SENSORS)):
        out += [win[:, j].mean(), win[:, j].std(ddof=1), (arr[-1, j] - arr[0, j]) / w]
    return out


def step_fleet(thr, autopilot):
    live = []
    for m in s.fleet:
        if m["broken"]:
            continue
        if autopilot and m["fault"] is None and m["rng"].random() < AUTO_FAULT_P:
            inject(m, str(m["rng"].choice(list(FAULT_LABELS))))
        elapsed = 0 if m["fault"] is None else m["hour"] - m["fault_start"]
        p = 0.0 if m["fault"] is None else elapsed / m["fault_len"]
        if p >= 1.0:
            m["broken"] = True
            s.tally["unplanned"] += 1
            continue
        t, v, c, pr = read_sensors(m["rng"], p, m["fault"])
        m["hist"].append(dict(machine=m["id"], hour=m["hour"], temp=t, vib=v, current=c, pressure=pr))
        m["true_ruls"].append(np.nan if m["fault"] is None else m["fault_len"] - elapsed)
        m["hour"] += 1
        live.append(m)
    if not live:
        return
    X = pd.DataFrame([fast_features(m) for m in live], columns=FEATURES, index=[m["id"] for m in live])
    prob = fail_model.predict_proba(X)[:, 1]
    rul = rul_model.predict(X)
    dg = diag_model.predict_proba(X)
    for k, m in enumerate(live):
        m["probs"].append(float(prob[k]))
        m["ruls"].append(float(rul[k]))
        m["diags"].append(dg[k])
        m["last_X"] = X.iloc[[k]]
        if m["fault"] is not None and m["alert_hour"] is None and sm_prob(m) >= thr:
            m["alert_hour"] = m["hour"]
            m["lead_time"] = max(m["fault_len"] - (m["hour"] - 1 - m["fault_start"]), 0)


# ----------------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------------
def toggle_run():
    s.running = not s.running


def select(i):
    s.sel_name = NAMES[i]
    s._sel_name_last = NAMES[i]


def inspect(i):
    """Inspect: select the machine AND jump to its detail view."""
    s.sel_name = NAMES[i]
    s._sel_name_last = NAMES[i]
    s.view = VIEWS[1]


def inject_selected():
    m = s.fleet[sel_i()]
    if not m["broken"] and m["fault"] is None:
        inject(m, s.fault_choice)
        s.running = True


def dispatch():
    m = s.fleet[sel_i()]
    # Log the work order before the machine is reset, using the numbers on screen right now.
    s.work_orders.append(work_order(m, s.c_break, s.c_plan))
    if m["broken"]:
        pass   # breakdown already counted as unplanned
    elif m["fault"] is not None:
        s.tally["planned"] += 1
    else:
        s.tally["unneeded"] += 1
    s.fleet[sel_i()] = new_machine(m["id"])


def reset_all():
    for k in ("fleet", "tally", "running", "sel_name", "_sel_name_last", "work_orders"):
        s.pop(k, None)
    init_state()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    speed = st.slider("Seconds per simulated hour", 0.05, 1.0, 0.2, 0.05)
    threshold = st.slider("Alert threshold", 0.40, 0.95, 0.60, 0.05,
                          help="Lower = earlier alerts but more false alarms.")
    autopilot = st.checkbox("Autopilot: random faults appear in the fleet", value=True)
    hw_refresh = st.checkbox("Auto-refresh the hardware tab", value=False)
    st.subheader("Cost assumptions")
    c_break = st.number_input("Unplanned breakdown cost", 1000, 100000, 10000, 500, key="c_break")
    c_plan = st.number_input("Planned maintenance cost", 100, 50000, 2000, 100, key="c_plan")
    c_false = st.number_input("Extra cost per false alarm", 0, 10000, 500, 100, key="c_false")
    st.caption("All costs are illustrative assumptions for the simulation.")
    st.button("Reset everything", on_click=reset_all)

if s.running:
    step_fleet(threshold, autopilot)

# ----------------------------------------------------------------------------
# Header + tabs
# ----------------------------------------------------------------------------
st.title("🛠️ Predictive Maintenance Control Room")
st.caption("Simulated fleet · failure alerts, remaining-useful-life and fault diagnosis · explainable AI")
# The tick loop reruns the script ~5x a second, which makes Streamlit's "running"
# indicator (the runner icon and Stop button, top right) flicker on and off.
st.markdown("<style>[data-testid='stStatusWidget']{display:none;}</style>", unsafe_allow_html=True)
VIEWS = ["Fleet", "Machine detail", "Model lab", "Cost impact", "Live hardware"]
# A view switcher (not st.tabs) so buttons can navigate: st.tabs cannot be switched from code.
view = st.segmented_control("View", VIEWS, key="view", selection_mode="single",
                             label_visibility="collapsed", default=VIEWS[0])
if not view:
    view = s.get("_last_view", VIEWS[0])
s._last_view = view

# ----- Fleet tab --------------------------------------------------------------
if view == "Fleet":
    # Breathing room between a card and its Inspect button (Streamlit's default gap is tight).
    st.markdown(
        "<style>.st-key-fleet_grid div[data-testid='stVerticalBlock'] { gap: 2.4rem; }</style>",
        unsafe_allow_html=True)
    stats = [status_of(m, threshold) for m in s.fleet]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Healthy", stats.count("HEALTHY"))
    k2.metric("Warning", stats.count("WARNING"))
    k3.metric("Critical", stats.count("CRITICAL"))
    k4.metric("Broken down", stats.count("BROKEN"))
    t = s.tally
    cost = t["unplanned"] * c_break + t["planned"] * c_plan + t["unneeded"] * (c_plan + c_false)
    k5.metric("Session cost", f"{cost:,.0f}")

    c1, c2, c3, c4, c5 = st.columns([1, 1.4, 1.5, 1.2, 1.5])
    c1.button("⏸ Pause" if s.running else "▶ Start", on_click=toggle_run)
    c2.selectbox("Machine", NAMES, index=NAMES.index(s.sel_name), key="sel_name",
                 label_visibility="collapsed")
    s._sel_name_last = s.sel_name
    c3.selectbox("Failure mode", list(FAULT_LABELS), format_func=FAULT_LABELS.get,
                 key="fault_choice", label_visibility="collapsed")
    sel = s.fleet[sel_i()]
    c4.button("💥 Inject fault", on_click=inject_selected, type="primary",
              disabled=sel["broken"] or sel["fault"] is not None)
    c5.button("🔧 Send technician", on_click=dispatch)

    COLORS = {"HEALTHY": ("#d8f3dc", "#1b4332"), "WARNING": ("#fff3bf", "#7f5f00"),
              "CRITICAL": ("#ffc9c9", "#8a0000"), "BROKEN": ("#343a40", "#ffffff")}
    with st.container(key="fleet_grid"):
        for row in range(N_MACHINES // 4):
            cols = st.columns(4)
            for j, col in enumerate(cols):
                m = s.fleet[row * 4 + j]
                stt = status_of(m, threshold)
                bg, fg = COLORS[stt]
                dn = diag_name(m)
                sub = "Breakdown" if m["broken"] else (f"RUL {rul_text(m)}" + (f" · {dn}" if dn and sm_prob(m) >= 0.3 else ""))
                risk = "—" if m["broken"] else f"{sm_prob(m) * 100:.0f}%"
                with col:
                    st.markdown(
                        f"<div style='background:{bg};color:{fg};border-radius:12px;padding:12px 14px;'>"
                        f"<div style='display:flex;justify-content:space-between;font-weight:700'>"
                        f"<span>{m['name']}</span><span style='font-size:12px'>{stt}</span></div>"
                        f"<div style='font-size:28px;font-weight:800;line-height:1.2'>{risk}</div>"
                        f"<div style='font-size:12px'>{sub}</div></div>", unsafe_allow_html=True)
                    st.button("Inspect", key=f"insp_{m['id']}", on_click=inspect,
                              args=(m["id"],), use_container_width=True)

    st.subheader("Maintenance priority")
    rows = []
    for m in s.fleet:
        stt = status_of(m, threshold)
        if stt in ("WARNING", "CRITICAL", "BROKEN"):
            dn = diag_name(m)
            rows.append({"Machine": m["name"], "Status": stt,
                         "Risk": "—" if m["broken"] else f"{sm_prob(m) * 100:.0f}%",
                         "Predicted RUL": "0 h" if m["broken"] else rul_text(m),
                         "Likely cause": FAULT_LABELS.get(dn, "-") if dn else "-",
                         "Recommended action": "Repair and investigate" if m["broken"] else ACTIONS.get(dn, "Monitor"),
                         "_sort": -1 if m["broken"] else sm_rul(m)})
    if rows:
        tbl = pd.DataFrame(rows).sort_values("_sort").drop(columns="_sort")
        st.dataframe(tbl, hide_index=True)
    else:
        st.success("All machines healthy. Press Start (autopilot will introduce faults), or inject one yourself.")

    # ----- maintenance work orders (audit trail of Send technician) -------------------
    st.divider()
    wo_head, wo_btn = st.columns([2.1, 1.9])
    with wo_head:
        st.subheader("Maintenance work orders")
        st.caption("One row per technician dispatch. Cost saved = unplanned breakdown cost − planned "
                   "maintenance cost, and only when a predicted fault was actually caught before breakdown. "
                   "Fault type and sensor driver are filled once the risk has risen above 25%; on a quiet "
                   "machine the row says no fault was predicted.")
    wo = pd.DataFrame(s.work_orders)
    with wo_btn:
        if wo.empty:
            st.download_button("⬇️ Download maintenance report (CSV)", data=b"",
                               file_name="maintenance_work_orders.csv", disabled=True,
                               help="No work orders yet — send a technician first.",
                               use_container_width=True)
        else:
            csv_rows = wo.copy()
            csv_rows["Cost saved (USD)"] = csv_rows["Cost saved (USD)"].map(
                lambda v: f"{v:.2f}")
            # utf-8-sig: Excel needs the BOM to read the ° / · characters and the en dash as UTF-8.
            st.download_button(
                "⬇️ Download maintenance report (CSV)",
                data=csv_rows.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"maintenance_work_orders_{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}.csv",
                mime="text/csv", use_container_width=True)

    if wo.empty:
        st.info("No work orders yet. Send a technician to a machine and the dispatch is logged here.")
    else:
        tw = s.tally
        saved_total = float(wo["Cost saved (USD)"].sum())
        unneeded_cost = tw["unneeded"] * (c_plan + c_false)
        net = saved_total - unneeded_cost
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Work orders", len(wo), help="Every Send technician click, faults or not.")
        m2.metric("Cost saved on caught faults", f"{saved_total:,.0f}",
                  help=f"{tw['planned']} dispatch(es) with a predicted fault, each saving the difference "
                       f"between the two costs at the moment it was logged.")
        m3.metric("Cost of unnecessary visits", f"{unneeded_cost:,.0f}",
                  help=f"{tw['unneeded']} dispatch(es) with no fault, each costing {c_plan + c_false:,.0f}.")
        m4.metric("Net saving", f"{net:,.0f}",
                  help="Session cost above is what the fleet actually cost; without intervention the "
                       "machines that failed or were caught would each have cost the breakdown cost.")
        st.dataframe(wo, hide_index=True, use_container_width=True,
                     column_config={
                         # Explicit widths, or the last column gets clipped at the table edge.
                         "Timestamp (UTC)": st.column_config.TextColumn(width=145),
                         "Machine": st.column_config.TextColumn(width=75),
                         "Fault type (predicted)": st.column_config.TextColumn(width=140),
                         "Top sensor driver": st.column_config.TextColumn(width=140),
                         "Cost saved (USD)": st.column_config.NumberColumn(width=110, format="%.0f"),
                         "Status": st.column_config.TextColumn(width=155)})
        cost_no_action = (tw["unplanned"] + tw["planned"]) * c_break
        reconciled_net = cost_no_action - cost
        rate_note = (
            "" if abs(net - reconciled_net) < 0.01
            else f" (At current sidebar rates, net saving = {reconciled_net:,.0f}; historical rows keep the rates active when logged.)"
        )
        st.caption(
            f"Reconciliation: {tw['unplanned']} breakdown(s) × {c_break:,.0f} + {tw['planned']} planned × "
            f"{c_plan:,.0f} + {tw['unneeded']} unnecessary × {c_plan + c_false:,.0f} = "
            f"{cost:,.0f} session cost (header). Without intervention the "
            f"{tw['unplanned'] + tw['planned']} machines that broke or were caught would have cost "
            f"{cost_no_action:,.0f}, so net saving = {cost_no_action:,.0f} − {cost:,.0f} = {reconciled_net:,.0f}. "
            f"The CSV holds these {len(wo)} rows; its cost column sums to {saved_total:,.0f}, and "
            f"{saved_total:,.0f} − {unneeded_cost:,.0f} spent on unnecessary visits = {net:,.0f}.{rate_note}")

# ----- Machine detail tab ---------------------------------------------------------
elif view == "Machine detail":
    m = s.fleet[sel_i()]
    st.subheader(f"{m['name']}  ·  {status_of(m, threshold)}")
    if m["broken"]:
        st.error("🚨 BREAKDOWN: unplanned downtime. Send a technician.")
    elif m["alert_hour"] is not None:
        st.warning(f"⚠️ FAILURE PREDICTED. The model raised this alert about {m['lead_time']} hours before breakdown.")
    elif m["fault"] is not None:
        st.info("Fault injected. The model is analysing sensor trends...")
    else:
        st.success("✅ Machine healthy.")

    left, right = st.columns([2.3, 1])
    with left:
        data = pd.DataFrame(m["hist"][-VISIBLE:])
        fig = make_subplots(rows=2, cols=2, subplot_titles=[SENSOR_LABELS[k] for k in SENSORS],
                            vertical_spacing=0.16, horizontal_spacing=0.08)
        colors = ["#e4572e", "#2e86ab", "#f6a721", "#6a994e"]
        for i, sensor in enumerate(SENSORS):
            fig.add_trace(go.Scatter(x=data["hour"], y=data[sensor], mode="lines",
                                     line=dict(color=colors[i], width=2), showlegend=False),
                          row=i // 2 + 1, col=i % 2 + 1)
        if m["fault_start"] is not None:
            for r in (1, 2):
                for cc in (1, 2):
                    fig.add_vline(x=m["fault_start"], line_dash="dot", line_color="gray", row=r, col=cc)
        fig.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, key="detail_sensors")
    with right:
        prob = 0.0 if m["broken"] else sm_prob(m)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".0f"},
            title={"text": "Failure risk (next 48 h)"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#222"},
                   "steps": [{"range": [0, 30], "color": "#8fd694"},
                             {"range": [30, threshold * 100], "color": "#ffd166"},
                             {"range": [threshold * 100, 100], "color": "#ef476f"}]}))
        gauge.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=10))
        st.plotly_chart(gauge, key="detail_gauge")
        st.metric("Predicted remaining life", "0 h" if m["broken"] else rul_text(m))
        if m["fault"] is not None and not m["broken"]:
            st.metric("Actual remaining life (simulation truth)",
                      f"{m['fault_len'] - (m['hour'] - m['fault_start'])} h")
        st.metric("Warning lead time", f"{m['lead_time']} h" if m["lead_time"] is not None else "-")

    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown("**Fault diagnosis**")
        dprob = sm_diag(m)
        if dprob.sum() > 0 and sm_prob(m) >= 0.25:
            figd = go.Figure(go.Bar(x=dprob * 100, y=[FAULT_LABELS[c] for c in diag_model.classes_],
                                    orientation="h", marker_color="#2e86ab"))
            figd.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10),
                               xaxis=dict(range=[0, 100], title="Confidence %"))
            st.plotly_chart(figd, key="detail_diag")
            st.write("**Recommended action:** " + ACTIONS[diag_model.classes_[int(np.argmax(dprob))]])
        else:
            st.caption("Diagnosis appears once the risk starts rising.")
    with d2:
        st.markdown("**Remaining life: prediction vs truth**")
        if len(m["ruls"]) > 3:
            n = min(len(m["ruls"]), VISIBLE)
            figr = go.Figure()
            figr.add_trace(go.Scatter(y=m["ruls"][-n:], mode="lines", name="Predicted", line=dict(color="#e4572e")))
            figr.add_trace(go.Scatter(y=m["true_ruls"][-n:], mode="lines", name="Actual",
                                      line=dict(color="gray", dash="dash")))
            figr.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Hours",
                               legend=dict(orientation="h", y=1.15))
            st.plotly_chart(figr, key="detail_rul")
        else:
            st.caption("Press Start to stream data.")
    with d3:
        st.markdown("**Why is the risk this high? (SHAP)**")
        explainer = get_explainer()
        explain_on = st.checkbox("Explain the prediction", value=True, key="explain_on")
        if explainer is None:
            st.caption("Install the `shap` package to enable explanations.")
        elif explain_on and m["last_X"] is not None and sm_prob(m) >= 0.25 and not m["broken"]:
            vals = pd.Series(shap_pos(explainer.shap_values(m["last_X"]))[0], index=FEATURES)
            top = vals.reindex(vals.abs().sort_values(ascending=False).index)[:6][::-1]
            figs = go.Figure(go.Bar(x=top.values, y=[pretty(f) for f in top.index], orientation="h",
                                    marker_color=["#ef476f" if v > 0 else "#06d6a0" for v in top.values]))
            figs.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10),
                               xaxis_title="Push toward failure (red) or health (green)")
            st.plotly_chart(figs, key="detail_shap")
        else:
            st.caption("Explanation appears when the risk rises above 25%.")

# ----- Model lab tab --------------------------------------------------------------
elif view == "Model lab":
    st.subheader("How good are the models?")
    st.caption("All results are on held-out machines (split by machine, never by row).")
    met = load_json("metrics.json")
    if met:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**1. Model comparison** (alert: fails within {met['horizon_h']} h)")
            st.dataframe(pd.DataFrame(met["comparison"]).round(3), hide_index=True)
            show_png("plots/model_comparison.png")
        with c2:
            st.markdown("**2. Remaining useful life (RUL)**")
            r = met["rul"]
            st.write(f"Average error in the last {met['rul_cap_h']} h before failure: **{r['mae_last150h']:.1f} h**; "
                     f"in the last 48 h: **{r['mae_last48h']:.1f} h**.")
            show_png("plots/rul_scatter.png")
        c3, c4 = st.columns(2)
        with c3:
            st.markdown(f"**3. Fault diagnosis** (accuracy {met['diagnosis']['accuracy'] * 100:.1f}%)")
            st.caption("The simulated fault signatures are very distinct. The hardware rig is the harder, real test.")
            show_png("plots/diagnosis_confusion.png")
        with c4:
            st.markdown("**4. Explainability: what drives the alert**")
            show_png("plots/shap_summary.png")
    else:
        st.info("Run `python train.py` to generate the results shown here.")

    st.markdown("**5. Validation on NASA C-MAPSS turbofan data**")
    cm = load_json("cmapss_results.json")
    if cm:
        a, b, c = st.columns(3)
        a.metric("Engines used for training", cm["engines_train"])
        a.metric("Baseline RMSE (predict the average)", f"{cm['baseline_rmse_predict_mean']:.1f}")
        b.metric("Validation RMSE (cycles)", f"{cm['val_rmse']:.1f}")
        b.metric("Validation MAE (cycles)", f"{cm['val_mae']:.1f}")
        if "test_rmse_official" in cm:
            c.metric("Official test RMSE (cycles)", f"{cm['test_rmse_official']:.1f}")
            c.metric("Official test engines", cm["test_engines"])
        show_png("plots/cmapss_rul.png", width=380)
    else:
        st.info("Download NASA C-MAPSS and run `python cmapss_validate.py` to show real-data validation here.")

    if (BASE / "plots/hw_confusion.png").exists():
        real = load_hw_bundle().get("diagnosis_trained_on") == "recordings"
        if real:
            st.markdown("**6. Real hardware fault diagnosis (held-out recording sessions)**")
        else:
            st.markdown("**6. Hardware-pipeline diagnosis (held-out synthetic sessions, no real rig data yet)**")
            st.caption("The rig has not been trained on real recordings yet.")
        show_png("plots/hw_confusion.png", width=420)

# ----- Cost impact tab --------------------------------------------------------------
elif view == "Cost impact":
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
        if first_rul < 6:
            missed += 1
        else:
            detected += 1
            lead_times.append(first_rul)
            if first_rul > 72:
                false_alarms += 1
    cost_without = n_fleet * c_break
    cost_with = missed * c_break + detected * c_plan + false_alarms * c_false
    pct = 100 * (cost_without - cost_with) / cost_without if cost_without else 0

    a, b, c, d = st.columns(4)
    a.metric("Machines simulated", n_fleet)
    b.metric("Failures caught in time", f"{detected}/{n_fleet}")
    c.metric("Median warning time", f"{int(np.median(lead_times))} h" if lead_times else "-")
    d.metric("Cost reduction", f"{pct:.0f}%")
    bar = go.Figure(go.Bar(x=["Without prediction (run to failure)", "With prediction (planned maintenance)"],
                           y=[cost_without, cost_with], marker_color=["#ef476f", "#06d6a0"],
                           text=[f"{cost_without:,.0f}", f"{cost_with:,.0f}"], textposition="outside"))
    bar.update_layout(height=380, yaxis_title="Total cost", margin=dict(t=20))
    st.plotly_chart(bar, key="cost_bar")
    st.caption(f"Based on {n_fleet} unseen simulated machines and the sidebar cost assumptions. "
               f"Missed failures: {missed}. Premature alerts: {false_alarms}. Simulation results, not real factory data.")

# ----- Live hardware tab --------------------------------------------------------------
elif view == "Live hardware":
    st.subheader("Live hardware: ESP32 + MPU6050 + INA219 + DS18B20")
    live_path = BASE / hw_stream.LIVE_NAME
    bundle = load_hw_bundle()
    stream = hw_stream.stream_for(live_path, BASE / hw_stream.MODEL_NAME)
    running = stream.alive
    source_now = stream.info.get("source")

    # ---- Stream mode control (top of the tab, as on stage) --------------------
    with st.container(border=True):
        mcol, bcol = st.columns([1.5, 2])
        with mcol:
            mode = st.segmented_control(
                "Stream mode", ["Simulated live stream", "Serial / hardware port"],
                key="hw_mode", selection_mode="single", default="Simulated live stream")
            mode = mode or "Simulated live stream"
        with bcol:
            if running and source_now == "sim":
                st.markdown(
                    "<div style='display:inline-block;background:#ffe8cc;color:#8a3b00;border-radius:999px;"
                    "padding:6px 14px;font-weight:700;font-size:13px;letter-spacing:.02em'>"
                    "● SIMULATED STREAM ACTIVE · telemetry generated, inference real</div>",
                    unsafe_allow_html=True)
            elif running:
                st.markdown(
                    "<div style='display:inline-block;background:#d8f3dc;color:#1b4332;border-radius:999px;"
                    "padding:6px 14px;font-weight:700;font-size:13px;letter-spacing:.02em'>"
                    "● HARDWARE STREAM ACTIVE · live port</div>",
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    "<div style='display:inline-block;background:#eceff1;color:#455a64;border-radius:999px;"
                    "padding:6px 14px;font-weight:700;font-size:13px;letter-spacing:.02em'>"
                    "○ STREAM IDLE</div>", unsafe_allow_html=True)

        if mode == "Simulated live stream":
            c1, c2, c3, c4 = st.columns([2.1, 1.7, 1.1, 1.1])
            scenario_keys = list(HW_SCENARIOS)
            scenario = c1.selectbox(
                "Scenario preset", scenario_keys, format_func=HW_SCENARIOS.get,
                index=scenario_keys.index(s.get("hw_scenario_last", "normal")),
                key="hw_scenario", disabled=running)
            s.hw_scenario_last = scenario
            rate = c2.slider("Packets per second (time compression)", 2.0, 12.0, 6.0, 1.0,
                             key="hw_rate", disabled=running)
            c2.caption(f"A healthy → critical run takes about {hw_stream.PACKETS_PER_RUN / rate:.0f} s.")
            start_click = c3.button("⏸ Pause" if running else "▶ Start stream",
                                    key="hw_start", use_container_width=True)
            reset_click = c4.button("⟲ Reset buffer", key="hw_reset", use_container_width=True)
            if start_click:
                if running:
                    stream.stop()
                else:
                    stream.start("sim", scenario=scenario, rate=rate)
                st.rerun()
            if reset_click:
                stream.reset()
                st.rerun()
        else:
            c1, c2, c3, c4 = st.columns([2.1, 1.7, 1.1, 1.1])
            port = c1.text_input("Serial port", value="/dev/ttyUSB0", key="hw_port")
            baud = c2.selectbox("Baud rate", [115200, 9600], index=0, key="hw_baud")
            start_click = c3.button("⏸ Pause" if running else "▶ Start reading",
                                    key="hw_start_serial", use_container_width=True)
            reset_click = c4.button("⟲ Reset buffer", key="hw_reset_serial", use_container_width=True)
            c2.caption("Same reader as `python hw_tools.py live --port …`.")
            if start_click:
                if running:
                    stream.stop()
                else:
                    stream.start("serial", port=port, baud=int(baud))
                st.rerun()
            if reset_click:
                stream.reset()
                st.rerun()

    if stream.error:
        st.error(stream.error)

    hw = hw_stream.read_live(live_path, tail=240)
    if hw is None or hw.empty:
        if running:
            st.info("Starting stream — waiting for the first packets...")
        else:
            st.info("No telemetry yet. Pick a preset above and press **Start stream** — no ESP32 needed. "
                    "For a real rig: plug it in, choose **Serial / hardware port**, or run "
                    "`python hw_tools.py live --port COM3` and tick *Auto-refresh the hardware tab* in the sidebar.")
    else:
        hw = hw.assign(vib_rms=np.sqrt(hw["rms_x"] ** 2 + hw["rms_y"] ** 2 + hw["rms_z"] ** 2))
        last = hw.iloc[-1]
        age = time.time() - float(last["time"])
        fresh = age < 6
        state = str(last["state"])
        anomalous = float(last["anomaly"]) < -0.05
        if running and not fresh and not stream.error:
            st.warning("The stream has not written a packet for a few seconds.")
        elif not running and age > 6:
            st.caption(f"Stream paused — showing the last {len(hw)} packets (buffer kept for the stage).")
        if state == "healthy" and not anomalous:
            st.success("✅ Normal operation — every sensor is inside its normal operating band.")
        elif state == "healthy":
            st.warning("⚠️ Vibration signature is drifting outside the healthy envelope. Watch the trend.")
        else:
            st.error(f"⚠️ Detected: **{state}**. {HW_ACTIONS.get(state, '')}")

        k = st.columns(6)
        k[0].metric("Vibration RMS", f"{last['vib_rms']:.3f} g")
        k[1].metric("Crest factor", f"{last['crest']:.2f}")
        k[2].metric("Motor current", f"{last['current_a']:.2f} A")
        k[3].metric("Temperature", f"{last['temp_c']:.1f} °C")
        k[4].metric("48 h failure risk", f"{float(last['risk48']) * 100:.0f}%")
        rul = float(last["rul_h"])
        k[5].metric("Predicted RUL", f"{rul:.0f} h" if rul < hw_stream.SIM_HOURS - 2
                    else f"{hw_stream.SIM_HOURS:.0f}+ h")

        # ---- Live charts against normal operating bounds ----------------------
        view_df = hw.tail(120).reset_index(drop=True)
        b = bundle["bounds"]
        series = [("vib_rms", "Vibration RMS (g)", b["vib_rms"], "#2e86ab"),
                  ("current_a", "Motor current (A)", b["current_a"], "#f6a721"),
                  ("temp_c", "Temperature (°C)", b["temp_c"], "#e4572e")]
        figh = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.10,
                             subplot_titles=[f"{name} · normal < {bound:g}" for _, name, bound, _ in series])
        for row, (col, _name, bound, color) in enumerate(series, start=1):
            figh.add_trace(go.Scatter(y=view_df[col], mode="lines", showlegend=False,
                                      line=dict(color=color, width=2)), row=row, col=1)
            figh.add_hrect(y0=0, y1=bound, fillcolor="#2e86ab", opacity=0.07, line_width=0,
                           row=row, col=1)
            figh.add_hline(y=bound, line_dash="dot", line_color="#8a8a8a", row=row, col=1)
        figh.update_layout(height=430, margin=dict(l=10, r=10, t=36, b=10))
        figh.update_xaxes(title_text="packets (newest at the right)", row=3, col=1)
        st.plotly_chart(figh, key="hw_chart", config=dict(displayModeBar=False))

        # ---- Live model output ------------------------------------------------
        m1, m2, m3 = st.columns([1, 1.15, 1.55])
        with m1:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=float(last["risk48"]) * 100,
                number={"suffix": "%", "valueformat": ".0f"},
                title={"text": f"Failure risk, next {hw_stream.RISK_HORIZON_H:.0f} h"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#222"},
                       "steps": [{"range": [0, 30], "color": "#8fd694"},
                                 {"range": [30, 60], "color": "#ffd166"},
                                 {"range": [60, 100], "color": "#ef476f"}]}))
            gauge.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(gauge, key="hw_risk_gauge", config=dict(displayModeBar=False))
        with m2:
            st.metric("Top fault diagnosis", state.title(), f"{float(last['confidence']) * 100:.0f}% confidence",
                      delta_color="off")
            st.metric("Predicted remaining life", f"{rul:.0f} h" if rul < hw_stream.SIM_HOURS - 2
                      else f"{hw_stream.SIM_HOURS:.0f}+ h")
            st.caption(f"Anomaly score {float(last['anomaly']):+.3f} — below 0 means the behaviour is unlike "
                       f"anything seen when healthy.")
            if state != "healthy":
                st.caption(HW_ACTIONS.get(state, ""))
        with m3:
            st.markdown("**What is driving the risk (SHAP, live)**")
            explainer = get_hw_explainer()
            if explainer is None:
                st.caption("Install the `shap` package to enable explanations.")
            else:
                window = view_df.tail(hw_stream.ROLL)[hw_stream.FEATS].astype(float)
                X_row = hw_stream.feature_row(window, bundle["cols"])
                sv = shap_pos(explainer.shap_values(X_row))[0]
                vals = pd.Series(sv, index=bundle["cols"])
                top = vals.reindex(vals.abs().sort_values(ascending=False).index)[:5][::-1]
                figsh = go.Figure(go.Bar(
                    x=top.values, y=[hw_pretty(f) for f in top.index], orientation="h",
                    marker_color=["#ef476f" if v > 0 else "#06d6a0" for v in top.values]))
                figsh.update_layout(height=210, margin=dict(l=10, r=10, t=10, b=10),
                                    xaxis_title="pushes risk up (red) / down (green)")
                st.plotly_chart(figsh, key="hw_shap", config=dict(displayModeBar=False))

        st.caption("**Simulated live stream** generates realistic sensor packets (noise, drift and a "
                   "scenario ramp) because no ESP32 is attached. Everything downstream is real: the same "
                   "feature window, the trained diagnosis, anomaly, remaining-life and 48 h risk models run on "
                   "every packet — switch to **Serial / hardware port** and the identical code runs on the rig.")

# ----------------------------------------------------------------------------
# Keep ticking
# ----------------------------------------------------------------------------
# st.rerun() aborts a run instead of finishing it, and an aborted run never tells the
# browser to drop elements the new view no longer has. While the loop is ticking, that
# left the previous view's tail on screen (a stray metric or the last section of Model
# lab under Cost impact). Letting the first run after a view change finish clears it.
switched_view = s.get("_view_seen") != view
s._view_seen = view

tick_interval = None
if s.running:
    tick_interval = speed
elif view == "Live hardware" and hw_stream.any_stream_alive():
    tick_interval = 0.25      # live tab: refresh while a stream is writing packets
elif hw_refresh:
    tick_interval = 1.0

if switched_view:
    # Let this first run after a view switch finish so old-view leftovers clear;
    # if a loop is active, schedule a one-shot fragment tick to resume it.
    if tick_interval is not None:
        s._defer_tick = True

        @st.fragment(run_every=tick_interval)
        def _resume_tick():
            if s.pop("_defer_tick", False):
                return
            st.rerun()

        _resume_tick()
elif tick_interval is not None:
    time.sleep(tick_interval)
    st.rerun()
