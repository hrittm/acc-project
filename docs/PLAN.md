# Predictive Maintenance Simulation: 2-Night Build Plan

ACC Carnival Project Exhibition. A fast, winning-focused plan to build, demo and pitch in 1-2 nights.

## The One-Line Pitch

"Factories lose money when machines break without warning. We simulate sensor data from a fleet of machines, train a model to predict failures early, and show how much downtime it saves."

## Scope: What to Build and What to Cut

**Must have (the winning core):**

- A sensor data simulator with 3 failure modes
- Feature engineering plus one Random Forest model (failure in next N hours: yes/no)
- A Streamlit dashboard with a live sensor chart, health indicator, and an **Inject Fault** button
- A with-prediction vs without-prediction cost comparison

**Cut for now (mention as future work):**

- RUL regression, deep learning, real hardware, multiple model comparisons

If you finish early on night 2, add RUL regression as a bonus.

## Night 1: Data and Model (about 4-5 hours)

### Hour 1: Set up

```
pip install numpy pandas scikit-learn streamlit plotly joblib
```

Create a folder with three files: `simulate.py`, `train.py`, `app.py`.

### Hours 1-2: `simulate.py` (the data simulator)

Each machine runs until failure. Readings are taken every hour. Healthy values sit near a baseline plus noise. After a random degradation start, values drift according to the failure mode.

```python
import numpy as np
import pandas as pd

MODES = ["bearing", "overheat", "electrical"]

def simulate_machine(machine_id, rng):
    life = int(rng.integers(300, 700))          # hours until failure
    onset = int(life * rng.uniform(0.6, 0.85))  # degradation starts here
    mode = rng.choice(MODES)
    rows = []
    for t in range(life):
        temp = 60 + rng.normal(0, 1.5)
        vib = 2.0 + rng.normal(0, 0.2)
        cur = 10 + rng.normal(0, 0.4)
        pres = 5 + rng.normal(0, 0.1)
        if t > onset:
            p = (t - onset) / (life - onset)    # 0 to 1 progress to failure
            if mode == "bearing":
                vib += 6 * p**2 + rng.normal(0, 0.3 * p)
                temp += 8 * p
            elif mode == "overheat":
                temp += 30 * p
                pres += 1.5 * p
            else:
                cur += rng.normal(0, 2.5 * p) + 3 * p
                vib += 1.0 * p
        rows.append((machine_id, t, temp, vib, cur, pres, life - t, mode))
    return rows

def build_dataset(n_machines=150, seed=42):
    rng = np.random.default_rng(seed)
    all_rows = []
    for m in range(n_machines):
        all_rows += simulate_machine(m, rng)
    return pd.DataFrame(all_rows, columns=[
        "machine", "hour", "temp", "vib", "current", "pressure", "rul", "mode"])
```

Optional realism (5 minutes each): randomly drop 2% of readings, and make 10% of machines fail abruptly with almost no drift.

### Hours 2-3: Feature engineering

Rolling statistics over the last 12 readings per machine capture trends that raw values miss.

```python
SENSORS = ["temp", "vib", "current", "pressure"]

def add_features(df, w=12):
    df = df.sort_values(["machine", "hour"]).copy()
    g = df.groupby("machine")
    for s in SENSORS:
        df[f"{s}_mean"] = g[s].transform(lambda x: x.rolling(w, min_periods=1).mean())
        df[f"{s}_std"] = g[s].transform(lambda x: x.rolling(w, min_periods=1).std().fillna(0))
        df[f"{s}_slope"] = g[s].transform(lambda x: x.diff(w).fillna(0) / w)
    return df

FEATURES = [c for s in SENSORS for c in (f"{s}_mean", f"{s}_std", f"{s}_slope")]
```

### Hours 3-4: `train.py` (the model)

Target: will the machine fail within the next 48 hours? **Split by machine, not by row.** This avoids data leakage and is the detail ML-savvy judges look for.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix
import joblib

df = add_features(build_dataset())
df["fail_soon"] = (df["rul"] <= 48).astype(int)

split = GroupShuffleSplit(test_size=0.25, random_state=0)
tr, te = next(split.split(df, groups=df["machine"]))
X_tr, y_tr = df.iloc[tr][FEATURES], df.iloc[tr]["fail_soon"]
X_te, y_te = df.iloc[te][FEATURES], df.iloc[te]["fail_soon"]

model = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                               random_state=0, n_jobs=-1)
model.fit(X_tr, y_tr)
pred = model.predict(X_te)
print(classification_report(y_te, pred))
print(confusion_matrix(y_te, pred))
joblib.dump(model, "model.joblib")
```

Save three things for the poster: the confusion matrix, precision and recall, and the feature importance chart (`model.feature_importances_`).

**Night 1 checkpoint:** you have a trained model and recall above roughly 85-90% on the failing class. If recall is low, increase the degradation drift strength in the simulator or widen the rolling window. Don't spend more than 30 minutes tuning.

## Night 2: Dashboard and Pitch (about 4-5 hours)

### Hours 1-3: `app.py` (Streamlit dashboard)

Simulate a live machine by stepping through one hour per refresh. Core elements:

1. **Machine selector** and a **Start / Pause** control
2. **Live line chart** of the four sensors (Plotly)
3. **Health gauge:** use the model's failure probability. Green below 0.3, yellow 0.3-0.7, red above 0.7
4. **Inject Fault button:** switch the running machine to a chosen failure mode immediately, so visitors watch the gauge turn red
5. **Alert banner:** "Maintenance recommended within 48 hours" when probability crosses the threshold

Structure sketch:

```python
import streamlit as st, time, joblib, plotly.graph_objects as go

model = joblib.load("model.joblib")
if "state" not in st.session_state:
    st.session_state.state = {"hour": 0, "fault": None, "history": []}

fault = st.selectbox("Failure mode", ["bearing", "overheat", "electrical"])
if st.button("Inject Fault"):
    st.session_state.state["fault"] = fault
    st.session_state.state["fault_start"] = st.session_state.state["hour"]

# 1. generate the next reading (baseline + drift if fault is active)
# 2. append to history, compute rolling features
# 3. prob = model.predict_proba(features)[0][1]
# 4. draw chart, gauge, alert
# 5. time.sleep(0.5); st.rerun()
```

Tip: ask me to write the full `app.py` and I will give you a complete working file, so you don't lose time debugging layout.

### Hour 3-4: Cost comparison panel

A simple, honest calculation that sells the value:

| Assumption | Value |
| --- | --- |
| Unplanned breakdown cost | 10,000 per event (downtime plus emergency repair) |
| Planned maintenance cost | 2,000 per event |
| Model recall | from your results |
| False alarm cost | 500 per false alarm |

Compute total cost over the 150 simulated machines in both scenarios and show the saving as a percentage. Label it clearly as "based on simulation assumptions".

### Hour 4-5: Poster and pitch

**Poster (one page):**

- Title and one-line pitch
- Architecture diagram: Sensors → Feature extraction → Random Forest → Alert → Maintenance
- Sample sensor chart showing the degradation curve
- Confusion matrix and feature importance chart
- Cost savings number
- Limitations and future work (a short list)

## The 30-Second Pitch Script

1. **Hook (5 sec):** "What if a machine could tell you it's about to break, two days before it does?"
2. **Problem (5 sec):** "Unplanned breakdowns cost factories millions in downtime."
3. **Demo (15 sec):** "This is a simulated machine. Press Inject Fault and watch the model detect the problem before failure."
4. **Impact (5 sec):** "In our simulation, this cut maintenance costs by X%."

## Q&A Cheat Sheet

| Likely question | Strong answer |
| --- | --- |
| Is the data real? | No, it's simulated using physical failure patterns. Real deployment needs real sensor logs, and the same pipeline would apply. |
| Why Random Forest? | Handles nonlinear sensor relationships, needs little tuning, and gives feature importance for explainability. |
| How did you avoid data leakage? | We split train and test by machine, not by row, so the model never sees test machines during training. |
| Why recall over accuracy? | Failures are rare, so accuracy is misleading. Missing a failure is far more costly than a false alarm. |
| What would you improve? | Real data, LSTM or survival models for RUL, per-machine calibration, and alert threshold tuning based on actual costs. |
| What if the model is wrong? | Alert thresholds are adjustable. We trade false alarms against missed failures based on cost. |

## Time-Saving Rules

- Don't tune the model beyond 30 minutes. The demo matters more than 2% extra accuracy.
- Get the dashboard working with the Inject Fault button before polishing anything.
- Record a screen capture of a perfect demo run as a backup in case the laptop or Wi-Fi misbehaves.
- Rehearse the pitch out loud at least 3 times.
- Pre-train and save the model so the app starts instantly at the exhibition.

## Final Checklist

- [ ] Simulator generates 150 machines with 3 failure modes
- [ ] Model trained with machine-wise split, recall reported
- [ ] Dashboard runs live with Inject Fault button
- [ ] Cost comparison panel with stated assumptions
- [ ] Poster printed or on-screen with architecture and results
- [ ] Backup demo video recorded
- [ ] Pitch and Q&A rehearsed

## Next Step

Start with `simulate.py` tonight. If you want, I can write the complete `app.py` dashboard and the cost calculator so you only need to run and polish it.
