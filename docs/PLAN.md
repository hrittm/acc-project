# Predictive Maintenance Control Room: Project Plan

ACC Carnival Project Exhibition — an end-to-end predictive maintenance simulation, explainable AI dashboard, and ESP32 hardware rig.

## Core Goal

> "Factories lose money when machines break without warning. We simulate and stream multi-sensor telemetry from machines, train models to predict failures early, diagnose the fault mode, and show how much downtime and cost predictive maintenance saves."

## Project Phases

### 1. Sensor Simulation & Feature Engineering (`simulate.py`)
- Simulate hourly readings (`temp`, `vib`, `current`, `pressure`) across three failure modes: `bearing`, `overheat`, and `electrical`.
- Compute rolling statistics over a 12-hour window (`mean`, `std`, `slope`) per machine to capture degradation trends.

### 2. Model Training & Validation (`train.py`, `cmapss_validate.py`)
- **Machine-wise split (`GroupShuffleSplit`):** train and evaluate by machine ID, never by row, to prevent data leakage.
- **Models trained:**
  - `model.joblib` — 48 h failure alert classifier (compared across Logistic Regression, Random Forest, and Gradient Boosting in `metrics.json`).
  - `model_rul.joblib` — Remaining Useful Life (RUL) regressor.
  - `model_diag.joblib` — Fault-mode classifier (`bearing`, `electrical`, `overheat`).
- **Explainability:** SHAP feature contributions (`shap.TreeExplainer`) saved to `plots/shap_summary.png` and computed live in the dashboard.
- **Real-data benchmark:** `cmapss_validate.py` validates the same rolling-feature + Random Forest approach on NASA C-MAPSS `FD001`.

### 3. Control Room Dashboard (`app.py`)
- **Fleet:** 8-machine live grid, fault injection, technician dispatch, priority queue, and work-order audit log with CSV export.
- **Machine detail:** 4-sensor live chart, 48 h failure-risk gauge, RUL prediction vs. truth, fault diagnosis, and live SHAP drivers.
- **Model lab:** Held-out metrics, model comparison, RUL scatter, confusion matrices, SHAP summary, and NASA C-MAPSS results.
- **Cost impact:** With-prediction vs. run-to-failure cost comparison based on configurable sidebar cost assumptions.
- **Live hardware:** Real-time inference over `hw_live.csv` from either the built-in scenario simulator or the ESP32 serial stream.

### 4. ESP32 Hardware Rig (`esp32_sensor_node.ino`, `hw_stream.py`, `hw_tools.py`)
- **Sensors:** MPU6050 (vibration RMS, peak, crest), INA219 (motor current), and DS18B20 (temperature) streaming at 115200 baud.
- **Shared pipeline (`hw_stream.py`):** 5-packet rolling features feeding a 4-model bundle (`hw_model.joblib`: diagnosis, IsolationForest anomaly score, 48 h failure risk, and RUL).

## Exhibition Pitch & Q&A

### 30-Second Pitch
1. **Hook:** "What if a machine could tell you it's about to break, two days before it does?"
2. **Problem:** "Unplanned breakdowns cost factories millions in downtime and emergency repairs."
3. **Demo:** "Here is a live fleet and an ESP32 sensor rig pipeline. Inject a fault—or start the live hardware stream (simulated or ESP32 serial)—and watch the models predict failure, diagnose the cause, and explain which sensor drove the alert."
4. **Impact:** "Catching faults early turns expensive unplanned breakdowns into scheduled maintenance."

### Likely Q&A

| Question | Answer |
| --- | --- |
| Is the data real? | The fleet simulation uses physical degradation patterns, we benchmark the same pipeline on NASA C-MAPSS turbofan data, and the Live Hardware tab runs the exact same pipeline on either simulated packets or real ESP32 serial packets (real-rig metrics appear only after collecting and training on real recordings). |
| Why Random Forest? | It handles nonlinear sensor relationships, needs minimal tuning, and supports fast exact SHAP explanations. |
| How did you prevent data leakage? | We split train and test by machine/session (`GroupShuffleSplit` / `GroupKFold`), never by individual rows. |
| Why prioritize recall over accuracy? | Failures are rare compared to normal operation, and missing a breakdown is far costlier than a false alarm. |
| What if the threshold is too sensitive? | The alert threshold and cost assumptions are adjustable live in the sidebar to trade false alarms against missed failures. |

## Exhibition Checklist

- [x] Multi-machine sensor simulator with 3 failure modes (`simulate.py`)
- [x] Machine-wise model training, RUL regression, fault diagnosis & SHAP (`train.py`)
- [x] Interactive 5-view Streamlit Control Room (`app.py`)
- [x] Cost comparison panel & work-order CSV export (`app.py`)
- [x] ESP32 firmware & unified live hardware pipeline (`esp32_sensor_node.ino`, `hw_stream.py`, `hw_tools.py`)
- [x] NASA C-MAPSS FD001 real-data validation (`cmapss_validate.py`)
- [ ] Poster / slides ready with architecture and results
- [ ] Backup demo recording captured
- [ ] Pitch and Q&A rehearsed
