# Predictive Maintenance Control Room (`acc-project`)

A predictive maintenance simulation, explainable AI dashboard, and ESP32 hardware rig built for the ACC Carnival Project Exhibition. It simulates multi-sensor machine telemetry across three failure modes (`bearing`, `overheat`, `electrical`), trains models for **failure prediction (48 h)**, **Remaining Useful Life (RUL)**, and **fault diagnosis**, and supports live streaming from an ESP32 sensor rig or built-in scenario simulator.

![Predictive Maintenance Control Room](assets/landpage.png)

## Dashboard Overview (`app.py`)

The Streamlit control room has five views:

1. **Fleet** — 8-machine live grid with health status (`HEALTHY`, `WARNING`, `CRITICAL`, `BROKEN`), fault injection, technician dispatch, maintenance priority table, and a **Maintenance work orders** audit log with CSV export.
2. **Machine detail** — Per-machine 4-sensor time series, 48 h failure-risk gauge, RUL prediction vs. simulation truth, fault diagnosis confidence, and live SHAP feature explanations.
3. **Model lab** — Held-out model comparison (Logistic Regression, Random Forest, Gradient Boosting), RUL scatter plot, fault diagnosis confusion matrix, SHAP summary, NASA C-MAPSS FD001 validation, and hardware-pipeline confusion matrix (trained on synthetic sessions until real rig recordings are collected).
4. **Cost impact** — Fleet-level cost comparison (run-to-failure vs. predictive maintenance) using configurable sidebar cost assumptions.
5. **Live hardware** — Unified real-time pipeline (`hw_stream.py`) supporting both a **Simulated live stream** (normal, bearing wear, overheat drift, electrical load spike, loose mounting) and a **Serial / hardware port** for the ESP32 rig, with live 48 h risk, diagnosis, RUL, anomaly score, and SHAP drivers.

## Project Structure

```
.
├── app.py                     # v2 Streamlit Control Room dashboard (5 views)
├── train.py                   # v2 model training, comparison, SHAP & plots
├── simulate.py                # Synthetic sensor data generator & feature engineering
├── hw_stream.py               # Shared live-telemetry pipeline (simulator + serial + 4 models)
├── hw_tools.py                # CLI for ESP32 data collection, training & live streaming
├── esp32_sensor_node.ino      # Arduino/ESP32 firmware (MPU6050 + INA219 + DS18B20)
├── cmapss_validate.py         # Validation on NASA C-MAPSS FD001 dataset
├── model.joblib               # Pre-trained failure alert classifier (48 h horizon)
├── model_rul.joblib           # Pre-trained RUL regressor
├── model_diag.joblib          # Pre-trained fault diagnosis classifier
├── hw_model.joblib            # Pre-trained 4-model hardware bundle (diagnosis/anomaly/risk48/rul)
├── metrics.json               # Held-out evaluation metrics for Model Lab tab
├── model_comparison.csv       # Model comparison summary table
├── plots/                     # v2 evaluation, SHAP, hardware & C-MAPSS plots
├── app_v1.py                  # v1 single-machine dashboard (fallback)
├── train_v1.py                # v1 training script (fallback)
├── assets/                    # Landing page screenshot & v1 plots
├── scripts/
│   └── plot_degradation.py    # Generates sample sensor degradation plot
├── docs/
│   ├── PLAN.md                # Project plan & exhibition guide
│   └── ARCHITECTURE.md        # System, ML, and ESP32 hardware architecture
├── requirements.txt           # Python dependencies
├── index.html                 # Static placeholder page
├── vercel.json                # Vercel configuration
└── LICENSE                    # MIT License
```

## Data Honesty

The fleet view and the simulated live stream use generated telemetry; model inference runs on every packet. Real-rig numbers appear only after collecting and training on real ESP32 recordings (`python hw_tools.py collect` followed by `python hw_tools.py train`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Run the v2 dashboard

```bash
streamlit run app.py
```

*(Fallback v1 single-machine dashboard: `streamlit run app_v1.py`)*

### Retrain all v2 models (optional)

```bash
python train.py
```

Generates `model.joblib`, `model_rul.joblib`, `model_diag.joblib`, `metrics.json`, `model_comparison.csv`, and plots in `plots/`.

### Live ESP32 hardware pipeline (optional)

You can start either the **Simulated live stream** or **Serial / hardware port** directly from the **Live hardware** tab in `app.py`, or run from the CLI (`--port fake` tests without hardware):

```bash
python hw_tools.py collect --port COM3 --label healthy --session 1 --minutes 3
python hw_tools.py train
python hw_tools.py live --port COM3
python hw_tools.py live --port fake --scenario bearing --speed 6
```

### NASA C-MAPSS validation (optional)

Place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `cmapss/` and run:

```bash
python cmapss_validate.py
```

Generates `cmapss_results.json` and `plots/cmapss_rul.png`, which are displayed automatically in the **Model lab** tab.
