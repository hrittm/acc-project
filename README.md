# Predictive Maintenance Control Room (`acc-project`)

A predictive maintenance simulation, explainable AI dashboard, and ESP32 hardware rig built for the ACC Carnival Project Exhibition. It simulates multi-sensor machine telemetry across three failure modes (`bearing`, `overheat`, `electrical`), trains models for **failure prediction (48 h)**, **Remaining Useful Life (RUL)**, and **fault diagnosis**, and supports live streaming from an ESP32 sensor rig.

## Project Structure

```
.
├── app.py                     # v2 Streamlit Control Room dashboard
├── train.py                   # v2 model training, comparison, SHAP & plots
├── simulate.py                # Synthetic sensor data generator & feature engineering
├── hw_tools.py                # ESP32 hardware data collection, training & live inference
├── esp32_sensor_node.ino      # Arduino/ESP32 firmware (MPU6050 + INA219 + DS18B20)
├── cmapss_validate.py         # Optional validation on NASA C-MAPSS FD001 dataset
├── model.joblib               # Pre-trained failure alert classifier (48 h horizon)
├── model_rul.joblib           # Pre-trained RUL regressor
├── model_diag.joblib          # Pre-trained fault diagnosis classifier
├── metrics.json               # Held-out evaluation metrics for Model Lab tab
├── model_comparison.csv       # Model comparison summary table
├── plots/                     # v2 evaluation & SHAP plots
├── app_v1.py                  # v1 single-machine dashboard (fallback)
├── train_v1.py                # v1 training script (fallback)
├── assets/                    # v1 plots
├── scripts/
│   └── plot_degradation.py    # Generates sample sensor degradation plot
├── docs/
│   └── PLAN.md                # Project build plan
├── requirements.txt           # Python dependencies
├── index.html                 # Static placeholder page
├── vercel.json                # Vercel configuration
└── LICENSE                    # MIT License
```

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

Use `--port fake` to test without physical hardware, or your serial port (e.g., `COM3` or `/dev/ttyUSB0`):

```bash
python hw_tools.py collect --port COM3 --label healthy --session 1 --minutes 3
python hw_tools.py train
python hw_tools.py live --port COM3
```

### NASA C-MAPSS validation (optional)

Place `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` in `cmapss/` and run:

```bash
python cmapss_validate.py
```
