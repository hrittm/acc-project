# System & Hardware Architecture

This document describes the implemented v2 system in `acc-project` across the fleet simulation, live hardware telemetry, ESP32 firmware, and NASA C-MAPSS validation.

## 1. Fleet Simulation & ML Pipeline (`simulate.py`, `train.py`, `app.py`)

- **Sensors simulated (hourly):** `temp`, `vib`, `current`, `pressure` across three fault modes (`bearing`, `overheat`, `electrical`).
- **Feature engineering (`add_features`, window `w=12`):** rolling mean, rolling standard deviation, and 12-hour slope for each sensor (`12` features total).
- **Models (`train.py`, split by machine via `GroupShuffleSplit` to prevent data leakage):**
  - `model.joblib` — Random Forest classifier for 48 h failure probability (`rul <= 48`), compared against Logistic Regression and Gradient Boosting (`metrics.json`, `model_comparison.csv`).
  - `model_rul.joblib` — Remaining Useful Life (RUL) regressor (capped at `150` h).
  - `model_diag.joblib` — Fault-mode classifier (`bearing`, `electrical`, `overheat`).
- **Explainability:** `shap.TreeExplainer` computes per-prediction feature contributions in **Machine detail** and **Maintenance work orders** (`Top sensor driver`).

## 2. Live Hardware & Telemetry Pipeline (`hw_stream.py`, `hw_tools.py`)

Both the built-in scenario simulator and the ESP32 serial reader feed the same 7-feature packet format:

```
[rms_x, rms_y, rms_z, peak, crest, current_a, temp_c]
```

- **Rolling window (`ROLL = 5`):** `hw_stream.featurize()` computes last value + window mean + window std (`21` features total).
- **4-model bundle (`hw_model.joblib`):**
  - `clf` — Random Forest diagnosis (`healthy`, `unbalance`, `overload`, `loose`), trained on real recordings when `hw_data/raw.csv` is present, or synthetic degradation sessions otherwise.
  - `iso` — `StandardScaler` + `IsolationForest` fitted on healthy packets only.
  - `risk` — Random Forest 48 h failure-risk classifier (`rul_h <= 48`).
  - `rul` — `HistGradientBoostingRegressor` predicting RUL in hours (`0`–`96` h).
- **Live output (`hw_live.csv`):** `run_stream()` writes timestamped packets and model outputs (`state`, `confidence`, `anomaly`, `risk48`, `rul_h`) for the **Live hardware** tab in `app.py`.

## 3. ESP32 Sensor Node (`esp32_sensor_node.ino`)

- **Sensors:**
  - `MPU6050` (I2C `0x68`) — 500 Hz, 256-sample vibration window (`rms_x`, `rms_y`, `rms_z`, `peak`, `crest` in `g`).
  - `INA219` (I2C `0x40`) — motor current (`current_a`).
  - `DS18B20` (OneWire on `GPIO4` with 4.7k pull-up to `3V3`) — temperature (`temp_c`).
- **Wiring:** `GPIO21` (`SDA`) and `GPIO22` (`SCL`) shared between `MPU6050` and `INA219`; `3V3` and common `GND` across ESP32, sensors, and 12 V motor supply.
- **Serial protocol (115200 baud, ~2 Hz):**
  ```
  DATA,rms_x,rms_y,rms_z,peak,crest,current_a,temp_c
  ```

## 4. Real-Data Validation (`cmapss_validate.py`)

Validates the same rolling-feature + Random Forest pipeline on NASA C-MAPSS `FD001` (`100` training engines, `100` official test engines) using 14 active sensors (`W = 10` cycles, `CAP = 125`, `HORIZON = 30`). Results are saved to `cmapss_results.json` and `plots/cmapss_rul.png` and surfaced in the **Model lab** tab.
