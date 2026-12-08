# Predictive Maintenance Dashboard (`acc-project`)

A predictive maintenance simulation and interactive Streamlit dashboard built for the ACC Carnival Project Exhibition. It simulates multi-sensor machine telemetry across three failure modes (`bearing`, `overheat`, `electrical`), trains a Random Forest classifier to predict failures within 48 hours, and demonstrates early-warning cost savings.

## Project Structure

```
.
├── app.py                     # Streamlit dashboard
├── simulate.py                # Synthetic sensor data generator & feature engineering
├── train.py                   # Model training, evaluation, and plot generation
├── model.joblib               # Pre-trained RandomForestClassifier
├── requirements.txt           # Python dependencies
├── assets/                    # Generated evaluation & sensor plots
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── sensor_degradation.png
├── scripts/
│   └── plot_degradation.py    # Generates sample sensor degradation plot
├── docs/
│   └── PLAN.md                # Project build plan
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

### Run the dashboard

```bash
streamlit run app.py
```

### Retrain the model (optional)

```bash
python train.py
```

This trains the classifier on simulated fleet data, saves `model.joblib`, and outputs `feature_importance.png` and `confusion_matrix.png` to `assets/`.

### Generate sample sensor plot (optional)

```bash
python scripts/plot_degradation.py
```
