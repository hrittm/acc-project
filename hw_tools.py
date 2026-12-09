"""
Hardware tools for the ESP32 rig.

  python hw_tools.py collect --port COM3 --label healthy --session 1 --minutes 3
  python hw_tools.py train
  python hw_tools.py live --port COM3          (feeds the dashboard's "Live hardware" tab)

Labels: healthy, unbalance, overload, loose.  Port examples: COM3 (Windows), /dev/ttyUSB0 (Linux),
/dev/cu.usbserial-xxxx (Mac).  Use --port fake to test everything without hardware.
"""
import argparse
import csv
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FEATS = ["rms_x", "rms_y", "rms_z", "peak", "crest", "current_a", "temp_c"]
ROLL = 5
DATA_DIR = Path("hw_data")
RAW = DATA_DIR / "raw.csv"
MODEL = Path("hw_model.joblib")
LIVE = Path("hw_live.csv")
LABELS = ["healthy", "unbalance", "overload", "loose"]


# ------------------------------------------------------------------ input
def parse(line):
    p = line.strip().split(",")
    if len(p) != 8 or p[0] != "DATA":
        return None
    try:
        return [float(v) for v in p[1:]]
    except ValueError:
        return None


def fake_stream(label, fast):
    """Synthetic rig data so you can test the pipeline before the hardware arrives."""
    rng = np.random.default_rng()
    temp = 28.0
    while True:
        if label == "healthy":
            rms, cur, crest = 0.05, 0.30, 3.5
        elif label == "unbalance":
            rms, cur, crest = 0.20, 0.32, 3.8
        elif label == "overload":
            rms, cur, crest = 0.07, 0.60, 3.5
        else:  # loose
            rms, cur, crest = 0.12, 0.31, 7.0
        temp += 0.01 + (0.03 if label == "overload" else 0)
        r = rms * rng.uniform(0.85, 1.15)
        rx, ry, rz = r * 0.6, r * 0.5, r * 0.4
        peak = r * crest * rng.uniform(0.9, 1.1)
        yield [rx, ry, rz, peak, crest * rng.uniform(0.9, 1.1), cur * rng.uniform(0.95, 1.05), temp]
        if not fast:
            time.sleep(0.5)


def stream(port, baud=115200, label="healthy", fast=False):
    if port == "fake":
        yield from fake_stream(label, fast)
        return
    import serial  # pip install pyserial
    with serial.Serial(port, baud, timeout=2) as ser:
        while True:
            v = parse(ser.readline().decode(errors="ignore"))
            if v:
                yield v


# ------------------------------------------------------------------ features
def featurize(window_df):
    """window_df: last <=ROLL raw rows. Returns one row of features (same as training)."""
    last = window_df[FEATS].iloc[-1]
    mean = window_df[FEATS].mean().add_suffix("_mean")
    std = window_df[FEATS].std().fillna(0).add_suffix("_std")
    return pd.concat([last, mean, std]).to_frame().T


def add_roll(df):
    df = df.copy()
    g = df.groupby("group")
    for f in FEATS:
        df[f + "_mean"] = g[f].transform(lambda x: x.rolling(ROLL, min_periods=1).mean())
        df[f + "_std"] = g[f].transform(lambda x: x.rolling(ROLL, min_periods=1).std().fillna(0))
    return df


def feature_cols():
    return FEATS + [f + "_mean" for f in FEATS] + [f + "_std" for f in FEATS]


# ------------------------------------------------------------------ commands
def cmd_collect(a):
    DATA_DIR.mkdir(exist_ok=True)
    new = not RAW.exists()
    n_target = int(a.minutes * 60 * 2)
    n = 0
    with open(RAW, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["group", "label"] + FEATS)
        for v in stream(a.port, label=a.label, fast=a.fast):
            w.writerow([f"{a.label}_{a.session}", a.label] + v)
            f.flush()
            n += 1
            if n % 20 == 0:
                print(f"{a.label} session {a.session}: {n}/{n_target} rows")
            if n >= n_target:
                break
    print("Saved to", RAW)


def cmd_train(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.metrics import ConfusionMatrixDisplay, classification_report
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    raw = pd.read_csv(RAW)
    df = add_roll(raw)
    cols = feature_cols()
    X, y, groups = df[cols], df["label"], df["group"]
    print("Rows per label:\n", y.value_counts().to_string())
    n_splits = min(5, groups.nunique())
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=0, n_jobs=-1)
    # GroupKFold: whole recording sessions are held out, so the test is honest
    pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(n_splits=n_splits))
    print(classification_report(y, pred))
    ConfusionMatrixDisplay.from_predictions(y, pred, cmap="Blues", normalize="true")
    plt.title("Hardware fault diagnosis (held-out sessions)")
    Path("plots").mkdir(exist_ok=True)
    plt.tight_layout(); plt.savefig("plots/hw_confusion.png", dpi=200); plt.close()

    clf.fit(X, y)
    iso = make_pipeline(StandardScaler(), IsolationForest(n_estimators=200, contamination=0.02, random_state=0))
    iso.fit(X[y == "healthy"])
    joblib.dump(dict(clf=clf, iso=iso, cols=cols), MODEL)
    print("Saved", MODEL)


def cmd_live(a):
    bundle = joblib.load(MODEL)
    clf, iso, cols = bundle["clf"], bundle["iso"], bundle["cols"]
    buf = deque(maxlen=ROLL)
    with open(LIVE, "w", newline="") as f:   # fresh file each run
        w = csv.writer(f)
        w.writerow(["time"] + FEATS + ["state", "confidence", "anomaly"])
        for v in stream(a.port, label=a.label, fast=a.fast):
            buf.append(v)
            X = featurize(pd.DataFrame(list(buf), columns=FEATS))[cols].astype(float)
            proba = clf.predict_proba(X)[0]
            k = int(np.argmax(proba))
            score = float(iso.decision_function(X)[0])
            w.writerow([time.time()] + v + [clf.classes_[k], round(float(proba[k]), 3), round(score, 4)])
            f.flush()
            print(f"{clf.classes_[k]:<10} conf={proba[k]:.2f} anomaly_score={score:+.3f}")
            if a.seconds and len(buf) and time.time() - START > a.seconds:
                break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "live"):
        p = sub.add_parser(name)
        p.add_argument("--port", default="COM3")
        p.add_argument("--label", default="healthy", help="(fake mode) or class being recorded")
        p.add_argument("--fast", action="store_true", help="fake mode only: no delays")
        if name == "collect":
            p.add_argument("--session", default="1")
            p.add_argument("--minutes", type=float, default=3)
        else:
            p.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = forever)")
    sub.add_parser("train")
    args = ap.parse_args()
    START = time.time()
    {"collect": cmd_collect, "train": cmd_train, "live": cmd_live}[args.cmd](args)
