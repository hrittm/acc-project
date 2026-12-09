"""
Validate the SAME pipeline (rolling features + Random Forest) on NASA C-MAPSS FD001 (real-style
turbofan run-to-failure data).

1. Download CMAPSSData.zip from the NASA Prognostics Data Repository
   (search: "NASA PCoE C-MAPSS turbofan engine degradation dataset").
2. Put train_FD001.txt, test_FD001.txt and RUL_FD001.txt in a folder called cmapss/
3. Run:  python cmapss_validate.py            (or --dir path/to/folder)
Creates: cmapss_results.json, plots/cmapss_rul.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="cmapss")
args = ap.parse_args()
D = Path(args.dir)

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
USE = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
CAP, HORIZON, W = 125, 30, 10


def load(name):
    return pd.read_csv(D / name, sep=r"\s+", header=None, names=COLS)


def features(df):
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")
    out = [df[USE]]
    for s in USE:
        out.append(g[s].transform(lambda x: x.rolling(W, min_periods=1).mean()).rename(f"{s}_mean"))
        out.append(g[s].transform(lambda x: x.rolling(W, min_periods=1).std().fillna(0)).rename(f"{s}_std"))
        out.append((g[s].transform(lambda x: x.diff(W).fillna(0)) / W).rename(f"{s}_slope"))
    return df, pd.concat(out, axis=1)


train = load("train_FD001.txt")
train["rul"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
train, Xall = features(train)
y_rul = train["rul"].clip(upper=CAP)

tr, va = next(GroupShuffleSplit(test_size=0.2, random_state=0).split(Xall, groups=train["unit"]))
reg = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, random_state=0, n_jobs=-1)
reg.fit(Xall.iloc[tr], y_rul.iloc[tr])
pv = reg.predict(Xall.iloc[va])
res = {
    "engines_train": int(train["unit"].nunique()),
    "val_rmse": float(np.sqrt(mean_squared_error(y_rul.iloc[va], pv))),
    "val_mae": float(mean_absolute_error(y_rul.iloc[va], pv)),
    "baseline_rmse_predict_mean": float(np.sqrt(mean_squared_error(y_rul.iloc[va], np.full(len(va), y_rul.iloc[tr].mean())))),
}

clf = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, class_weight="balanced",
                             random_state=0, n_jobs=-1)
clf.fit(Xall.iloc[tr], (train["rul"].iloc[tr] <= HORIZON).astype(int))
yv = (train["rul"].iloc[va] <= HORIZON).astype(int)
pc = clf.predict(Xall.iloc[va])
res["val_precision_fail30"] = float(precision_score(yv, pc))
res["val_recall_fail30"] = float(recall_score(yv, pc))

# Official test set: one RUL value per engine, measured at the engine's last recorded cycle
if (D / "test_FD001.txt").exists() and (D / "RUL_FD001.txt").exists():
    test = load("test_FD001.txt")
    test, Xt = features(test)
    last = test.groupby("unit").tail(1).index
    true = pd.read_csv(D / "RUL_FD001.txt", header=None)[0].values
    pt = reg.predict(Xt.loc[last])
    res["test_rmse_official"] = float(np.sqrt(mean_squared_error(true, pt)))
    res["test_mae_official"] = float(mean_absolute_error(true, pt))
    res["test_engines"] = int(len(true))
    pcl = clf.predict(Xt.loc[last])
    res["test_precision_fail30"] = float(precision_score(true <= HORIZON, pcl, zero_division=0))
    res["test_recall_fail30"] = float(recall_score(true <= HORIZON, pcl, zero_division=0))
    plt.figure(figsize=(5, 5))
    plt.scatter(true, pt, s=18)
    m = max(true.max(), pt.max())
    plt.plot([0, m], [0, m], "r--")
    plt.xlabel("True RUL (cycles)"); plt.ylabel("Predicted RUL (cycles)")
    plt.title(f"NASA C-MAPSS FD001 test engines (RMSE {res['test_rmse_official']:.1f})")
    Path("plots").mkdir(exist_ok=True)
    plt.tight_layout(); plt.savefig("plots/cmapss_rul.png", dpi=200); plt.close()

json.dump(res, open("cmapss_results.json", "w"), indent=2)
print(json.dumps(res, indent=2))
