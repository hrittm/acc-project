"""
Trains every model for the v2 dashboard.   Run:  python train.py
Creates: model.joblib (failure alert), model_rul.joblib (remaining useful life),
         model_diag.joblib (fault diagnosis), metrics.json, plots/*.png
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from simulate import FEATURES, add_features, build_dataset

HORIZON = 48      # "fails within 48 hours"
RUL_CAP = 150     # RUL is capped (standard practice, also used for NASA C-MAPSS)
DIAG_RUL = 60     # diagnosis model trained on the last 60 h before failure
PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)

df = add_features(build_dataset(150, 42))
df["fail_soon"] = (df["rul"] <= HORIZON).astype(int)
df["rul_cap"] = df["rul"].clip(upper=RUL_CAP)

# Split BY MACHINE so no machine appears in both train and test
tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=0).split(df, groups=df["machine"]))
train, test = df.iloc[tr], df.iloc[te]
Xtr, Xte = train[FEATURES], test[FEATURES]
metrics = {"horizon_h": HORIZON, "rul_cap_h": RUL_CAP}

# ---------------------------------------------------------------- 1. model comparison
candidates = {
    "Logistic Regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": RandomForestClassifier(n_estimators=120, min_samples_leaf=10, max_depth=18,
                                            class_weight="balanced", random_state=0, n_jobs=-1),
    "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
}
rows, fitted = [], {}
for name, mdl in candidates.items():
    t0 = time.time()
    mdl.fit(Xtr, train["fail_soon"])
    secs = time.time() - t0
    proba = mdl.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    y = test["fail_soon"]
    rows.append(dict(model=name, precision=precision_score(y, pred), recall=recall_score(y, pred),
                     f1=f1_score(y, pred), roc_auc=roc_auc_score(y, proba), train_seconds=secs))
    fitted[name] = mdl
comp = pd.DataFrame(rows).round(3)
print(comp.to_string(index=False))
comp.to_csv("model_comparison.csv", index=False)
metrics["comparison"] = comp.to_dict(orient="records")

ax = comp.set_index("model")[["precision", "recall", "f1", "roc_auc"]].plot(
    kind="bar", figsize=(8, 4), rot=0, ylim=(0, 1.05), title="Model comparison (held-out machines)")
ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(PLOTS / "model_comparison.png", dpi=200); plt.close()

fail_model = fitted["Random Forest"]     # deployed: fast, explainable with SHAP
joblib.dump(fail_model, "model.joblib", compress=3)

# ---------------------------------------------------------------- 2. RUL regression
rul_model = RandomForestRegressor(n_estimators=120, min_samples_leaf=10, max_depth=18,
                                  random_state=0, n_jobs=-1)
rul_model.fit(Xtr, train["rul_cap"])
pred_rul = rul_model.predict(Xte)
near = test["rul"].values <= RUL_CAP        # evaluate on the last 150 h before failure
metrics["rul"] = dict(
    mae_last150h=float(mean_absolute_error(test["rul_cap"][near], pred_rul[near])),
    rmse_last150h=float(np.sqrt(mean_squared_error(test["rul_cap"][near], pred_rul[near]))),
    mae_last48h=float(mean_absolute_error(test["rul"][test["rul"] <= 48], pred_rul[test["rul"].values <= 48])),
)
print("RUL:", metrics["rul"])
joblib.dump(rul_model, "model_rul.joblib", compress=3)

samp = np.random.default_rng(0).choice(np.where(near)[0], size=min(3000, near.sum()), replace=False)
plt.figure(figsize=(5, 5))
plt.scatter(test["rul_cap"].values[samp], pred_rul[samp], s=4, alpha=0.4)
plt.plot([0, RUL_CAP], [0, RUL_CAP], "r--", label="perfect")
plt.xlabel("True RUL (h)"); plt.ylabel("Predicted RUL (h)")
plt.title("Remaining useful life: predicted vs true"); plt.legend()
plt.tight_layout(); plt.savefig(PLOTS / "rul_scatter.png", dpi=200); plt.close()

# ---------------------------------------------------------------- 3. fault diagnosis
dtr, dte = train[train["rul"] <= DIAG_RUL], test[test["rul"] <= DIAG_RUL]
diag_model = RandomForestClassifier(n_estimators=120, min_samples_leaf=10, max_depth=18,
                                    random_state=0, n_jobs=-1)
diag_model.fit(dtr[FEATURES], dtr["mode"])
dpred = diag_model.predict(dte[FEATURES])
metrics["diagnosis"] = dict(accuracy=float(accuracy_score(dte["mode"], dpred)),
                            classes=list(diag_model.classes_),
                            confusion=confusion_matrix(dte["mode"], dpred,
                                                       labels=diag_model.classes_).tolist())
print("Diagnosis accuracy:", round(metrics["diagnosis"]["accuracy"], 3))
joblib.dump(diag_model, "model_diag.joblib", compress=3)
ConfusionMatrixDisplay.from_predictions(dte["mode"], dpred, cmap="Blues", normalize="true")
plt.title("Fault diagnosis (last 60 h before failure)")
plt.tight_layout(); plt.savefig(PLOTS / "diagnosis_confusion.png", dpi=200); plt.close()

# ---------------------------------------------------------------- 4. SHAP summary
try:
    import shap
    pos = test[test["fail_soon"] == 1][FEATURES].sample(300, random_state=0)
    neg = test[test["fail_soon"] == 0][FEATURES].sample(300, random_state=0)
    sample = pd.concat([pos, neg])
    sv = shap.TreeExplainer(fail_model).shap_values(sample)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    shap.summary_plot(sv, sample, plot_type="bar", show=False, max_display=10)
    plt.title("What drives the failure prediction (mean |SHAP|)")
    plt.tight_layout(); plt.savefig(PLOTS / "shap_summary.png", dpi=200, bbox_inches="tight"); plt.close()
except Exception as e:  # SHAP is optional
    print("SHAP skipped:", e)

json.dump(metrics, open("metrics.json", "w"), indent=2)
print("Done. Saved models, metrics.json and plots/")
