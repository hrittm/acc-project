from simulate import build_dataset, add_features, FEATURES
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


from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

ASSETS_DIR = Path(__file__).parent / "assets"
ASSETS_DIR.mkdir(exist_ok=True)

# Feature importance (top 10)
imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values().tail(10)
imp.plot(kind="barh", title="Top 10 features driving failure prediction")
plt.tight_layout()
plt.savefig(ASSETS_DIR / "feature_importance.png", dpi=200)
plt.close()

# Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_te, pred, display_labels=["Healthy", "Fail soon"], cmap="Blues")
plt.title("Confusion matrix (held-out machines)")
plt.savefig(ASSETS_DIR / "confusion_matrix.png", dpi=200)
plt.close()