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