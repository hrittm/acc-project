"""
Shared live-telemetry pipeline for the "Live hardware" tab.

Both sources produce the same packet -- [rms_x, rms_y, rms_z, peak, crest,
current_a, temp_c] -- and both go through the same feature window, the same
trained models and the same ``hw_live.csv`` row format:

  * an ESP32 rig over USB serial (MPU6050 + INA219 + DS18B20), or
  * the built-in simulator (normal operation, gradual bearing wear, overheat
    drift, electrical load spike, loose mounting).

The dashboard only ever reads ``hw_live.csv``, so it cannot tell the two
sources apart: what a judge watches on stage is the same feature pipeline and
the same inference code that runs on real hardware.  Only the telemetry
generator is simulated, and the tab says so.

Four models ship in ``hw_model.joblib`` (~1 MB, committed so a fresh clone runs):

  * diagnosis  - RandomForest, 4 labels: healthy / unbalance / overload / loose
  * anomaly    - IsolationForest fitted on healthy packets only
  * risk48     - Probability that the unit fails within the next 48 h
  * rul        - Remaining useful life in hours

``risk48`` and ``rul`` are trained on synthetic degradation sessions produced by
the same scenario generator used on stage, so they work on a fresh clone with
no recording data.
"""
from __future__ import annotations

import csv
import threading
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ schema
FEATS = ["rms_x", "rms_y", "rms_z", "peak", "crest", "current_a", "temp_c"]
ROLL = 5                       # packets in the feature window (same as training)
LIVE_COLUMNS = ["time"] + FEATS + ["state", "confidence", "anomaly", "risk48", "rul_h"]
LABELS = ["healthy", "unbalance", "overload", "loose"]

HOURS_PER_PACKET = 0.5         # one packet stands for half a simulated hour
SIM_HOURS = 96.0               # healthy -> critical span of one scenario
PACKETS_PER_RUN = int(SIM_HOURS / HOURS_PER_PACKET)   # 192 packets
RISK_HORIZON_H = 48.0          # "failure risk in the next 48 h"
DEFAULT_RATE = 6.0             # packets / second -> ~32 s for a full run

MODEL_NAME = "hw_model.joblib"
LIVE_NAME = "hw_live.csv"

# ------------------------------------------------------------------ signatures
# Healthy baseline of the rig (g, g-peak/g, A, degC) and where each scenario ends.
BASE = dict(rms=0.050, crest=3.5, cur=0.30, temp=28.0)
SCENARIOS = {
    "normal": dict(title="Normal operation", label="healthy",
                   rms=0.050, crest=3.6, cur=0.30, temp=28.0, shape="steady"),
    "bearing": dict(title="Gradual bearing wear", label="unbalance",
                    rms=0.240, crest=4.6, cur=0.33, temp=38.0, shape="accelerate"),
    "overheat": dict(title="Overheat drift", label="overload",
                     rms=0.100, crest=4.0, cur=0.50, temp=92.0, shape="accelerate"),
    "electrical": dict(title="Electrical load spike", label="overload",
                       rms=0.090, crest=5.5, cur=0.75, temp=48.0, shape="step",
                       cur_jitter=0.10),
    "loose": dict(title="Loose mounting (impacts)", label="loose",
                  rms=0.140, crest=7.2, cur=0.32, temp=33.0, shape="accelerate"),
}
UNIT = np.array([0.6, 0.5, 0.4])
UNIT = UNIT / np.linalg.norm(UNIT)      # split rms over X/Y/Z, norm == rms


def shape_progress(shape, p):
    """Map linear progress 0..1 to the physical severity of the preset."""
    if shape == "steady":
        return 0.0
    if shape == "step":               # load spike: jumps early, then holds
        return float(min(1.0, p ** 0.45))
    return float(p ** 1.6)            # wear: slow start, late acceleration


class Simulator:
    """Generates sensor packets for one scenario, paced by the caller."""

    def __init__(self, scenario="normal", seed=None):
        if scenario not in SCENARIOS:
            raise KeyError(f"Unknown scenario {scenario!r}; pick one of {list(SCENARIOS)}")
        self.scenario = scenario
        self.spec = SCENARIOS[scenario]
        self.rng = np.random.default_rng(seed)
        self.temp_state = BASE["temp"] + float(self.rng.normal(0, 0.5))

    def severity(self, progress):
        return shape_progress(self.spec["shape"], progress)

    def packet(self, progress):
        spec = self.spec
        eff = self.severity(progress)
        rms = BASE["rms"] + (spec["rms"] - BASE["rms"]) * eff
        crest = BASE["crest"] + (spec["crest"] - BASE["crest"]) * eff
        cur = BASE["cur"] + (spec["cur"] - BASE["cur"]) * eff
        target = BASE["temp"] + (spec["temp"] - BASE["temp"]) * eff

        # DS18B20 has thermal inertia: move toward the target, don't jump to it.
        self.temp_state += 0.25 * (target - self.temp_state) + self.rng.normal(0, 0.12)

        r = rms * self.rng.uniform(0.92, 1.08)
        comp = r * UNIT * self.rng.uniform(0.94, 1.06, 3)
        peak = r * crest * self.rng.uniform(0.92, 1.08)
        cur_out = cur * self.rng.uniform(0.98, 1.02)
        if spec.get("cur_jitter"):
            cur_out *= 1.0 + spec["cur_jitter"] * eff * self.rng.normal()
        return [float(comp[0]), float(comp[1]), float(comp[2]), float(peak),
                float(peak / max(r, 1e-9)), float(cur_out), float(self.temp_state)]

    def packets(self):
        """Endless stream: degrade to critical, then hold there until stopped."""
        i = 0
        while True:
            p = min(i / max(PACKETS_PER_RUN - 1, 1), 1.0)
            yield self.packet(p)
            i += 1


def session_packets(scenario, seed, start_offset=0.0):
    """One complete session as (packet, progress, severity) triples, for training.

    Severity is what the sensors actually show (0 = healthy, 1 = critical), so
    the remaining-life label follows the physical degradation, not the clock:
    a normal-operation session never gets closer to failure.
    """
    sim = Simulator(scenario, seed=seed)
    out = []
    for i in range(PACKETS_PER_RUN):
        p = start_offset + (1.0 - start_offset) * i / (PACKETS_PER_RUN - 1)
        out.append((sim.packet(p), p, sim.severity(p)))
    return out


# ------------------------------------------------------------------ serial
def parse(line):
    p = line.strip().split(",")
    if len(p) != 8 or p[0] != "DATA":
        return None
    try:
        return [float(v) for v in p[1:]]
    except ValueError:
        return None


def read_serial(port, baud=115200):
    import serial  # pyserial
    with serial.Serial(port, baud, timeout=2) as ser:
        while True:
            v = parse(ser.readline().decode(errors="ignore"))
            if v:
                yield v


# ------------------------------------------------------------------ features
def featurize(window_df):
    """Last packet + window mean/std -- identical to the training transform."""
    last = window_df[FEATS].iloc[-1]
    mean = window_df[FEATS].mean().add_suffix("_mean")
    std = window_df[FEATS].std().fillna(0).add_suffix("_std")
    return pd.concat([last, mean, std]).to_frame().T


def feature_cols():
    return FEATS + [f + "_mean" for f in FEATS] + [f + "_std" for f in FEATS]


def add_roll(df, group="group"):
    df = df.copy()
    g = df.groupby(group)
    for f in FEATS:
        df[f + "_mean"] = g[f].transform(lambda x: x.rolling(ROLL, min_periods=1).mean())
        df[f + "_std"] = g[f].transform(lambda x: x.rolling(ROLL, min_periods=1).std().fillna(0))
    return df


def feature_row(window, cols=None):
    cols = cols or feature_cols()
    return featurize(window)[cols].astype(float)


# ------------------------------------------------------------------ training data
def synthetic_frame(seed=7, sessions_per_scenario=10):
    """Degradation sessions for every preset: the training set of a fresh clone."""
    rng = np.random.default_rng(seed)
    rows = []
    for scenario, spec in SCENARIOS.items():
        for s in range(sessions_per_scenario):
            start = float(rng.uniform(0.0, 0.12)) if spec["label"] != "healthy" else 0.0
            for i, (packet, p, eff) in enumerate(session_packets(scenario, int(rng.integers(1e6)), start)):
                rows.append(dict(group=f"{scenario}_{s}", label=spec["label"], scenario=scenario,
                                 idx=i, progress=p, severity=eff,
                                 rul_h=(1.0 - eff) * SIM_HOURS, **dict(zip(FEATS, packet))))
    frame = add_roll(pd.DataFrame(rows))
    # Keep only full feature windows: the live stream warms its window before it
    # writes the first row, so partial windows never occur at run time either.
    return frame[frame["idx"] >= ROLL - 1].reset_index(drop=True)


def bounds_from(frame):
    """Normal operating bounds (99.5th percentile of healthy packets)."""
    healthy = frame[frame["label"] == "healthy"]
    out = {}
    vib = np.sqrt(healthy["rms_x"] ** 2 + healthy["rms_y"] ** 2 + healthy["rms_z"] ** 2)
    out["vib_rms"] = float(np.quantile(vib, 0.995))
    for col in ("crest", "current_a", "temp_c"):
        out[col] = float(np.quantile(healthy[col], 0.995))
    return {k: round(v, 3) for k, v in out.items()}


# ------------------------------------------------------------------ models
def fit_bundle(frame, diag_frame=None):
    """Fit diagnosis + anomaly + 48 h risk + RUL on a featurised session frame.

    ``diag_frame`` (real recordings, when available) replaces the synthetic
    rows for the diagnosis and anomaly models only.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest, RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cols = feature_cols()
    X = frame[cols].astype(float)
    diag_frame = frame if diag_frame is None else diag_frame
    Xd = diag_frame[cols].astype(float)

    # Diagnosis is only asked once degradation is visible (last 75% of the ramp);
    # earlier packets still look healthy, so they are honestly labelled healthy.
    visible = (diag_frame["label"] == "healthy") | (diag_frame["severity"] >= 0.25)
    diag_label = np.where(visible, diag_frame["label"], "healthy")
    clf = RandomForestClassifier(n_estimators=80, min_samples_leaf=4, max_depth=10,
                                 random_state=0, n_jobs=-1).fit(Xd, diag_label)

    iso = make_pipeline(StandardScaler(),
                        IsolationForest(n_estimators=120, contamination=0.02, random_state=0))
    iso.fit(Xd[diag_label == "healthy"])

    risk = RandomForestClassifier(n_estimators=80, min_samples_leaf=5, max_depth=10,
                                  random_state=0, n_jobs=-1)
    risk.fit(X, (frame["rul_h"] <= RISK_HORIZON_H).astype(int))

    rul = HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=15, random_state=0)
    rul.fit(X, frame["rul_h"].clip(0, SIM_HOURS))

    return dict(clf=clf, iso=iso, risk=risk, rul=rul, cols=cols,
                bounds=bounds_from(frame), hours_per_packet=HOURS_PER_PACKET,
                sim_hours=SIM_HOURS, risk_horizon_h=RISK_HORIZON_H,
                diagnosis_trained_on="recordings" if diag_frame is not frame else "synthetic sessions")


def holdout_report(frame, n_splits=4):
    """Held-out sessions (GroupKFold) so the diagnosis score is honest."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict

    cols = feature_cols()
    visible = (frame["label"] == "healthy") | (frame["severity"] >= 0.25)
    diag_label = pd.Series(np.where(visible, frame["label"], "healthy"), index=frame.index)
    groups = frame["group"]
    n_splits = int(min(n_splits, groups.nunique()))
    clf = RandomForestClassifier(n_estimators=80, min_samples_leaf=2, max_depth=14,
                                 random_state=0, n_jobs=-1)
    pred = cross_val_predict(clf, frame[cols].astype(float), diag_label,
                             groups=groups, cv=GroupKFold(n_splits=n_splits))
    return diag_label.to_numpy(), pred


def train_and_save(model_path, raw_path=None, seed=7, sessions_per_scenario=10):
    """Build the model bundle from synthetic sessions (and real data if present)."""
    frame = synthetic_frame(seed=seed, sessions_per_scenario=sessions_per_scenario)
    diag_frame = None
    if raw_path is not None and Path(raw_path).exists():
        try:
            raw = pd.read_csv(raw_path)
            if {"group", "label"}.union(FEATS).issubset(raw.columns) and \
                    raw["label"].isin(LABELS).all() and len(raw) > 200:
                # Real ESP32 recordings: used for diagnosis + anomaly only.
                diag_frame = add_roll(raw)
                diag_frame["progress"] = 1.0
                diag_frame["severity"] = 1.0
                diag_frame["rul_h"] = SIM_HOURS
                diag_frame["scenario"] = diag_frame["label"]
        except Exception:
            diag_frame = None
    bundle = fit_bundle(frame, diag_frame)
    try:
        y_true, y_pred = holdout_report(diag_frame if diag_frame is not None else frame)
        bundle_report = (y_true, y_pred, diag_frame is not None)
    except Exception:
        bundle_report = None
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)
    return bundle, bundle_report


def ensure_model(model_path):
    """Load the committed model; retrain from synthetic sessions if it is absent."""
    p = Path(model_path)
    if p.exists():
        try:
            bundle = joblib.load(p)
            if {"clf", "iso", "risk", "rul", "cols", "bounds"}.issubset(bundle):
                return bundle
        except Exception:
            pass
    bundle, _ = train_and_save(p)
    return bundle


def analyze(bundle, window):
    """One packet through the real feature + inference pipeline."""
    X = feature_row(window, bundle["cols"])
    clf = bundle["clf"]
    proba = clf.predict_proba(X)[0]
    k = int(np.argmax(proba))
    return dict(state=str(clf.classes_[k]),
                confidence=round(float(proba[k]), 3),
                anomaly=round(float(bundle["iso"].decision_function(X)[0]), 4),
                risk48=round(float(bundle["risk"].predict_proba(X)[0, 1]), 3),
                rul_h=round(float(bundle["rul"].predict(X)[0]), 1))


def live_row(packet, result, ts=None):
    return [time.time() if ts is None else ts] + list(packet) + [
        result["state"], result["confidence"], result["anomaly"],
        result["risk48"], result["rul_h"]]


def read_live(path, tail=240):
    """The dashboard's only data access: whatever is in hw_live.csv."""
    p = Path(path)
    if not p.exists():
        return None
    for attempt in range(2):
        try:
            df = pd.read_csv(p, on_bad_lines="skip")
            break
        except Exception:
            if attempt == 0:
                time.sleep(0.02)
                continue
            return None
    if df.empty or not set(LIVE_COLUMNS).issubset(df.columns):
        return None
    return df.tail(tail).reset_index(drop=True)


# ------------------------------------------------------------------ live loop
def run_stream(bundle, packets, out_path, rate=None, prime=0, stop=None, on_row=None):
    """The one live loop: packets -> feature window -> models -> hw_live.csv.

    Both sources come through here, so a real ESP32 and the simulator produce
    byte-identical rows (apart from the values themselves).
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = deque(maxlen=ROLL)
    for _ in range(prime):
        if stop is not None and stop.is_set():
            return
        try:
            buf.append(next(packets))
        except StopIteration:
            return
    with open(path, "w", newline="") as f:          # fresh file each run
        w = csv.writer(f)
        w.writerow(LIVE_COLUMNS)
        f.flush()
        for packet in packets:
            if stop is not None and stop.is_set():
                break
            t0 = time.time()
            buf.append(packet)
            if len(buf) < ROLL:                     # wait for a real window
                continue
            result = analyze(bundle, pd.DataFrame(list(buf), columns=FEATS))
            w.writerow(live_row(packet, result))
            f.flush()
            if on_row is not None:
                on_row(result)
            if rate:
                time.sleep(max(0.0, 1.0 / rate - (time.time() - t0)))


# ------------------------------------------------------------------ live writer
class LiveStream:
    """Writes one hw_live.csv from a simulator or a serial port, in a thread."""

    def __init__(self, path, model_path):
        self.path = Path(path)
        self.model_path = Path(model_path)
        self.thread = None
        self.stop_event = None
        self.info = {}
        self.error = None

    @property
    def alive(self):
        return bool(self.thread and self.thread.is_alive())

    def start(self, source="sim", scenario="bearing", rate=DEFAULT_RATE,
              port=None, baud=115200):
        self.stop()
        self.error = None
        self.info = dict(source=source, scenario=scenario if source == "sim" else None,
                         rate=rate, port=port, started=time.time())
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._run, args=(source, scenario, rate, port, baud, self.stop_event),
            daemon=True, name="hw-live-stream")
        self.thread.start()
        return self

    def stop(self):
        if self.stop_event:
            self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3)
        self.thread = None
        self.stop_event = None

    def reset(self):
        self.stop()
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(LIVE_COLUMNS)
        self.info = {}
        self.error = None

    def _packets(self, source, scenario, port, baud):
        if source == "sim":
            yield from Simulator(scenario).packets()
        else:
            yield from read_serial(port or "/dev/ttyUSB0", baud)

    def _run(self, source, scenario, rate, port, baud, stop):
        try:
            bundle = ensure_model(self.model_path)
        except Exception as exc:                       # pragma: no cover
            self.error = f"Could not load or train the hardware model: {exc}"
            return
        try:
            run_stream(bundle, self._packets(source, scenario, port, baud), self.path,
                       rate=rate if source == "sim" else None,
                       prime=ROLL - 1 if source == "sim" else 0, stop=stop)
        except Exception as exc:
            self.error = f"Stream stopped: {exc}"


_STREAMS = {}


def stream_for(path, model_path):
    key = str(Path(path).resolve())
    if key not in _STREAMS:
        _STREAMS[key] = LiveStream(path, model_path)
    return _STREAMS[key]


def any_stream_alive():
    return any(s.alive for s in _STREAMS.values())
