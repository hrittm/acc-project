"""
Hardware tools for the ESP32 rig.

  python hw_tools.py collect --port COM3 --label healthy --session 1 --minutes 3
  python hw_tools.py train
  python hw_tools.py live --port COM3              (feeds the dashboard's "Live hardware" tab)
  python hw_tools.py live --port fake --scenario bearing --speed 6

Labels: healthy, unbalance, overload, loose.  Port examples: COM3 (Windows), /dev/ttyUSB0 (Linux),
/dev/cu.usbserial-xxxx (Mac).  Use --port fake to test everything without hardware.

Both a real port and the simulated stream go through hw_stream.py: the same feature
window, the same trained models (hw_model.joblib) and the same hw_live.csv row format,
so the dashboard shows identical numbers from either source.
"""
import argparse
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

import hw_stream

FEATS = hw_stream.FEATS
ROLL = hw_stream.ROLL
LABELS = hw_stream.LABELS
DATA_DIR = Path("hw_data")
RAW = DATA_DIR / "raw.csv"
MODEL = Path(hw_stream.MODEL_NAME)
LIVE = Path(hw_stream.LIVE_NAME)

# Old --label names map to the matching simulator preset.
LABEL_SCENARIO = {"healthy": "normal", "unbalance": "bearing", "overload": "overheat", "loose": "loose"}


# ------------------------------------------------------------------ input
def parse(line):
    return hw_stream.parse(line)


def fake_stream(label, fast):
    """Synthetic rig data in the *old* steady state of one label (collect only)."""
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
    yield from hw_stream.read_serial(port, baud)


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
    bundle, report = hw_stream.train_and_save(MODEL, raw_path=RAW if RAW.exists() else None)
    print(f"Diagnosis trained on {bundle['diagnosis_trained_on']}.")
    print("Normal operating bounds:", bundle["bounds"])
    if report:
        from sklearn.metrics import classification_report
        y_true, y_pred, real = report
        print("Held-out sessions" + (" (recordings)" if real else " (synthetic)"))
        print(classification_report(y_true, y_pred, zero_division=0))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from sklearn.metrics import ConfusionMatrixDisplay
            Path("plots").mkdir(exist_ok=True)
            ConfusionMatrixDisplay.from_predictions(y_true, y_pred, cmap="Blues", normalize="true")
            plt.title("Hardware fault diagnosis (" + ("held-out recorded sessions)" if real else "held-out synthetic sessions)"))
            plt.tight_layout()
            plt.savefig("plots/hw_confusion.png", dpi=200)
            plt.close()
            print("Saved plots/hw_confusion.png")
        except Exception as exc:                      # plotting is optional
            print("No confusion plot:", exc)
    print("Saved", MODEL)


def cmd_live(a):
    bundle = hw_stream.ensure_model(MODEL)
    if a.port == "fake":
        scenario = a.scenario or LABEL_SCENARIO.get(a.label, "normal")
        packets = hw_stream.Simulator(scenario).packets()
        rate = None if a.fast else (a.speed or 1.0)
        prime = ROLL - 1
        print(f"Simulated stream: {hw_stream.SCENARIOS[scenario]['title']} -> {LIVE}")
    else:
        packets = hw_stream.read_serial(a.port, a.baud)
        rate, prime = None, 0
        print(f"Serial stream: {a.port} -> {LIVE}")

    stop = None
    timer = None
    if a.seconds:
        import threading
        stop = threading.Event()
        timer = threading.Timer(a.seconds, stop.set)
        timer.start()

    def report(res):
        print(f"{res['state']:<10} conf={res['confidence']:.2f} "
              f"risk48={res['risk48']:.2f} rul={res['rul_h']:.0f}h anomaly={res['anomaly']:+.3f}",
              flush=True)

    try:
        hw_stream.run_stream(bundle, packets, LIVE, rate=rate, prime=prime,
                             stop=stop, on_row=report)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if timer:
            timer.cancel()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "live"):
        p = sub.add_parser(name)
        p.add_argument("--port", default="COM3")
        p.add_argument("--baud", type=int, default=115200)
        p.add_argument("--label", default="healthy", help="(fake mode) or class being recorded")
        p.add_argument("--fast", action="store_true", help="fake mode only: no delays")
        if name == "collect":
            p.add_argument("--session", default="1")
            p.add_argument("--minutes", type=float, default=3)
        else:
            p.add_argument("--scenario", default=None, choices=list(hw_stream.SCENARIOS),
                           help=f"fake mode preset: {', '.join(hw_stream.SCENARIOS)}")
            p.add_argument("--speed", type=float, default=0,
                           help="fake mode packets per second (0 = one per second)")
            p.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = forever)")
    sub.add_parser("train")
    args = ap.parse_args()
    {"collect": cmd_collect, "train": cmd_train, "live": cmd_live}[args.cmd](args)
    