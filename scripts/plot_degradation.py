"""Generate a sample sensor degradation plot for machine 0."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate import build_dataset


def main():
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(exist_ok=True)
    df = build_dataset()
    m = df[df.machine == 0]
    m.plot(x="hour", y=["temp", "vib", "current", "pressure"], subplots=True)
    plt.savefig(assets_dir / "sensor_degradation.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
