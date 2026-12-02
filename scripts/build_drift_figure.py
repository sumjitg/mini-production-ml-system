"""Build the drift figure and a compact drift comparison table for the report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FIGURE_DIR, REPORT_DIR
from src.plots import plot_drift


def main() -> None:
    stable = json.loads((REPORT_DIR / "drift_stable.json").read_text(encoding="utf-8"))
    demo = json.loads((REPORT_DIR / "drift_demo.json").read_text(encoding="utf-8"))

    features = demo["features"]
    plot_drift(features, FIGURE_DIR / "drift_psi.png")

    rows = []
    for name, item in sorted(features.items(), key=lambda kv: -kv[1]["psi"]):
        rows.append(
            {
                "feature": name,
                "psi_stable_test_batch": round(
                    stable["features"].get(name, {}).get("psi", 0.0), 4
                ),
                "psi_simulated_shift": round(item["psi"], 4),
                "status": item["status"],
                "ks_statistic": round(item.get("ks_statistic", 0.0) or 0.0, 4),
                "ks_pvalue": round(item.get("ks_pvalue", 0.0) or 0.0, 6),
            }
        )
    pd.DataFrame(rows).to_csv(REPORT_DIR / "drift_feature_table.csv", index=False)
    print(f"Wrote {FIGURE_DIR / 'drift_psi.png'} and drift_feature_table.csv")


if __name__ == "__main__":
    main()
