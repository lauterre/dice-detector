from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def flatten_summary(path: Path) -> dict[str, Any]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    best = summary.get("best_metrics", {})
    row = {
        "run_dir": str(path.parent),
        "config": summary.get("config", ""),
        "seed": summary.get("seed", ""),
        "train_rows": summary.get("train_rows", ""),
        "full_train_rows": summary.get("full_train_rows", ""),
        "train_fraction": summary.get("train_fraction", ""),
        "valid_rows": summary.get("valid_rows", ""),
        "best_epoch": summary.get("best_epoch", ""),
        "best_metric": summary.get("best_metric", ""),
        "elapsed_minutes": summary.get("elapsed_minutes", ""),
    }
    for key in [
        "mean_iou",
        "ap50_proxy",
        "map50_95_proxy",
        "class_accuracy",
        "type_accuracy",
        "face_accuracy",
    ]:
        row[key] = best.get(key, "")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment runs from summary.json files.")
    parser.add_argument("--runs-root", default="runs/experimentos")
    parser.add_argument("--output", default="reports/experiments/experiment_summary.csv")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    summaries = sorted(runs_root.rglob("summary.json")) if runs_root.exists() else []
    rows = [flatten_summary(path) for path in summaries]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["best_metric", "map50_95_proxy", "class_accuracy"], ascending=[False, False, False])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"runs={len(df)} output={output}")
    if not df.empty:
        print(df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
