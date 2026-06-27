from __future__ import annotations

import argparse
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


def deep_update(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def flatten_summary(run_id: str, config_path: Path, summary_path: Path) -> dict[str, Any]:
    if not summary_path.exists():
        return {"run_id": run_id, "config": str(config_path), "status": "missing_summary"}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = summary.get("best_metrics", {})
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    row: dict[str, Any] = {
        "run_id": run_id,
        "status": "ok",
        "config": str(config_path),
        "output_dir": summary.get("output_dir"),
        "best_epoch": summary.get("best_epoch"),
        "best_metric": summary.get("best_metric"),
        "train_fraction": cfg["data"].get("train_fraction"),
        "train_augment": cfg["data"].get("train_augment"),
        "train_composite_prob": cfg["data"].get("train_composite_prob"),
        "train_background_mode": cfg["data"].get("train_background_mode", ""),
        "train_texture_prob": cfg["data"].get("train_texture_prob", ""),
        "learning_rate": cfg["train"].get("learning_rate"),
        "weight_decay": cfg["train"].get("weight_decay"),
        "dropout": cfg["model"].get("dropout", 0.0),
        "class_label_smoothing": cfg["train"].get("class_label_smoothing", 0.0),
        "bbox_loss_weight": cfg["train"].get("bbox_loss_weight"),
        "epochs": cfg["train"].get("epochs"),
    }
    for key, value in metrics.items():
        row[key] = value
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small hyperparameter grid and summarize results.")
    parser.add_argument("--grid", default="configs/experimentos/hparam_grid_reviewed.yaml")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--analyze", action="store_true", help="Run analyze_run after each training.")
    args = parser.parse_args()

    grid_path = Path(args.grid)
    grid = yaml.safe_load(grid_path.read_text(encoding="utf-8"))
    base = grid["base_config"]
    output_root = Path(base.pop("output_root"))
    config_dir = output_root / "configs"
    log_dir = output_root / "logs"
    config_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for variant in grid["variants"]:
        run_id = variant["id"]
        cfg = deep_update(base, {k: v for k, v in variant.items() if k != "id"})
        cfg["output_dir"] = str(output_root / run_id)
        config_path = config_dir / f"{run_id}.yaml"
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        run_dir = Path(cfg["output_dir"])
        summary_path = run_dir / "summary.json"
        if args.skip_existing and summary_path.exists():
            print(f"Skipping existing {run_id}")
        else:
            print(f"Running {run_id}")
            log_path = log_dir / f"{run_id}.log"
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(
                    [sys.executable, "-m", "dice_detector.train_detector", "--config", str(config_path)],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if args.analyze:
                analyze_log_path = log_dir / f"{run_id}_analysis.log"
                with analyze_log_path.open("w", encoding="utf-8") as log:
                    subprocess.run(
                        [sys.executable, "-m", "dice_detector.analyze_run", "--run-dir", str(run_dir)],
                        check=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
        rows.append(flatten_summary(run_id, config_path, summary_path))

    summary_csv = output_root / "grid_summary.csv"
    fieldnames = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "run_id",
        "status",
        "best_metric",
        "class_macro_f1",
        "class_weighted_f1",
        "class_accuracy",
        "class_balanced_accuracy",
        "map50_95_proxy",
        "ap50_proxy",
        "mean_iou",
        "type_macro_f1",
        "type_accuracy",
        "face_macro_f1",
        "face_accuracy",
        "learning_rate",
        "weight_decay",
        "dropout",
        "class_label_smoothing",
        "bbox_loss_weight",
        "train_composite_prob",
        "train_background_mode",
        "train_texture_prob",
        "best_epoch",
        "output_dir",
        "config",
    ]
    ordered_fields = [field for field in preferred if field in fieldnames] + [field for field in fieldnames if field not in preferred]
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ordered_fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: float(item.get("best_metric") or -1), reverse=True):
            writer.writerow(row)
    print(f"Wrote {summary_csv}")


if __name__ == "__main__":
    main()
