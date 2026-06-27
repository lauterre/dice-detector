from __future__ import annotations

import argparse
import json
from pathlib import Path

from .utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained Ultralytics YOLO detector on the dice dataset.")
    parser.add_argument("--config", default="configs/experimentos/yolo26n_finetune_class60.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install ultralytics first: pip install ultralytics") from exc

    model = YOLO(str(cfg["model"]))
    train_args = dict(cfg["train"])
    train_args["data"] = str(cfg["data"])
    results = model.train(**train_args)

    output_dir = Path(train_args.get("project", "runs/ultralytics")) / str(train_args.get("name", "train"))
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "config": args.config,
        "model": str(cfg["model"]),
        "data": str(cfg["data"]),
        "results_dir": str(output_dir),
    }
    (output_dir / "dice_finetune_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(results)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
