"""Report explicit metric definitions using the unchanged validation predictions."""
import json
from pathlib import Path

import pandas as pd

from dice_detector.evaluate_split import compute_summary

run = Path("runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42")
predictions = pd.read_csv(run / "validation_predictions.csv")
for kind in ("class", "type", "face"):
    predictions[f"{kind}_correct"] = predictions[f"true_{kind}"] == predictions[f"pred_{kind}"]
predictions["error_category"] = [
    "correct" if matched and correct else
    "classification_only" if matched else
    "localization_only" if correct else "localization_and_classification"
    for matched, correct in zip(predictions["matched_iou50"], predictions["class_correct"])
]
summary = compute_summary(
    predictions, json.loads(Path("annotations/reviewed/class_names.json").read_text()),
    run / "best.pt", Path("annotations/reviewed/valid_manifest.jsonl"), 320, "cached_predictions",
)
summary.update(split_name="validation", limited_evaluation=False,
               predictions_source=str(run / "validation_predictions.csv"))
out = run / "validation_evaluation"
out.mkdir(exist_ok=True)
(out / "validation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
pd.DataFrame([{k: v for k, v in summary.items() if not isinstance(v, (dict, list))}]).to_csv(
    out / "validation_metrics.csv", index=False)
print(json.dumps({k: v for k, v in summary.items() if "f1" in k or k == "mean_iou"}, indent=2))
