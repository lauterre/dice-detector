from __future__ import annotations

import argparse

from .infer import DicePredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one image with the trained detector.")
    parser.add_argument("--checkpoint", default="runs/yolo_like_scratch/best.pt")
    parser.add_argument("--input", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    predictor = DicePredictor(args.checkpoint, args.device)
    pred = predictor.predict_path(args.input)
    print(
        f"class={pred['class_name']} die_type={pred['die_type']} face_value={pred['face_value']} "
        f"score={pred['score']:.4f} bbox={tuple(pred['bbox'])}"
    )


if __name__ == "__main__":
    main()
