from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2

from .infer import DicePredictor, draw_prediction


def parse_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detector on webcam or video file.")
    parser.add_argument("--checkpoint", default="runs/yolo_like_scratch/best.pt")
    parser.add_argument("--source", default="0", help="Webcam index or video path.")
    parser.add_argument("--output", default=None, help="Optional output video path.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--display", action="store_true", help="Show an OpenCV preview window.")
    args = parser.parse_args()

    predictor = DicePredictor(args.checkpoint, args.device)
    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {args.source}")

    writer = None
    if args.output:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            args.output,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    count = 0
    start = perf_counter()
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pred = predictor.predict_array(frame_rgb)
        out_rgb = draw_prediction(frame_rgb, pred)
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        count += 1
        if writer is not None:
            writer.write(out_bgr)
        if args.display:
            cv2.imshow("dice detector", out_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    elapsed = max(perf_counter() - start, 1e-6)
    cap.release()
    if writer is not None:
        writer.release()
    if args.display:
        cv2.destroyAllWindows()
    print(f"frames={count} fps={count / elapsed:.2f}")


if __name__ == "__main__":
    main()
