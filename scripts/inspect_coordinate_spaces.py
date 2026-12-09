"""Read-only visual comparison of stored and rescaled boxes."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

records = json.loads(Path("reports/image_size_standardization/summary.json").read_text())["affected"]
reviewed = {r["image_id"]: r for r in csv.DictReader(open("data/bboxes/bboxes_reviewed.csv", encoding="utf-8-sig"))}
out = Path(".tmp_mpl/coordinate_audit")
out.mkdir(parents=True, exist_ok=True)
for offset in range(0, len(records), 9):
    fig, axes = plt.subplots(3, 3, figsize=(12, 13))
    for ax in axes.flat:
        ax.axis("off")
    for ax, rec in zip(axes.flat, records[offset:offset + 9]):
        row = reviewed[rec["image_id"]]
        box = [float(row[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
        scaled = [v * s for v, s in zip(box, [480 / rec["old_width"], 480 / rec["old_height"]] * 2)]
        ax.imshow(Image.open(rec["path"]))
        for values, color in ((box, "lime"), (scaled, "magenta")):
            x1, y1, x2, y2 = values
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2))
        ax.set_xlim(0, 480)
        ax.set_ylim(480, 0)
        ax.set_title(rec["image_id"] + " " + row["bbox_source"], fontsize=11)
    fig.suptitle("Verde: coordenadas actuales | Magenta: reescaladas", fontsize=16)
    fig.tight_layout()
    fig.savefig(out / f"page-{offset // 9 + 1}.png", dpi=110)
    plt.close(fig)
