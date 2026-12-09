"""Plot the recorded final-run history for the defense (no model reevaluation).

Only train loss and validation metrics were recorded per epoch. Test curves,
validation loss and training accuracies cannot be reconstructed from this log.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42"
OUT = ROOT / "docs/figuras/defensa"


def main():
    rows = [json.loads(line) for line in (RUN / "metrics_history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    epochs = np.array([r["epoch"] for r in rows])
    best = int(summary["best_epoch"])
    assert np.array_equal(epochs, np.arange(1, len(rows) + 1))
    assert best in epochs
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17,
                         "axes.titlesize": 20, "axes.labelsize": 17,
                         "xtick.labelsize": 15, "ytick.labelsize": 15,
                         "legend.fontsize": 13, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    series = lambda key: np.array([r[key] for r in rows], dtype=float)
    axes[0].plot(epochs, series("train_loss"), color="#1f77b4", linewidth=2.2,
                 marker="o", markersize=3, markevery=5, label="Train")
    axes[0].set(title="Pérdida de entrenamiento", ylabel="Loss", ylim=(0, 5))
    axes[0].legend(loc="upper right")
    for key, label, color in [
        ("mean_iou", "IoU medio", "#1f77b4"),
        ("ap50_proxy", "Proporción IoU ≥ 0,50", "#ff7f0e"),
        ("map50_95_proxy", "Proxy IoU 0,50:0,95", "#2ca02c"),
    ]:
        axes[1].plot(epochs, series(key), label=label, color=color,
                     linewidth=2, marker="o", markersize=2.8, markevery=5)
    axes[1].set(title="Localización en validación", ylim=(0, 1))
    axes[1].legend(loc="lower right")
    for key, label, color, line in [
        ("class_accuracy", "Clase (tipo + cara)", "#1f77b4", "-"),
        ("type_accuracy", "Tipo de dado", "#ff7f0e", "-"),
        ("face_accuracy", "Cara (resultado)", "#2ca02c", "--"),
    ]:
        axes[2].plot(epochs, series(key), label=label, color=color, linestyle=line,
                     linewidth=2.1, marker="o", markersize=2.8, markevery=5)
    axes[2].set(title="Aciertos en validación", ylim=(0, 1))
    axes[2].legend(loc="lower right")
    for ax in axes:
        ax.set(xlabel="Época", xlim=(1, epochs[-1]), xticks=[1, 40, 80, 132])
        ax.grid(True, alpha=.25)
        ax.axvline(best, color="#c62828", linestyle=":", linewidth=1.8, zorder=0)
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"curvas_modelo_final.{ext}", dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Plotted {len(rows)} epochs; checkpoint={best}; output={OUT}")
    print("Historical validation accuracies require both label correctness and IoU >= 0.5.")
    print("No test curves, validation loss, or train accuracy were recorded.")


if __name__ == "__main__":
    main()
