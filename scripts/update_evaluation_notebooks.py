"""Append current evaluation views without replacing existing user cells."""
import json
import shutil
from pathlib import Path

archive = Path("reports/dataset_synchronization_20261120/originals")
note = """## Criterios de evaluación y anotaciones sincronizadas

La clasificación sin IoU, el F1 con rechazo por IoU y el F1 de detección son métricas diferentes. Una caja con IoU < 0,50 nunca cuenta como acierto estricto. El criterio de selección rechaza su etiqueta: añade un falso negativo de la clase real, sin un falso positivo de la clase rechazada. El F1 de detección cuenta ambos, porque se emitió una caja y quedó un objeto sin detectar.

El score de selección y las curvas conservan el F1 con rechazo empleado en el entrenamiento. En los historiales, `class_macro_f1` y `type_macro_f1` son nombres históricos de esas métricas, no del F1 de detección. Las matrices de confusión de clasificación no están condicionadas por IoU.

Los resultados siguientes evalúan el mismo `best.pt`. Test utiliza el manifiesto sincronizado; validación no cambió. No se reentrenó ni se seleccionó otro checkpoint usando test. El snapshot de entrenamiento se conserva por separado: la sincronización del dataset actual no modifica los pesos aprendidos.
"""
code = """from pathlib import Path
import json
import pandas as pd
from IPython.display import display

evaluation_root = Path.cwd()
if not (evaluation_root / 'runs').exists():
    evaluation_root = evaluation_root.parent
evaluation_run = evaluation_root / 'runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42'
evaluation_summaries = {
    'Validación': json.loads((evaluation_run / 'validation_evaluation/validation_summary.json').read_text(encoding='utf-8')),
    'Test': json.loads((evaluation_run / 'test_evaluation/test_summary.json').read_text(encoding='utf-8')),
}
metric_names = {
    'mean_iou': 'IoU media',
    'class_accuracy_iou50': 'Accuracy estricta de clase',
    'class_macro_f1': 'F1 clase — clasificación sin IoU',
    'class_macro_f1_rejected_iou50': 'F1 clase — rechazo por IoU',
    'class_detection_macro_f1_iou50': 'F1 clase — detección TP/FP/FN',
    'type_macro_f1': 'F1 tipo — clasificación sin IoU',
    'type_macro_f1_rejected_iou50': 'F1 tipo — rechazo por IoU',
    'type_detection_macro_f1_iou50': 'F1 tipo — detección TP/FP/FN',
    'face_detection_macro_f1_iou50': 'F1 cara — detección TP/FP/FN',
}
evaluation_comparison = pd.DataFrame({
    split: {label: summary[key] for key, label in metric_names.items()}
    for split, summary in evaluation_summaries.items()
})
display(evaluation_comparison.round(4))
print('Checkpoint congelado:', evaluation_summaries['Test']['checkpoint_sha256'])
print('Manifiesto de test:', evaluation_summaries['Test']['manifest_sha256'])
"""
for filename in ("analisis_resultados_modelo.ipynb", "analisis_modelo_final.ipynb", "analisis_hparam_grid_reviewed.ipynb"):
    path = Path("notebooks") / filename
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    if any("## Criterios de evaluación y anotaciones sincronizadas" in "".join(c["source"]) for c in notebook["cells"]):
        continue
    backup = archive / path
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        shutil.copy2(path, backup)
    cell = {"cell_type": "markdown", "metadata": {}, "source": note.splitlines(keepends=True)}
    if "hparam" in filename:
        notebook["cells"].insert(1, cell)
    else:
        notebook["cells"].extend([cell, {"cell_type": "code", "metadata": {}, "execution_count": None,
                                         "outputs": [], "source": code.splitlines(keepends=True)}])
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(path)
