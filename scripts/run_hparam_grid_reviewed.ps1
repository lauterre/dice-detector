$ErrorActionPreference = "Stop"

$env:PYTHONPATH = "src"

New-Item -ItemType Directory -Force -Path "runs\experimentos\logs" | Out-Null

Write-Host "== Hyperparameter grid: reviewed reduced dataset =="
python -m dice_detector.run_experiment_grid --grid configs\experimentos\hparam_grid_reviewed.yaml --skip-existing *>&1 | Tee-Object -FilePath "runs\experimentos\logs\hparam_grid_reviewed.log"

Write-Host "== Grid summary =="
Import-Csv runs\experimentos\hparam_grid_reviewed\grid_summary.csv |
  Sort-Object {[double]$_.best_metric} -Descending |
  Select-Object -First 12 run_id,best_metric,class_macro_f1,class_accuracy,map50_95_proxy,type_macro_f1,learning_rate,weight_decay,dropout,class_label_smoothing,bbox_loss_weight |
  Format-Table -AutoSize
