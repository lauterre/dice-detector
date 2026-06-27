$ErrorActionPreference = "Stop"

$env:PYTHONPATH = "src"

$simpleConfig = "configs\experimentos\reviewed_composite_simple_wd_5e-4.yaml"
$textureConfig = "configs\experimentos\reviewed_texture_yololike_wd_5e-4.yaml"
$simpleRun = "runs\experimentos\reviewed_simple_backgrounds\simple_cp35_wd_5e-4_s42"
$textureRun = "runs\experimentos\reviewed_texture_yololike\wd_5e-4_composite35_s42"
$logDir = "runs\experimentos\logs"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null

Write-Host "== GPU / Torch check =="
python -c "import torch; print('torch=', torch.__version__); print('cuda_available=', torch.cuda.is_available()); print('cuda=', torch.version.cuda); print('device=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

Write-Host "== Dataset validation =="
python -m dice_detector.validate_dataset --train annotations\reviewed\train_manifest.jsonl --valid annotations\reviewed\valid_manifest.jsonl --test annotations\reviewed\test_manifest.jsonl --expected-image-size 480

Write-Host "== Training simple backgrounds =="
python -m dice_detector.train_detector --config $simpleConfig *>&1 | Tee-Object -FilePath "$logDir\reviewed_simple_train.log"

Write-Host "== Analyzing simple backgrounds =="
python -m dice_detector.analyze_run --run-dir $simpleRun *>&1 | Tee-Object -FilePath "$logDir\reviewed_simple_analysis.log"

Write-Host "== Training texture backgrounds =="
python -m dice_detector.train_detector --config $textureConfig *>&1 | Tee-Object -FilePath "$logDir\reviewed_texture_train.log"

Write-Host "== Analyzing texture backgrounds =="
python -m dice_detector.analyze_run --run-dir $textureRun *>&1 | Tee-Object -FilePath "$logDir\reviewed_texture_analysis.log"

Write-Host "== Done =="
Write-Host "Simple run:  $simpleRun"
Write-Host "Texture run: $textureRun"
