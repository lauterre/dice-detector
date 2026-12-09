"""Assemble a minimal deployment snapshot without data, reports or training state."""
from pathlib import Path
import hashlib
import json
import shutil
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/final/yololike_reviewed_dtd90_cp35_lr5e-4_wd5e-4_s42/best.pt'
OUT = ROOT / 'output/web_demo'
RUNTIME = [
    '__init__.py', 'infer.py', 'augmentation.py', 'dataset.py', 'utils.py',
    'models/__init__.py', 'models/yolo_like.py', 'models/simple_cnn.py',
]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    for relative in ['app.py', 'requirements.txt', '.streamlit/config.toml', 'README.md', '.gitignore', '.gitattributes']:
        target = OUT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / 'deployment/web' / relative, target)
    source = torch.load(SOURCE, map_location='cpu', weights_only=True)
    # Only the fields required by DicePredictor. Do not publish training paths,
    # optimizer state, source image names, annotations or the original config.
    exported = {
        'model_state': source['model_state'],
        'class_names': source['class_names'],
        'config': {
            'data': {'image_size': source['config']['data']['image_size']},
            'model': {key: source['config']['model'][key] for key in
                      ['base_channels', 'num_scales', 'dropout'] if key in source['config']['model']},
        },
    }
    torch.save(exported, OUT / 'checkpoint.pt')
    files = []
    for relative in RUNTIME:
        source_file = ROOT / 'src/dice_detector' / relative
        target = OUT / 'src/dice_detector' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, target)
        files.append({'path': str(target.relative_to(OUT)).replace('\\', '/'),
                      'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    metadata = {
        'model': 'YOLO-like final, epoch 117',
        'source_checkpoint_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'deployment_checkpoint_sha256': hashlib.sha256((OUT / 'checkpoint.pt').read_bytes()).hexdigest(),
        'runtime_files': files,
    }
    (OUT / 'model_manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(OUT)


if __name__ == '__main__':
    build()
