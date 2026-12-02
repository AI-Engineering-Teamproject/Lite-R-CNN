"""Run one reproducible v3 ablation from the repository root."""
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import torch
import torchvision
import yaml
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inventory(path):
    h = hashlib.sha256()
    files = sorted(p for p in path.rglob('*') if p.is_file())
    for p in files:
        h.update(f'{p.relative_to(path)}\t{p.stat().st_size}\n'.encode())
    return {'files': len(files), 'path_size_inventory_sha256': h.hexdigest()}


def cache_path(weight):
    return Path(torch.hub.get_dir()) / 'checkpoints' / Path(urlparse(weight.url).path).name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('variant', choices=list('ABCDE'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p.add_argument('--v2', default='outputs/coco_4090_v2/best.pth')
    p.add_argument('--output-root', default='outputs/ablation_v3')
    args = p.parse_args()
    if Path.cwd().resolve() != ROOT:
        p.error('Run from the repository root')
    cfg = yaml.safe_load((ROOT / f'configs/ablation_v3/{args.variant}.yaml').read_text())
    cfg['seed'], cfg['device'] = args.seed, args.device
    out = Path(args.output_root) / f'seed_{args.seed}' / args.variant
    if out.exists():
        p.error(f'{out} already exists; resume with scripts/train.py --resume {out}/last.pth')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    missing = [v for v in cfg['data'].values() if not Path(v).exists()]
    if missing:
        p.error(f'Missing COCO paths: {missing}')
    v2 = Path(args.v2)
    if args.variant != 'E' and not v2.is_file():
        p.error(f'Missing v2 checkpoint: {v2}')
    weights = [MobileNet_V3_Large_Weights.DEFAULT] if args.variant == 'E' else []
    if cfg['distillation']['enabled']:
        weights.append(FasterRCNN_ResNet50_FPN_Weights.COCO_V1)
    for w in weights:
        if not cache_path(w).is_file():
            p.error(f'Missing pretrained weights {cache_path(w)}; see docs/V3_ABLATION.md')
        expected = Path(urlparse(w.url).path).stem.rsplit('-', 1)[-1]
        if not sha(cache_path(w)).startswith(expected):
            p.error(f'Weight hash mismatch: {cache_path(w)}')
    out.mkdir(parents=True, exist_ok=False)
    cfg['train']['output_dir'] = str(out)
    cfg['initialization'] = ({'type': 'imagenet', 'weights': str(MobileNet_V3_Large_Weights.DEFAULT)}
                             if args.variant == 'E' else {'type': 'mobilenet_v3_backbone_only', 'checkpoint': str(v2)})
    cfg_path = out / 'launch_config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    source_files = sorted([*ROOT.glob('src/**/*.py'), *ROOT.glob('scripts/*.py'),
                           *ROOT.glob('configs/ablation_v3/*.yaml'), ROOT / 'pyproject.toml'])
    source = {str(f.relative_to(ROOT)): sha(f) for f in source_files}
    for f in source_files:
        dest = out / 'source' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)

    def git(*cmd):
        return subprocess.check_output(['git', *cmd], text=True).strip()

    manifest = {
        'git_revision': git('rev-parse', 'HEAD'), 'git_status': git('status', '--porcelain'),
        'source_sha256': source, 'variant': args.variant, 'seed': args.seed,
        'initialization': cfg['initialization'],
        'v2_checkpoint_sha256': sha(v2) if args.variant != 'E' else None,
        'pretrained_weights': {str(w): {'path': str(cache_path(w)), 'sha256': sha(cache_path(w)), 'url': w.url} for w in weights},
        'data': {k: ({'path': v, 'sha256': sha(v)} if 'annotations' in k else {'path': v, **inventory(Path(v))}) for k, v in cfg['data'].items()},
        'python': sys.version, 'platform': platform.platform(),
        'installed_packages': subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True).splitlines(),
        'torch': torch.__version__, 'torchvision': torchvision.__version__, 'cuda_runtime': torch.version.cuda,
        'device': args.device, 'device_name': torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith('cuda') else platform.processor(),
        'validation_role': 'model selection; not independent test',
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    cmd = [sys.executable, 'scripts/train.py', '--config', str(cfg_path)]
    if args.variant != 'E':
        cmd += ['--init-backbone', str(v2)]
    print('Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
