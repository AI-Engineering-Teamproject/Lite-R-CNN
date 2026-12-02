"""Verify conditional KD execution on the real v3 detector path."""
import pytest
import torch
import yaml
from pathlib import Path
from light_rcnn.distillation import DistillationTrainer
from light_rcnn.model.detector import light_rcnn_from_config, build_vanilla_faster_rcnn

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


@pytest.mark.parametrize('feature,roi', [(0.5, 1.0), (0.0, 0.0), (0.5, 0.0), (0.0, 1.0)])
def test_v3_distillation_paths(feature, roi):
    cfg = yaml.safe_load((ROOT / 'configs/ablation_v3/A.yaml').read_text())
    cfg.update(num_classes=3, image_size=64)
    student = light_rcnn_from_config(cfg, pretrained=False)
    teacher = build_vanilla_faster_rcnn(num_classes=3, pretrained=False)
    trainer = DistillationTrainer(student, teacher, feature, roi).train()
    calls = {'backbone': 0, 'roi': 0}
    def hook(name):
        def count(*args):
            calls[name] += 1
        return count
    teacher.backbone.register_forward_hook(hook('backbone'))
    teacher.roi_heads.box_roi_pool.register_forward_hook(hook('roi'))
    images = [torch.rand(3, 64, 80), torch.rand(3, 80, 64)]
    targets = [{'boxes': torch.tensor([[4., 6., 40., 42.]]), 'labels': torch.tensor([1])} for _ in images]
    losses = trainer(images, targets)
    assert ('loss_kd_feature' in losses) == bool(feature)
    assert ('loss_kd_roi' in losses) == bool(roi)
    assert calls == {'backbone': int(bool(feature or roi)), 'roi': int(bool(roi))}
    assert len(trainer.adapters) == (4 if feature else 0)
    sum(losses.values()).backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert not teacher.training
    if feature:
        assert all(p.grad is not None for p in trainer.adapters.parameters())
