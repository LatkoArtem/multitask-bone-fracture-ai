"""Measures the models on the test part of splits/: 61 fractured and 281 healthy images they were not trained on.

    python evaluate.py --data data/FracAtlas
    python evaluate.py --data data/FracAtlas --classifier notebooks/classifier_with_healthy.pth
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import CascadePipeline, FracAtlasDataset, get_segmenter_valid_transforms, get_valid_transforms
from src.dataset import make_masks

ROOT = Path(__file__).resolve().parent


def auc(fractured, healthy) -> float:
    """How often a fractured image gets a higher probability than a healthy one. 0.5 is a coin toss."""
    a, b = np.asarray(fractured)[:, None], np.asarray(healthy)[None]
    return float((a > b).mean() + (a == b).mean() / 2)


def f1_macro(truth: np.ndarray, said: np.ndarray) -> float:
    """F1 of every column, averaged. A column with nothing to find and nothing found counts as 0."""
    both = (truth & said).sum(0)
    return float((2 * both / np.maximum(truth.sum(0) + said.sum(0), 1)).mean())


def overlap(said: torch.Tensor, truth: torch.Tensor):
    """Dice and IoU of each mask in a batch, the same formulas as in the notebook."""
    both = (said * truth).sum((1, 2, 3))
    total = said.sum((1, 2, 3)) + truth.sum((1, 2, 3))
    return 2 * both / (total + 1e-7), both / (total - both + 1e-7)


def split(root: Path, name: str, transform) -> FracAtlasDataset:
    return FracAtlasDataset(ROOT / f'splits/{name}.csv', root / 'dataset.csv', root / 'images', root / 'masks', transform)


@torch.no_grad()
def classify(model, data, device):
    """Probability of a fracture, whether there is one, and the bone types: said and true."""
    out = [[], [], [], []]
    for image, bone, fracture, _ in DataLoader(data, batch_size=32):
        said_bone, said_fracture = model(image.to(device))
        for store, x in zip(out, (torch.sigmoid(said_fracture)[:, 0].cpu(), fracture[:, 0] > 0.5, said_bone.cpu() > 0, bone > 0.5)):
            store.append(x)
    return [torch.cat(x).numpy() for x in out]


def report(p, broken, said_bone, bone, threshold=0.5) -> str:
    said = p > threshold
    n, h = int(broken.sum()), int((~broken).sum())
    right = int((said == broken).sum())
    return '\n'.join([
        f'  fractures found:               {int((said & broken).sum())} of {n} ({(said & broken).sum() / n:.1%})',
        f'  healthy images called broken:  {int((said & ~broken).sum())} of {h} ({(said & ~broken).sum() / h:.1%})',
        f'  right answers:                 {right} of {n + h} ({right / (n + h):.1%})',
        f'  AUC:                           {auc(p[broken], p[~broken]):.3f}',
        f'  bone type, macro F1:           {f1_macro(bone, said_bone):.3f}, on fractured images only {f1_macro(bone[broken], said_bone[broken]):.3f}',
    ])


@torch.no_grad()
def main(a):
    if not (a.data / 'masks').is_dir():
        print(f'Masks drawn: {make_masks(a.data)}')
    pipeline = CascadePipeline(a.classifier, a.segmenter)
    print(f'Classifier: {a.classifier.name}, segmenter: {a.segmenter.name}, {pipeline.device.type}')

    p, broken, said_bone, bone = classify(pipeline.classifier, split(a.data, 'test', get_valid_transforms()), pipeline.device)
    n, h = int(broken.sum()), int((~broken).sum())
    print(f'\nOnly the {n} fractured test images, as in the coursework')
    print(f'  accuracy {(p[broken] > 0.5).mean():.4f}. The answer "broken" for every image also gives 1.0000.')
    print(f'\nThe same {n} images and {h} healthy ones')
    print(report(p, broken, said_bone, bone))
    print(f'  lowest probability of a fracture among healthy images: {p[~broken].min():.4f}')
    print(f'  for comparison, right answers of "broken" every time: {n / (n + h):.1%}, of "healthy" every time: {h / (n + h):.1%}')

    data = split(a.data, 'test', get_segmenter_valid_transforms())
    dice, iou, batches = [], [], []
    data.data_frame = data.data_frame[data.data_frame['fractured'] == 1]
    for image, _, _, mask in DataLoader(data, batch_size=4):
        d, i = overlap((pipeline.segmenter(image.to(pipeline.device)) > 0).float().cpu(), mask)
        dice += d.tolist(); iou += i.tolist(); batches.append((d.mean().item(), i.mean().item()))
    print(f'\nOutline of the fracture, {len(dice)} fractured test images')
    print('  Dice {:.4f}, IoU {:.4f}, averaged over batches of four as in the coursework'.format(*np.mean(batches, 0)))
    print(f'  Dice {np.mean(dice):.4f}, IoU {np.mean(iou):.4f}, averaged over images')
    print(f'  images where the outline misses the fracture completely: {sum(d < 0.01 for d in dice)}')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--data', type=Path, default=ROOT / 'data/FracAtlas')
    a.add_argument('--classifier', type=Path, default=ROOT / 'notebooks/multitask_classifier.pth')
    a.add_argument('--segmenter', type=Path, default=ROOT / 'notebooks/fracture_segmenter_v5_best.pth')
    main(a.parse_args())
