"""Trains one reader of the second classifier. The coursework one stays in train_classifier.py.

    python train_ensemble.py --cache data/cache --data data/FracAtlas --prepare
    python train_ensemble.py --cache data/cache --seed 0 --out notebooks/reader-0.pth

--prepare shrinks every image once, so that training does not wait for the disk. Only the train and valid parts are
read here. A finished --out is not trained again, so an interrupted series continues with the same commands.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from evaluate import ROOT, auc, split
from src.dataset import make_masks
from src.ensemble import Reader, shrink

STORED = 512


def prepare(data: Path, cache: Path):
    if not (data / 'masks').is_dir():
        print(f'Masks drawn: {make_masks(data)}')
    cache.mkdir(parents=True, exist_ok=True)
    for part in ('train', 'valid'):
        images = split(data, part, None)
        grey = np.zeros((len(images), STORED, STORED), np.uint8)
        place = np.zeros((len(images), STORED // 4, STORED // 4), np.uint8)
        labels = np.zeros((len(images), 6), np.float32)
        for i, (image, bone, fracture, mask) in enumerate(images):
            grey[i] = (shrink(torch.from_numpy(image), STORED)[0, 0] * 255).round().clamp(0, 255).byte().numpy()
            if mask.any():
                place[i] = F.adaptive_max_pool2d(torch.from_numpy(mask)[None, None], STORED // 4)[0, 0].numpy() * 255
            labels[i] = [*bone, fracture]
        for name, x in (('grey', grey), ('place', place), ('labels', labels)):
            np.save(cache / f'{part}-{name}.npy', x)
        print(f'{part}: {len(images)}', flush=True)


def read(cache: Path, part: str, device):
    grey, place, labels = (np.load(cache / f'{part}-{n}.npy', mmap_mode='r') for n in ('grey', 'place', 'labels'))

    def batch(index):
        index = np.sort(index)
        send = lambda x: torch.from_numpy(np.array(x[index])).to(device, non_blocking=True)
        return send(grey)[:, None].float() / 255, send(place)[:, None].float() / 255, send(labels)
    return len(grey), np.array(labels[:, 5]) > 0.5, batch


def change(x, place, size: int):
    """Turns, moves, stretches and mirrors a batch, changes the light, and hides a corner now and then."""
    n, r = len(x), lambda low, high: torch.empty(len(x), device=x.device).uniform_(low, high)
    angle, zoom, stretch = r(-0.4, 0.4), torch.exp(r(-0.22, 0.18)), torch.exp(r(-0.1, 0.1))
    mirror = torch.where(r(0, 1) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack([torch.stack([cos * zoom * stretch * mirror, -sin * zoom, r(-0.1, 0.1)], 1),
                         torch.stack([sin * zoom * stretch * mirror, cos * zoom, r(-0.1, 0.1)], 1)], 1)
    x = F.interpolate(x, (size * 9 // 8,) * 2, mode='bilinear', align_corners=False, antialias=True)
    x = F.grid_sample(x, F.affine_grid(theta, (n, 1, size, size), align_corners=False), align_corners=False)
    place = F.grid_sample(place, F.affine_grid(theta, (n, 1, STORED // 4, STORED // 4), align_corners=False), align_corners=False)
    one = lambda v: v[:, None, None, None]
    x = x.clamp(1e-4, 1) ** one(torch.exp(r(-0.35, 0.35)))
    x = x * one(torch.exp(r(-0.25, 0.25))) + one(r(-0.1, 0.1)) + torch.randn_like(x) * one(r(0, 0.03))
    line = (torch.arange(size, device=x.device) + 0.5) / size
    hide = ((line[None] - r(0, 1)[:, None]).abs() < r(0, 0.12)[:, None])
    down = ((line[None] - r(0, 1)[:, None]).abs() < r(0, 0.12)[:, None])
    hidden = (hide[:, None, None] & down[:, None, :, None]) & one(r(0, 1) < 0.3)
    return x.masked_fill(hidden, 0.0), place * (1 - F.interpolate(hidden.float(), place.shape[2:]))


def loss_of(said, labels, place, aux: float):
    bone, fracture, where = said
    loss = F.binary_cross_entropy_with_logits(fracture[:, 0], labels[:, 5] * 0.94 + 0.03) * 2
    loss = loss + F.binary_cross_entropy_with_logits(bone, labels[:, :5]) * 0.5
    if aux:  # the radiologists' outlines tell the network where to look
        truth = (F.adaptive_max_pool2d(place, where.shape[2:]) > 0.4).float()
        loss = loss + aux * F.binary_cross_entropy_with_logits(where, truth, pos_weight=torch.tensor(8.0, device=place.device))
    return loss


@torch.no_grad()
def answers(model, count: int, batch, size: int) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, count, 16):
        x, _, _ = batch(np.arange(i, min(i + 16, count)))
        x = F.interpolate(x, (size, size), mode='bilinear', align_corners=False, antialias=True)
        with torch.autocast(x.device.type, enabled=x.device.type == 'cuda'):
            out.append(torch.sigmoid(model(x)[1][:, 0].float()).cpu())
    return torch.cat(out).numpy()


def main(a):
    if a.out.exists():
        return print(f'{a.out.name} is already trained')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    count, broken, batch = read(a.cache, 'train', device)
    valid_count, valid_broken, valid_batch = read(a.cache, 'valid', device)
    model = Reader(a.backbone, pretrained=not a.scratch).to(device, memory_format=torch.channels_last)
    kept = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.995), use_buffers=True)
    fresh = [p for n, p in model.named_parameters() if not n.startswith('body.')]
    optimizer = torch.optim.AdamW([{'params': model.body.parameters(), 'lr': a.lr}, {'params': fresh, 'lr': a.lr * 5}], weight_decay=0.02)
    steps = count // a.batch
    total, warm = steps * a.epochs, steps
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * i / total))))
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')
    # Every third image in a batch is a broken bone, in the train part it is every sixth.
    weight = np.where(broken, (1 / 3) / broken.sum(), (2 / 3) / (~broken).sum())
    print(f'{a.backbone}, {a.size} px, seed {a.seed}, aux {a.aux}: {count} images to train, {valid_count} to validate, {device.type}', flush=True)

    rows = []
    for epoch in range(1, a.epochs + 1):
        start, sum_loss = time.time(), 0.0
        model.train()
        for index in rng.choice(count, (steps, a.batch), p=weight):
            x, place, labels = batch(index)
            x, place = change(x, place, a.size)
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                said = model(x.contiguous(memory_format=torch.channels_last))
            loss = loss_of([s.float() for s in said], labels, place, a.aux)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            kept.update_parameters(model)
            sum_loss += loss.item()
            if a.steps and len(rows) == 0 and schedule.last_epoch >= a.steps:
                break
        p = answers(kept, valid_count, valid_batch, a.size)
        rows.append({'backbone': a.backbone, 'size': a.size, 'aux': a.aux, 'seed': a.seed, 'epoch': epoch, 'train_loss': round(sum_loss / steps, 4),
                     'valid_auc': round(auc(p[valid_broken], p[~valid_broken]), 4), 'seconds': round(time.time() - start)})
        memory = torch.cuda.max_memory_reserved() / 2**30 if device.type == 'cuda' else 0
        print(*(f'{k} {v}' for k, v in rows[-1].items() if k not in ('backbone', 'size', 'aux')), f'memory {memory:.2f} GB', flush=True)
        if a.steps:
            return

    # The last epoch is kept, not the best one: picking an epoch by the validation part would flatter that part.
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out.with_suffix('.valid.npy'), p)
    if a.log:
        new = not a.log.exists()
        with a.log.open('a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, rows[0], lineterminator='\n')
            w.writeheader() if new else None
            w.writerows(rows)
    torch.save(kept.module.state_dict(), a.out)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--data', type=Path, default=ROOT / 'data/FracAtlas')
    a.add_argument('--cache', type=Path, default=ROOT / 'data/cache')
    a.add_argument('--prepare', action='store_true', help='shrink the images and stop')
    a.add_argument('--backbone', default='tf_efficientnet_b2.ns_jft_in1k')
    a.add_argument('--size', type=int, default=384)
    a.add_argument('--epochs', type=int, default=12)
    a.add_argument('--batch', type=int, default=24)
    a.add_argument('--lr', type=float, default=4e-4)
    a.add_argument('--aux', type=float, default=1.0, help='weight of the outlines in the loss, 0 to leave them out')
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--scratch', action='store_true', help='without weights from ImageNet')
    a.add_argument('--steps', type=int, default=0, help='stop after so many steps: to try memory and speed')
    a.add_argument('--out', type=Path, default=ROOT / 'notebooks/reader-0.pth')
    a.add_argument('--log', type=Path, help='CSV to add the epochs to')
    a = a.parse_args()
    prepare(a.data, a.cache) if a.prepare else main(a)
