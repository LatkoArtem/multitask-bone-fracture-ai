"""Trains the classifier again the way the coursework did, this time with healthy images.

The network, the augmentations, the loss and the settings in configs/config.yaml are the same. Two things differ:
the images come from splits/, and the best epoch on the validation part is kept instead of the last one.

    python train_classifier.py --data data/FracAtlas
"""
import argparse
import csv
import time
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from evaluate import ROOT, auc, classify, split
from src import MultiTaskClassifier, get_train_transforms, get_valid_transforms


class MultiTaskLoss(nn.Module):
    """Bone type and fracture together, a missed fracture weighs twice as much. Copied from notebook cell 7."""

    def __init__(self, lambda_bone=1.0, lambda_fracture=2.0):
        super().__init__()
        self.lambda_bone, self.lambda_fracture = lambda_bone, lambda_fracture
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, said_bone, bone, said_fracture, fracture):
        return self.lambda_bone * self.bce(said_bone, bone) + self.lambda_fracture * self.bce(said_fracture, fracture)


def main(a):
    settings = yaml.safe_load((ROOT / 'configs/config.yaml').read_text('utf-8'))['classifier']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(a.seed)
    train, valid = split(a.data, 'train', get_train_transforms()), split(a.data, 'valid', get_valid_transforms())
    train.transform.set_random_seed(a.seed)
    loader = DataLoader(train, batch_size=settings['batch_size'], shuffle=True)
    model = MultiTaskClassifier().to(device)
    loss_of = MultiTaskLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    print(f'{len(train)} images to train, {len(valid)} to validate, seed {a.seed}, {device.type}', flush=True)

    rows = []
    for epoch in range(1, settings['num_epochs'] + 1):
        start, total = time.time(), 0.0
        model.train()
        for image, bone, fracture, _ in loader:
            optimizer.zero_grad()
            loss = loss_of(*(x for pair in zip(model(image.to(device)), (bone.to(device), fracture.to(device))) for x in pair))
            loss.backward()
            optimizer.step()
            total += loss.item()
        model.eval()
        p, broken, _, _ = classify(model, valid, device)
        seconds = round(time.time() - start)
        rows.append({'seed': a.seed, 'epoch': epoch, 'train_loss': round(total / len(loader), 4), 'valid_auc': round(auc(p[broken], p[~broken]), 4),
                     'valid_found': round(float((p[broken] > 0.5).mean()), 4), 'valid_false_alarms': round(float((p[~broken] > 0.5).mean()), 4), 'seconds': seconds})
        best = rows[-1]['valid_auc'] == max(r['valid_auc'] for r in rows)
        if best:
            torch.save(model.state_dict(), a.out)
        print(*(f'{k} {v}' for k, v in rows[-1].items()), '(kept)' if best else '', flush=True)

    if a.log:
        new = not a.log.exists()
        with a.log.open('a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, rows[0], lineterminator='\n')
            if new:
                w.writeheader()
            w.writerows(rows)
    print(f'Saved {a.out.name}')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--data', type=Path, default=ROOT / 'data/FracAtlas')
    a.add_argument('--out', type=Path, default=ROOT / 'notebooks/classifier_with_healthy.pth')
    a.add_argument('--log', type=Path, help='CSV to add the epochs to')
    a.add_argument('--seed', type=int, default=0)
    main(a.parse_args())
