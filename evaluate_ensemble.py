"""Second version of the classifier: chooses its limits on the validation part, then measures it once on the test part.

    python evaluate_ensemble.py choose notebooks/reader-*.pth
    python evaluate_ensemble.py test
    python evaluate_ensemble.py treated
    python evaluate_ensemble.py near

`choose` puts the readers into one file, notebooks/fracture_ensemble.pth, and writes results/limits.json. `test` changes
nothing: it compares that file with the coursework classifier on the same images. `treated` counts its answers again for
the test fractures that are already in a cast or a splint or held by metal: the model may know those instead of the break. `near` leaves
out the test images that may still show a person from the training part.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import ROOT, auc, split
from make_splits import neighbours
from src.dataset import FracAtlasDataset
from src.ensemble import Ensemble, limits, verdict
from src.pipeline import CascadePipeline

FOUND = 0.95  # share of the validation fractures that must not be called healthy
QUIET = 0.97  # share of the healthy validation images that must not be called broken
ENSEMBLE, COURSEWORK = ROOT / 'notebooks/fracture_ensemble.pth', ROOT / 'notebooks/multitask_classifier.pth'


def fit(p, broken) -> tuple:
    """Platt scaling: the line through log-odds that turns the average answer into an honest probability."""
    x, y = np.log(p / (1 - p)), broken.astype(float)
    X, w = np.column_stack([x, np.ones_like(x)]), np.zeros(2)
    loss = lambda w: np.logaddexp(0, np.where(y == 1, -1, 1) * (X @ w)).mean() + 1e-6 * (w @ w)
    for _ in range(50):  # Newton's method, the step is halved until the loss falls
        q = 1 / (1 + np.exp(-X @ w))
        step = np.linalg.solve(X.T @ (X * (q * (1 - q))[:, None]) / len(y) + 2e-6 * np.eye(2), X.T @ (q - y) / len(y) + 2e-6 * w)
        while loss(w - step) > loss(w) and np.abs(step).max() > 1e-12:
            step /= 2
        w = w - step
    return float(w[0]), float(w[1])


def choose_limits(p, broken) -> tuple:
    """The highest lower limit and the lowest upper limit, in steps of 0.0001, that keep the two promises above on these images."""
    sick, well = np.sort(p[broken]), np.sort(p[~broken])
    low = sick[int(np.floor((1 - FOUND) * len(sick) + 1e-9))]
    high = np.nextafter(well[int(np.ceil(QUIET * len(well) - 1e-9)) - 1], 1)
    low, high = np.floor(low * 1e4) / 1e4, np.ceil(high * 1e4) / 1e4  # outwards: rounding must not break a promise
    return round(float(low), 4), round(float(max(low, high)), 4)


def shares(p, broken, low, high) -> dict:
    said = np.array([verdict(x, low, high) for x in p])
    return {'found or not sure': (said[broken] != 'healthy').mean(), 'found': (said[broken] == 'fracture').mean(),
            'missed': (said[broken] == 'healthy').mean(), 'healthy called healthy': (said[~broken] == 'healthy').mean(),
            'healthy called broken': (said[~broken] == 'fracture').mean(), 'not sure': (said == 'unsure').mean(),
            'right when sure': ((said == 'fracture') == broken)[said != 'unsure'].mean() if (said != 'unsure').any() else float('nan'),
            'AUC': auc(p[broken], p[~broken]), 'Brier': ((p - broken) ** 2).mean(), 'calibration error': calibration(p, broken)}


def calibration(p, broken, bins=8) -> float:
    """Expected calibration error over equally filled bins: how far the promised share is from the real one."""
    groups = [g for g in np.array_split(np.argsort(p, kind='stable'), bins) if len(g)]
    return float(sum(len(g) * abs(p[g].mean() - broken[g].mean()) for g in groups) / len(p))


def intervals(p, broken, low, high, times=5000) -> dict:
    """95% bootstrap interval of every share: the images are drawn again with replacement."""
    rng, rows = np.random.default_rng(0), []
    while len(rows) < times:
        i = rng.integers(0, len(p), len(p))
        if 0 < broken[i].sum() < len(i):
            rows.append(shares(p[i], broken[i], low, high))
    return {k: np.nanpercentile([r[k] for r in rows], [2.5, 97.5]) for k in rows[0]}


@torch.no_grad()
def ask(model, images, device) -> tuple:
    model.to(device).eval()
    p, bones = zip(*(model(torch.from_numpy(image).to(device)) for image, *_ in images))
    return torch.cat(p).double().cpu().numpy(), torch.stack(bones).cpu().numpy()


@torch.no_grad()
def ask_coursework(images, device) -> np.ndarray:
    model = CascadePipeline(COURSEWORK, device=device)
    return np.array([torch.sigmoid(model.classifier(model._t_cls(image=x)['image'][None].to(device))[1]).item() for x, *_ in images])


def choose(a, device):
    states = [torch.load(f, map_location='cpu', weights_only=True) for f in a.readers]
    model = Ensemble(a.backbone, a.size, len(states))
    for reader, state in zip(model.readers, states):
        reader.load_state_dict(state)
    images = split(a.data, 'valid', None)
    broken = images.data_frame['fractured'].to_numpy() == 1
    raw, _ = ask(model, images, device)
    scale, shift = fit(raw, broken)
    p = 1 / (1 + np.exp(-(np.log(raw / (1 - raw)) * scale + shift)))
    low, high = choose_limits(p, broken)
    model.settings.update(scale=scale, shift=shift)
    model.save(ENSEMBLE)
    part = shares(p, broken, low, high)
    (ROOT / 'results/limits.json').write_text(json.dumps({
        'low': low, 'high': high, 'chosen_on': f'{len(p)} validation images, {int(broken.sum())} of them fractured',
        'rule': f'at least {FOUND:.0%} of the fractures at or above low, at least {QUIET:.0%} of the healthy images below high',
        'on_validation': {k: round(float(v), 4) for k, v in part.items()}}, indent=2) + '\n', 'utf-8', newline='\n')
    print(f'{len(states)} readers, raw AUC {auc(raw[broken], raw[~broken]):.3f}, scale {scale:.3f}, shift {shift:.3f}')
    print(f'low {low}, high {high}', *(f'  {k}: {v:.3f}' for k, v in part.items()), sep='\n')


def test(a, device):
    images, at = split(a.data, 'test', None), limits()
    table = images.data_frame
    broken = table['fractured'].to_numpy() == 1
    new, _ = ask(Ensemble.load(ENSEMBLE), images, device)
    old = ask_coursework(images, device)
    # The coursework answers are not rounded: most of them would become exactly 1, and their order, the AUC, would be lost.
    pd.DataFrame({'image_id': table['image_id'], 'fractured': table['fractured'], 'coursework': old, 'new': new.round(6),
                  'verdict': [verdict(x, at['low'], at['high']) for x in new]}).to_csv(ROOT / 'results/test_predictions.csv', index=False, lineterminator='\n')

    print(f'{len(new)} test images, {int(broken.sum())} of them fractured. Limits {at["low"]} and {at["high"]}, chosen on the validation part.')
    print('In brackets: 95% bootstrap interval, 5000 draws of the images.\n')
    print(f'{"":24}{"coursework":>24}{"second version":>24}')
    columns = [(shares(p, broken, *lim), intervals(p, broken, *lim)) for p, lim in ((old, (0.5, 0.5)), (new, (at['low'], at['high'])))]
    (ROOT / 'results/test_summary.json').write_text(json.dumps({name: {k: [round(float(x), 4) for x in (s[k], *i[k])] for k in s}
                                                                for name, (s, i) in zip(('old', 'new'), columns)}, indent=1) + '\n', 'utf-8', newline='\n')
    for k in columns[0][0]:
        show = (lambda v: f'{v:.3f}') if k in ('AUC', 'Brier', 'calibration error') else (lambda v: f'{v:.1%}')
        print(f'{k:24}' + ''.join(f'{show(s[k]) + " (" + show(i[k][0]) + " to " + show(i[k][1]) + ")":>28}' for s, i in columns))
    said = np.array([verdict(x, at['low'], at['high']) for x in new])
    print('\nSecond version, images:')
    for name, group in (('fractured', broken), ('healthy', ~broken)):
        print(f'  {name:10}' + ', '.join(f'{v} {int((said[group] == v).sum())}' for v in ('fracture', 'unsure', 'healthy')) + f', of {int(group.sum())}')
    print('\nPromised and real share of fractures, images in groups of equal size:')
    for g in np.array_split(np.argsort(new, kind='stable'), 8):
        print(f'  {new[g].min():.3f} to {new[g].max():.3f}: promised {new[g].mean():.3f}, real {broken[g].mean():.3f}')


def treated():
    """Reads results/test_predictions.csv and results/treated.csv, a list made by eye and not by a doctor."""
    table = pd.read_csv(ROOT / 'results/test_predictions.csv')
    broken, helped = table['fractured'] == 1, table['image_id'].isin(pd.read_csv(ROOT / 'results/treated.csv')['image_id'])
    for name, group in (('in a cast, a splint or with metal', broken & helped), ('without them', broken & ~helped)):
        said = table['verdict'][group]
        print(f'{int(group.sum())} test fractures {name}: ' + ', '.join(f'{v} {int((said == v).sum())}' for v in ('fracture', 'unsure', 'healthy'))
              + f', AUC against the healthy images {auc(table["new"][group], table["new"][~broken]):.3f}')


def near(root: Path):
    """make_splits.py removes neighbours with exactly the same labels of the body. Here one common part is enough."""
    table, labels = (pd.read_csv(p).set_index('image_id') for p in (ROOT / 'results/test_predictions.csv', root / 'dataset.csv'))
    body = labels[FracAtlasDataset.BONE_CLASSES].apply(tuple, axis=1)
    found = neighbours(table.index, pd.read_csv(ROOT / 'splits/train.csv')['image_id'], body, shared=True)
    print(f'Test images with a close number and a common part of the body in train: {len(found)} of {len(table)}, {int(table["fractured"][found].sum())} of them fractured')
    for name, group in (('all of them', table), ('without these', table.drop(found))):
        broken = group['fractured'] == 1
        print(f'AUC of the second version, {name}: {auc(group["new"][broken], group["new"][~broken]):.3f} ({int(broken.sum())} fractured, {int((~broken).sum())} healthy)')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('step', choices=['choose', 'test', 'treated', 'near'])
    a.add_argument('readers', nargs='*', type=Path)
    a.add_argument('--data', type=Path, default=ROOT / 'data/FracAtlas')
    a.add_argument('--backbone', default='tf_efficientnet_b2.ns_jft_in1k')
    a.add_argument('--size', type=int, default=384)
    a = a.parse_args()
    if a.step == 'treated':
        treated()
    elif a.step == 'near':
        near(a.data)
    else:
        (choose if a.step == 'choose' else test)(a, torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
