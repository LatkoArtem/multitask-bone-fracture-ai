"""Splits all of FracAtlas, healthy images included, into splits/train.csv, valid.csv and test.csv.

The split that comes with FracAtlas ("Fracture Split") lists only fractured images. That is enough to learn where
a fracture is, but not to tell a broken bone from a healthy one. Here the fractured images stay where they were
and the healthy ones are dealt out in the same proportion.

    python make_splits.py --data data/FracAtlas
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.dataset import read_image

PARTS = ('train', 'valid', 'test')
# Pictures that differ in no more bits are the same picture saved twice: of 256 for the whole one, of 256 for its upper
# half. The half finds copies whose lower part is too damaged for the first limit. In FracAtlas the upper halves of
# those differ in 0 to 2 bits, and of the closest two different pictures in 4.
COPY = 10, 2


def fingerprint(path) -> np.ndarray:
    """2 x 256 bits, for the whole picture and for its upper half: is each of 16 x 16 places darker than its right
    neighbour. Survives saving as JPEG again."""
    image = read_image(path, cv2.IMREAD_GRAYSCALE)
    small = [cv2.resize(x, (17, 16), interpolation=cv2.INTER_AREA) for x in (image, image[:len(image) // 2])]
    return np.array([(x[:, 1:] > x[:, :-1]).ravel() for x in small])


def copies(prints: dict, names, among) -> list:
    """Which of `names` have a copy in `among`."""
    if not len(among):
        return []
    pool = np.array([prints[n] for n in among])
    return [n for n in names if ((pool != prints[n]).sum(2) <= COPY).any()]


def deal(healthy: list, sizes: dict, seed: int = 0) -> dict:
    """Shuffles healthy images and cuts them in the proportion of `sizes`."""
    order = np.random.default_rng(seed).permutation(sorted(healthy)).tolist()
    ends = np.round(np.cumsum([sizes[p] for p in PARTS]) / sum(sizes.values()) * len(order)).astype(int)
    return {p: order[a:b] for p, a, b in zip(PARTS, [0, *ends], ends)}


def main(root: Path, out: Path):
    labels = pd.read_csv(root / 'dataset.csv').set_index('image_id')['fractured']
    official = {p: pd.read_csv(root / f'Utilities/Fracture Split/{p}.csv')['image_id'].tolist() for p in PARTS}
    print('The split that comes with FracAtlas:')
    for p in PARTS:
        print(f'  {p:5}  {int(labels[official[p]].sum()):4} fractured  {int((labels[official[p]] == 0).sum()):4} healthy')

    prints, broken = {}, []
    for name, fractured in labels.items():
        try:
            prints[name] = fingerprint(root / 'images' / ('Fractured' if fractured else 'Non_fractured') / name)
        except ValueError:
            broken.append(name)
    print(f'Files that cannot be opened: {len(broken)}')

    print('Fractured images that are in two parts at once:')
    for a, b in (('valid', 'train'), ('test', 'train'), ('test', 'valid')):
        print(f'  {a} and {b}: {len(copies(prints, official[a], official[b]))} of {len(official[a])}')

    healthy = deal([n for n in prints if labels[n] == 0], {p: len(official[p]) for p in PARTS})
    new = {p: official[p] + healthy[p] for p in PARTS}
    # A copy may not sit on both sides. The test part is the most valuable one and stays whole.
    for p, later in (('train', new['valid'] + new['test']), ('valid', new['test'])):
        drop = set(copies(prints, new[p], later))
        new[p] = [n for n in new[p] if n not in drop]
        print(f'Copies removed from {p}: {len(drop)}')

    out.mkdir(exist_ok=True)
    print('The split with healthy images:')
    for p in PARTS:
        pd.DataFrame({'image_id': sorted(new[p])}).to_csv(out / f'{p}.csv', index=False, lineterminator='\n')
        print(f'  {p:5}  {int(labels[new[p]].sum()):4} fractured  {int((labels[new[p]] == 0).sum()):4} healthy')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--data', type=Path, default=Path('data/FracAtlas'))
    a.add_argument('--out', type=Path, default=Path('splits'))
    a = a.parse_args()
    main(a.data, a.out)
