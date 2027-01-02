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

from src.dataset import FracAtlasDataset, read_image

PARTS = ('train', 'valid', 'test')
# Pictures that differ in no more bits are the same picture saved twice: of 256 for the whole one, of 256 for its upper
# half. The half finds copies whose lower part is too damaged for the first limit. In FracAtlas the upper halves of
# those differ in 0 to 2 bits, and of the closest two different pictures in 4.
COPY = 10, 2
# FracAtlas does not say which images show the same person, but its numbers give it away: the front and the side view of
# one foot are often 1823 and 1824, and the arm in 1831 wears the same bracelet in 1833. Images of the same part of the
# body whose numbers differ by no more than this are treated as one person.
NEAR = 3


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


def neighbours(names, among, body, shared=False) -> list:
    """Which of `names` probably show a person who is also in `among`: a close number and exactly the same labels of the
    body. With `shared` one common part of the body is enough. That finds the ones the split has left in: evaluate_ensemble.py near."""
    number = lambda n: int(''.join(filter(str.isdigit, n)))
    # The label after the four parts of the body, `mixed`, only says that there are several of them.
    parts = (lambda n: [i for i, x in enumerate(body[n][:4]) if x]) if shared else lambda n: [body[n]]
    taken = {(number(n) + i, p) for n in among for p in parts(n) for i in range(-NEAR, NEAR + 1)}
    return [n for n in names if any((number(n), p) in taken for p in parts(n))]


def deal(healthy: list, sizes: dict, seed: int = 0) -> dict:
    """Shuffles healthy images and cuts them in the proportion of `sizes`."""
    order = np.random.default_rng(seed).permutation(sorted(healthy)).tolist()
    ends = np.round(np.cumsum([sizes[p] for p in PARTS]) / sum(sizes.values()) * len(order)).astype(int)
    return {p: order[a:b] for p, a, b in zip(PARTS, [0, *ends], ends)}


def main(root: Path, out: Path):
    table = pd.read_csv(root / 'dataset.csv').set_index('image_id')
    labels, body = table['fractured'], table[FracAtlasDataset.BONE_CLASSES].apply(tuple, axis=1)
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
    # Neither a copy nor another image of the same person may sit on both sides. The test part stays whole.
    for what, found in (('Copies', lambda names, among: copies(prints, names, among)),
                        ('Neighbours', lambda names, among: neighbours(names, among, body))):
        if what == 'Neighbours':
            shared = neighbours(new['test'], new['train'], body)
            print(f'Test images with a neighbour in train, the first split with healthy images: {len(shared)} of {len(new["test"])}, healthy {int((labels[shared] == 0).sum())} of {len(healthy["test"])}')
        for p, later in (('valid', ('test',)), ('train', ('valid', 'test'))):
            drop = set(found(new[p], [n for q in later for n in new[q]]))
            new[p] = [n for n in new[p] if n not in drop]
            print(f'{what} removed from {p}: {len(drop)}')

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
