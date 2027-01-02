"""Collects what the web page shows: images of the test part, the numbers of the test run and the outlines drawn by people.

    python make_demo.py --data data/FracAtlas

The images are copied as they are. FracAtlas is under CC BY 4.0, the page and the README name its authors.
"""
import argparse
import gzip
import json
import shutil
from pathlib import Path

import pandas as pd

from evaluate import ROOT
from src import FracAtlasDataset
from src.dataset import read_image
from src.ensemble import limits

WEB = ROOT / 'web'
# The first one opens with the page. Chosen by hand to show every kind of answer, mistakes of the second version too.
CASES = [939, 3685, 3383, 3308, 3509, 3055, 3017, 3703, 533, 3342, 2230, 867, 1254, 3520]


def main(root: Path):
    table = pd.read_csv(ROOT / 'results/test_predictions.csv').set_index('image_id')
    labels = pd.read_csv(root / 'dataset.csv').set_index('image_id')
    polygons = {x['filename']: x['regions'] for x in json.loads((root / 'Annotations/VGG JSON/VGG_fracture_masks.json').read_text('utf-8')).values()}
    folder = WEB / 'public/cases'
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    cases = []
    for number in CASES:
        name = f'IMG{number:07}.jpg'
        source = root / 'images' / ('Fractured' if labels.fractured[name] else 'Non_fractured') / name
        shutil.copyfile(source, folder / name)
        h, w = read_image(source).shape[:2]
        regions = polygons.get(name, [])
        shapes = [r['shape_attributes'] for r in (regions.values() if isinstance(regions, dict) else regions)]
        cases.append({'id': name[:-4], 'part': next((p for p in ('mixed', *FracAtlasDataset.BONE_CLASSES) if labels[p][name]), 'mixed'), 'fractured': int(labels.fractured[name]),
                      'w': w, 'h': h, 'old': float(table.coursework[name]), 'new': float(table.new[name]),
                      'polygons': [list(zip(s['all_points_x'], s['all_points_y'])) for s in shapes if s.get('name') == 'polygon']})
    models = {p.stem: p for p in (WEB / 'public/models').glob('*.onnx')}
    # What a visitor really downloads: GitHub Pages sends the models and the engine that runs them compressed, with level 5.
    sent = {name: len(gzip.compress(p.read_bytes(), 5)) for name, p in (*models.items(), ('engine', WEB / 'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm'))}
    at = limits()
    (WEB / 'src/data.json').write_text(json.dumps({
        'limits': {'low': at['low'], 'high': at['high']}, 'sizes': {name: p.stat().st_size for name, p in models.items()},
        'sent': sent, 'cases': cases, 'table': json.loads((ROOT / 'results/test_summary.json').read_text('utf-8')),
        'treated': [n[:-4] for n in pd.read_csv(ROOT / 'results/treated.csv')['image_id']],
        'all': [{'id': n[:-4], 'fractured': int(r.fractured), 'old': r.coursework, 'new': r.new} for n, r in table.iterrows()]}, separators=(',', ':')) + '\n', 'utf-8', newline='\n')
    print(f'{len(cases)} images, {len(table)} answers')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--data', type=Path, default=ROOT / 'data/FracAtlas')
    main(a.parse_args().data)
