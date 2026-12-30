"""No weights, no dataset, no network: the models are random, the images are invented, the notebook's own cells are the reference."""
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app
import download
import evaluate
import make_splits
import train_classifier
from draw_examples import draw_bone
from src import (CascadePipeline, FracAtlasDataset, FractureSegmenter, MultiTaskClassifier, get_segmenter_valid_transforms,
                 get_valid_transforms)
from src.dataset import make_masks

CPU = torch.device('cpu')
CELLS = [''.join(c['source']) for c in json.loads((ROOT / 'notebooks/exploration_main.ipynb').read_text('utf-8'))['cells']]


def notebook(*numbers, **names):
    """Runs cells of the original notebook as they are and returns what they defined."""
    # Plots and metrics are not compared here, so the tests do not need the notebook's extra packages.
    unused = ('import segmentation_models_pytorch', 'import matplotlib', 'from sklearn')
    for n in (1, *numbers):
        code = '\n'.join(line for line in CELLS[n].split('\n') if not line.startswith(unused))
        exec(compile(code, f'cell {n}', 'exec'), names)
    return names


@pytest.fixture(scope='module')
def pipeline():
    torch.manual_seed(0)
    return CascadePipeline(device=CPU)


@pytest.fixture
def answers(pipeline, monkeypatch):
    """Makes the classifier give chosen probabilities and counts how often the segmenter runs."""
    calls = []
    real = pipeline.segmenter.forward
    monkeypatch.setattr(pipeline.segmenter, 'forward', lambda x: calls.append(tuple(x.shape)) or real(x))

    def set_to(fracture, bones=(0.9, 0.1, 0.1, 0.1, 0.1)):
        logit = lambda p: torch.logit(torch.tensor([p], dtype=torch.float64))
        monkeypatch.setattr(pipeline.classifier, 'forward', lambda x: (logit(list(bones)), logit([fracture])))
        return calls
    return set_to


@pytest.fixture
def atlas(tmp_path):
    """A tiny FracAtlas: eight fractured and eight healthy pictures with the same folders and columns."""
    root = tmp_path / 'multitask-bone-fracture-ai/data/FracAtlas'
    for d in ('images/Fractured', 'images/Non_fractured', 'Annotations/VGG JSON', 'Utilities/Fracture Split'):
        (root / d).mkdir(parents=True)
    rng, rows, polygons = np.random.default_rng(1), [], {}
    for i in range(16):
        broken, name = i < 8, f'IMG{i:07}.jpg'
        picture = cv2.resize(rng.integers(0, 255, (12, 9), np.uint8), (90, 120), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(root / f"images/{'Fractured' if broken else 'Non_fractured'}/{name}"), picture)
        rows.append({'image_id': name, 'hand': i % 2, 'leg': 1 - i % 2, 'hip': 0, 'shoulder': 0, 'mixed': 0, 'fractured': int(broken)})
        if broken:
            shape = {'name': 'polygon', 'all_points_x': [10, 40 + i, 30], 'all_points_y': [20, 30, 80 + i]}
            regions = [{'shape_attributes': shape}]
            polygons[name] = {'filename': name, 'regions': regions if i % 2 else {'0': regions[0]}}
    pd.DataFrame(rows).to_csv(root / 'dataset.csv', index=False)
    (root / 'Annotations/VGG JSON/VGG_fracture_masks.json').write_text(json.dumps(polygons))
    for part, ids in (('train', range(4)), ('valid', (4, 5)), ('test', (6, 7))):
        pd.DataFrame({'image_id': [f'IMG{i:07}.jpg' for i in ids]}).to_csv(root / f'Utilities/Fracture Split/{part}.csv', index=False)
    return root


# ── models and the cascade ────────────────────────────────────────────────
def test_model_outputs():
    x = torch.zeros(2, 3, 64, 64)
    bone, fracture = MultiTaskClassifier(pretrained=False).eval()(x)
    assert bone.shape == (2, 5) and fracture.shape == (2, 1)
    assert FractureSegmenter(pretrained=False).eval()(x).shape == (2, 1, 64, 64)


def test_segmenter_runs_only_for_a_suspected_fracture(pipeline, answers):
    image = draw_bone(True)[:300, :200]
    calls = answers(0.49)
    r = pipeline.predict(image)
    assert calls == [] and r['mask'] is None and not r['is_fractured']
    answers(0.51)
    r = pipeline.predict(image)
    assert calls == [(1, 3, 512, 512)] and r['is_fractured']
    assert r['mask'].shape == (300, 200) and set(np.unique(r['mask'])) <= {0, 1}


def test_threshold_is_a_strict_limit(pipeline, answers):
    calls = answers(0.5)
    assert not pipeline.predict(draw_bone(False), threshold=0.5)['is_fractured'] and calls == []
    assert pipeline.predict(draw_bone(False), threshold=0.4)['is_fractured'] and len(calls) == 1


def test_pixel_is_marked_above_a_half(pipeline, answers, monkeypatch):
    answers(0.9)
    p = torch.full((1, 1, 512, 512), 0.4)
    p[..., :256] = 0.6
    monkeypatch.setattr(pipeline.segmenter, 'forward', lambda x: torch.logit(p))
    mask = pipeline.predict(draw_bone(True))['mask']
    assert mask[:, :320].all() and not mask[:, 320:].any()


@pytest.mark.parametrize('bones, expected', [
    ((0.1, 0.9, 0.1, 0.1, 0.1), 'Leg'),
    ((0.8, 0.9, 0.1, 0.1, 0.2), 'Mixed (Hand, Leg)'),
    ((0.1, 0.2, 0.4, 0.1, 0.3), 'Hip'),
    ((0.1, 0.2, 0.3, 0.1, 0.9), 'Mixed'),
    ((0.1, 0.9, 0.1, 0.1, 0.9), 'Leg'),
])
def test_bone_type(pipeline, answers, bones, expected):
    answers(0.1, bones)
    r = pipeline.predict(draw_bone(False))
    assert r['bone_type'] == expected
    assert list(r['bone_probs'].values()) == pytest.approx(bones)


def test_checkpoints_are_loaded(tmp_path, pipeline):
    torch.manual_seed(5)
    c, s = MultiTaskClassifier(pretrained=False), FractureSegmenter(pretrained=False)
    torch.save(c.state_dict(), tmp_path / 'c.pth')
    torch.save(s.state_dict(), tmp_path / 's.pth')
    p = CascadePipeline(tmp_path / 'c.pth', tmp_path / 's.pth', CPU)
    assert p.trained and not pipeline.trained
    assert torch.equal(p.classifier.fracture_head.weight, c.fracture_head.weight)
    assert torch.equal(p.segmenter.model.segmentation_head[0].weight, s.model.segmentation_head[0].weight)
    assert not p.classifier.training and not p.segmenter.training


# ── data: the same as in the notebook ─────────────────────────────────────
def test_masks_are_the_same_as_in_the_notebook(atlas, monkeypatch):
    assert make_masks(atlas) == 8
    ours = {f.name: cv2.imread(str(f), 0) for f in (atlas / 'masks').iterdir()}
    (atlas.parents[1] / 'notebooks').mkdir()
    monkeypatch.chdir(atlas.parents[1] / 'notebooks')
    notebook(3)
    theirs = {f.name: cv2.imread(str(f), 0) for f in (atlas / 'masks').iterdir()}
    assert len(ours) == 8 and len(theirs) == 16  # the notebook also writes empty masks for healthy images
    for name, mask in theirs.items():
        assert np.array_equal(ours.get(name, np.zeros_like(mask)), mask)
    assert all(m.any() for m in ours.values())


def test_dataset_is_the_same_as_in_the_notebook(atlas):
    make_masks(atlas)
    args = (atlas / 'Utilities/Fracture Split/train.csv', atlas / 'dataset.csv', atlas / 'images', atlas / 'masks', get_valid_transforms())
    ours, theirs = FracAtlasDataset(*args), notebook(4)['FracAtlasDataset'](*args)
    assert len(ours) == len(theirs) == 4
    for a, b in zip(ours, theirs):
        assert all(torch.equal(x, y) for x, y in zip(a, b))
        assert a[2].item() == 1 and a[3].sum() > 0


def test_images_are_prepared_as_in_the_notebook(pipeline):
    names = notebook()
    exec(CELLS[14].split('# 1. ')[1].split('\n', 1)[1].split('# 2. ')[0], names)
    image = draw_bone(True)
    for ours, theirs in ((pipeline._t_cls, 'test_transform_cls'), (get_valid_transforms(), 'test_transform_cls'),
                         (pipeline._t_seg, 'test_transform_seg'), (get_segmenter_valid_transforms(), 'test_transform_seg')):
        assert torch.equal(ours(image=image)['image'], names[theirs](image=image)['image'])


def test_loss_is_the_same_as_in_the_notebook():
    args = torch.randn(4, 5), torch.ones(4, 5), torch.randn(4, 1), torch.zeros(4, 1)
    assert torch.equal(train_classifier.MultiTaskLoss()(*args), notebook(7)['MultiTaskLoss']()(*args))


def test_half_a_set_of_masks_is_not_used(atlas):
    image = atlas / 'images/Fractured/IMG0000005.jpg'
    good = image.read_bytes()
    image.write_bytes(b'not a picture')
    with pytest.raises(ValueError, match='not a readable image'):
        make_masks(atlas)
    assert not (atlas / 'masks').exists()  # evaluate.py draws them again when there is no such folder
    image.write_bytes(good)
    assert make_masks(atlas) == len(list((atlas / 'masks').iterdir())) == 8


# ── splits ────────────────────────────────────────────────────────────────
def test_copy_is_found_after_saving_again(atlas, tmp_path):
    first, second = (atlas / f'images/Fractured/IMG000000{i}.jpg' for i in (0, 1))
    again, damaged = tmp_path / 'again.jpg', tmp_path / 'damaged.jpg'
    picture = cv2.imread(str(first), 0)
    cv2.imwrite(str(again), picture, [cv2.IMWRITE_JPEG_QUALITY, 60])
    picture[len(picture) * 5 // 8:] = 128  # a file that breaks off is shown with a grey lower part
    cv2.imwrite(str(damaged), picture)
    prints = {p.stem: make_splits.fingerprint(p) for p in (first, second, again, damaged)}
    assert (prints[first.stem] != prints['damaged'])[0].sum() > make_splits.COPY[0]
    for copy in ('again', 'damaged'):
        assert make_splits.copies(prints, [first.stem, second.stem], [copy]) == [first.stem]
    prints['near'] = prints[first.stem].copy()
    prints['near'][0, :11] ^= True  # one bit more than the limits allow
    prints['near'][1, :3] ^= True
    assert make_splits.copies(prints, [first.stem], ['near']) == []


def test_split_keeps_copies_on_one_side(atlas, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(make_splits, 'NEAR', 0)  # all numbers of this tiny atlas are close
    folder = atlas / 'images/Fractured'
    (folder / 'IMG0000000.jpg').write_bytes((folder / 'IMG0000004.jpg').read_bytes())  # train repeats validation
    make_splits.main(atlas, tmp_path / 'splits')
    parts = {p: set(pd.read_csv(tmp_path / f'splits/{p}.csv')['image_id']) for p in make_splits.PARTS}
    assert 'IMG0000000.jpg' not in parts['train'] and 'IMG0000004.jpg' in parts['valid']
    assert [len(parts[p]) for p in make_splits.PARTS] == [7, 4, 4]
    assert 'valid and train: 1 of 2' in capsys.readouterr().out


def test_split_keeps_one_person_on_one_side(atlas, tmp_path, capsys):
    make_splits.main(atlas, tmp_path / 'splits')
    numbers = {p: [int(n[3:10]) for n in pd.read_csv(tmp_path / f'splits/{p}.csv')['image_id']] for p in make_splits.PARTS}
    assert len(numbers['test']) == 4 and len(numbers['train']) > 0  # the test part stays whole
    # Odd numbers are hands, even ones are legs.
    for a, b in (('train', 'valid'), ('train', 'test'), ('valid', 'test')):
        assert not [(x, y) for x in numbers[a] for y in numbers[b] if abs(x - y) <= make_splits.NEAR and (x - y) % 2 == 0]


def test_saved_split():
    parts = {p: [r['image_id'] for r in csv.DictReader((ROOT / f'splits/{p}.csv').open())] for p in make_splits.PARTS}
    assert {p: len(v) for p, v in parts.items()} == {'train': 1989, 'valid': 370, 'test': 342}
    assert len({n for v in parts.values() for n in v}) == 1989 + 370 + 342


# ── measures ──────────────────────────────────────────────────────────────
def test_measures():
    assert evaluate.auc([0.9, 0.8], [0.1, 0.2]) == 1 and evaluate.auc([0.5], [0.5]) == 0.5 and evaluate.auc([0.1], [0.9]) == 0
    truth = np.array([[1, 0], [1, 0], [0, 0]], bool)
    assert evaluate.f1_macro(truth, np.array([[1, 0], [0, 0], [0, 0]], bool)) == pytest.approx((2 / 3 + 0) / 2)
    said, mask = torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 4, 4)
    said[..., :2, :] = 1
    mask[..., 1:3, :] = 1
    dice, iou = evaluate.overlap(said, mask)
    assert dice.item() == pytest.approx(0.5) and iou.item() == pytest.approx(1 / 3)


def test_always_yes_is_shown_for_what_it_is():
    bones = np.ones((4, 5), bool)
    text = evaluate.report(np.ones(4), np.array([True, False, False, False]), bones, bones)
    assert 'fractures found:               1 of 1 (100.0%)' in text
    assert 'healthy images called broken:  3 of 3 (100.0%)' in text and 'right answers:                 1 of 4 (25.0%)' in text
    assert 'AUC:                           0.500' in text


def test_training_and_evaluation_run(atlas, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(make_splits, 'NEAR', 0)  # all numbers of this tiny atlas are close
    make_splits.main(atlas, tmp_path / 'splits')
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/config.yaml').write_text('classifier: {batch_size: 4, learning_rate: 0.001, num_epochs: 3}')
    for module in (evaluate, train_classifier):
        monkeypatch.setattr(module, 'ROOT', tmp_path)
    start = []

    def untrained():
        model = MultiTaskClassifier(pretrained=False)
        start.append(model.fracture_head.weight.detach().clone())
        return model
    monkeypatch.setattr(train_classifier, 'MultiTaskClassifier', untrained)
    # The second epoch is made the best one on the validation part: AUC 0.5, 1 and 0.
    answers, after = iter(([0.5, 0.5], [0.9, 0.1], [0.1, 0.9])), []

    def chosen(model, *_):
        after.append(model.fracture_head.weight.detach().clone())
        return np.array(next(answers)), np.array([True, False]), None, None
    monkeypatch.setattr(train_classifier, 'classify', chosen)
    train_classifier.main(Namespace(data=atlas, out=tmp_path / 'c.pth', log=tmp_path / 'log.csv', seed=0))
    log = pd.read_csv(tmp_path / 'log.csv')
    assert log['epoch'].tolist() == [1, 2, 3] and log['valid_auc'].tolist() == [0.5, 1, 0] and log['train_loss'].gt(0).all()
    kept = torch.load(tmp_path / 'c.pth', map_location='cpu')['fracture_head.weight']
    assert [torch.equal(kept, x.cpu()) for x in (*start, *after)] == [False, False, True, False]
    torch.save(FractureSegmenter(pretrained=False).state_dict(), tmp_path / 's.pth')
    evaluate.main(Namespace(data=atlas, classifier=tmp_path / 'c.pth', segmenter=tmp_path / 's.pth'))
    out = capsys.readouterr().out
    assert 'Masks drawn: 8' in out and 'The same 2 images and 2 healthy ones' in out and 'outline of the fracture, 2' in out.lower()


# ── the app ───────────────────────────────────────────────────────────────
def test_16_bit_xray_is_not_turned_white():
    a = np.linspace(0, 40000, 64 * 64).reshape(64, 64).astype(np.uint16)
    rgb = app.to_rgb(Image.fromarray(a))
    assert rgb.shape == (64, 64, 3) and rgb.dtype == np.uint8 and 100 < rgb.mean() < 155
    assert app.to_rgb(Image.new('LA', (8, 8))).shape == (8, 8, 3)


def test_overlay_changes_only_the_marked_place():
    img, mask = np.full((60, 60, 3), 100, np.uint8), np.zeros((60, 60), np.uint8)
    mask[20:30, 20:30] = 1
    out = app.overlay(img, mask)
    assert (out[25, 25] == [154, 72, 72]).all() and (out[18, 25] == [255, 60, 60]).all()
    assert (out[:10] == 100).all() and (img == 100).all()


def test_app_shows_that_it_is_not_sure():
    r = {'verdict': 'unsure', 'fracture_prob': 0.2, 'mask': np.zeros((4, 4), np.uint8), 'bone_type': 'Leg', 'bone_probs': {'Leg': 0.9}}
    html = app.results_html(r, (0.1, 0.4))
    assert 'The model is not sure, a doctor has to look' in html and '20%' in html and 'limit 10%' in html and 'limit 40%' in html


def test_warning_fits_the_model(pipeline):
    trained = Namespace(trained=True)
    for text in (app.warning_html(p, n) for p, n in ((pipeline, ''), (trained, app.COURSEWORK_CLASSIFIER), (trained, 'other.pth'))):
        assert 'Not a medical device' in text
    assert 'random' in app.warning_html(pipeline, '')
    assert 'calls every image broken' in app.warning_html(trained, app.COURSEWORK_CLASSIFIER)
    assert 'calls every image broken' not in app.warning_html(trained, 'other.pth')


def test_app_answers_in_demo_mode(pipeline, answers, tmp_path):
    from gradio_client import Client, handle_file
    demo = app.build(pipeline)
    demo.launch(prevent_thread_lock=True, quiet=True, _frontend=False)  # without its own three-second check of the page
    try:
        client = Client(demo.local_url, verbose=False)
        ask = lambda name: client.predict(handle_file(ROOT / f'examples/{name}.png'), api_name='/analyze')
        answers(0.9)
        picture, html = ask('drawn-broken')
        assert 'The model says: fracture' in html and '90%' in html and Path(picture).exists()
        answers(0.1)
        assert 'The model says: no fracture' in ask('drawn-whole')[1]
        # A 16-bit PNG has to arrive as it is: Gradio's own conversion turns it white. Odd file names have to work too.
        ramp = np.linspace(0, 40000, 64 * 64).reshape(64, 64)
        Image.fromarray(ramp.astype(np.uint16)).save(tmp_path / 'знімок & рука.png')
        Image.fromarray((ramp / 40000 * 255).astype(np.uint8)).save(tmp_path / 'x ray.webp')
        for name in ('знімок & рука.png', 'x ray.webp'):
            picture = client.predict(handle_file(tmp_path / name), api_name='/analyze')[0]
            assert 100 < np.asarray(Image.open(picture)).mean() < 155
        picture, text = client.predict(api_name='/clear')
        assert picture is None and app.HINT in text
        assert 'Choose an image first' in client.predict(None, api_name='/analyze')[1]
    finally:
        demo.close()


# ── weights ───────────────────────────────────────────────────────────────
def test_download_checks_the_file(tmp_path):
    source = tmp_path / 'source'
    source.write_bytes(b'weights')
    good = download.sha256(source)
    download.fetch(tmp_path / 'new/a.pth', source.as_uri(), good, 'the page')
    assert (tmp_path / 'new/a.pth').read_bytes() == b'weights'
    with pytest.raises(SystemExit, match='by hand from the page'):
        download.fetch(tmp_path / 'new/b.pth', source.as_uri(), '0' * 64, 'the page')
    assert [p.name for p in (tmp_path / 'new').iterdir()] == ['a.pth']
