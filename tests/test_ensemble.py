"""The second version: its limits, its training loop, and that the files for the browser answer like PyTorch does."""
import json
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate_ensemble
import export_onnx
import make_splits
import train_ensemble
from draw_examples import draw_bone
from src import CascadePipeline, FractureSegmenter, MultiTaskClassifier
from src.ensemble import Ensemble, limits, verdict

TINY = 'efficientnet_b0'  # the same family as the real readers, random weights


@pytest.fixture(scope='module')
def ensemble():
    torch.manual_seed(3)
    return Ensemble(TINY, 96, 2, scale=1.4, shift=-0.3).eval()


def answers(broken=200, healthy=800, seed=0):
    rng = np.random.default_rng(seed)
    logits = np.concatenate([rng.normal(1.2, 1.5, broken), rng.normal(-1.5, 1.5, healthy)])
    return 1 / (1 + np.exp(-logits)), np.arange(broken + healthy) < broken


# ── the limits ────────────────────────────────────────────────────────────
def test_verdicts():
    for p, low, high, said in json.loads((ROOT / 'tests/verdicts.json').read_text('utf-8')):
        assert verdict(p, low, high) == said, (p, low, high)


def test_limits_keep_their_promises():
    p, broken = answers()
    low, high = evaluate_ensemble.choose_limits(p, broken)
    got = evaluate_ensemble.shares(p, broken, low, high)
    assert got['found or not sure'] >= evaluate_ensemble.FOUND and got['healthy called broken'] <= 1 - evaluate_ensemble.QUIET + 1e-9
    assert 0 < got['not sure'] < 1
    # One step tighter and a promise is broken, so the limits are not wider than they have to be.
    assert (p[broken] >= low + 1e-4).mean() < evaluate_ensemble.FOUND
    assert (p[~broken] >= high - 1e-4).mean() > 1 - evaluate_ensemble.QUIET
    assert (low, high) == (round(low, 4), round(high, 4))


def test_limits_never_cross():
    p, broken = np.array([0.1, 0.2, 0.8, 0.9]), np.array([False, False, True, True])
    low, high = evaluate_ensemble.choose_limits(p, broken)
    assert low <= high and evaluate_ensemble.shares(p, broken, low, high)['not sure'] == 0


def test_scaling_makes_probabilities_honest():
    true, _ = answers()
    broken = np.random.default_rng(1).random(len(true)) < true
    loud = 1 / (1 + np.exp(-(np.log(true / (1 - true)) * 3 + 1)))  # three times too sure of itself, and shifted
    scale, shift = evaluate_ensemble.fit(loud, broken)
    assert scale == pytest.approx(1 / 3, abs=0.05) and shift == pytest.approx(-1 / 3, abs=0.2)
    calm = 1 / (1 + np.exp(-(np.log(loud / (1 - loud)) * scale + shift)))
    assert evaluate_ensemble.calibration(calm, broken) < 0.05 < evaluate_ensemble.calibration(loud, broken)


def test_saved_limits_belong_to_the_saved_answers():
    at, table = limits(), pd.read_csv(ROOT / 'results/test_predictions.csv')
    assert 0 < at['low'] < at['high'] < 1 and len(table) == 342 and table['fractured'].sum() == 61
    assert [verdict(p, at['low'], at['high']) for p in table['new']] == table['verdict'].tolist()
    assert set(table['image_id']) == set(pd.read_csv(ROOT / 'splits/test.csv')['image_id'])


def test_saved_answers_give_the_saved_auc():
    table, summary = pd.read_csv(ROOT / 'results/test_predictions.csv'), json.loads((ROOT / 'results/test_summary.json').read_text('utf-8'))
    broken = table['fractured'] == 1
    for column, name in (('coursework', 'old'), ('new', 'new')):
        assert evaluate_ensemble.auc(table[column][broken], table[column][~broken]) == pytest.approx(summary[name]['AUC'][0], abs=5e-4)


def test_not_sure_reaches_the_pipeline(ensemble, tmp_path, monkeypatch):
    ensemble.save(tmp_path / 'e.pth')
    torch.manual_seed(0)
    p = CascadePipeline(tmp_path / 'e.pth', device=torch.device('cpu'))
    at = limits()
    assert p.limits == (at['low'], at['high'])
    ran = []
    real = p.segmenter.forward
    monkeypatch.setattr(p.segmenter, 'forward', lambda x: ran.append(1) or real(x))
    for chance, said, times in ((at['low'] / 2, 'healthy', 0), ((at['low'] + at['high']) / 2, 'unsure', 1), ((1 + at['high']) / 2, 'fracture', 2)):
        monkeypatch.setattr(p.classifier, 'forward', lambda x: (torch.tensor([chance]), torch.full((5,), 0.1)))
        r = p.predict(draw_bone(True))
        assert (r['verdict'], len(ran), r['is_fractured']) == (said, times, said == 'fracture') and (r['mask'] is None) == (said == 'healthy')


# ── one person, one side ──────────────────────────────────────────────────
def test_neighbours_are_close_numbers_of_the_same_part():
    leg, hand = (0, 1), (1, 0)
    body = {'IMG0000010.jpg': leg, 'IMG0000013.jpg': leg, 'IMG0000014.jpg': leg, 'IMG0000009.jpg': hand}
    assert make_splits.neighbours(list(body)[1:], ['IMG0000010.jpg'], body) == ['IMG0000013.jpg']


def test_a_common_part_of_the_body_finds_the_neighbours_left_in():
    # hand, leg, hip, shoulder, mixed: as in images 2236 and 2237 of FracAtlas
    body = {'IMG0002236.jpg': (0, 0, 0, 1, 0), 'IMG0002237.jpg': (1, 0, 0, 1, 1), 'IMG0002238.jpg': (1, 1, 0, 0, 1), 'IMG0002246.jpg': (0, 0, 0, 1, 0)}
    names, train = list(body)[:1], list(body)[1:]
    assert make_splits.neighbours(names, train, body) == []
    assert make_splits.neighbours(names, train, body, shared=True) == names
    assert make_splits.neighbours(names, train[1:], body, shared=True) == []  # no common part, or a number too far away


# ── training ──────────────────────────────────────────────────────────────
def test_training_continues_after_an_interruption(tmp_path, capsys, monkeypatch):
    rng = np.random.default_rng(0)
    for part, n in (('train', 12), ('valid', 6)):
        labels = np.zeros((n, 6), np.float32)
        labels[: n // 2, 5] = 1
        place = np.zeros((n, 128, 128), np.uint8)
        place[: n // 2, 40:60, 40:60] = 255
        for name, x in (('grey', rng.integers(0, 255, (n, 512, 512), np.uint8)), ('place', place), ('labels', labels)):
            np.save(tmp_path / f'{part}-{name}.npy', x)
    a = Namespace(cache=tmp_path, out=tmp_path / 'r.pth', log=tmp_path / 'log.csv', backbone=TINY, size=64, epochs=2, batch=4, lr=1e-4, aux=1.0, seed=0, scratch=True, steps=0)
    whole = Namespace(**{**vars(a), 'out': tmp_path / 'whole.pth', 'log': None})
    train_ensemble.main(whole)
    real, calls = train_ensemble.answers, []

    def interrupted(*args):  # memory runs out at the end of the second epoch
        calls.append(1)
        if len(calls) == 2:
            raise MemoryError
        return real(*args)
    monkeypatch.setattr(train_ensemble, 'answers', interrupted)
    with pytest.raises(MemoryError):
        train_ensemble.main(a)
    train_ensemble.main(a)
    assert 'continued after epoch 1' in capsys.readouterr().out
    log = pd.read_csv(tmp_path / 'log.csv')
    assert log['epoch'].tolist() == [1, 2] and log['train_loss'].gt(0).all()
    ours, theirs = (torch.load(tmp_path / n, weights_only=True) for n in ('r.pth', 'whole.pth'))
    assert all(torch.allclose(ours[k].float(), theirs[k].float(), atol=1e-4) for k in theirs) and not (tmp_path / 'r.part').exists()
    train_ensemble.Reader(TINY).load_state_dict(torch.load(tmp_path / 'r.pth', weights_only=True))
    assert np.load(tmp_path / 'r.valid.npy').shape == (6,)
    train_ensemble.main(a)
    assert 'already trained' in capsys.readouterr().out


def test_outline_moves_with_the_picture():
    torch.manual_seed(0)
    x, place = torch.zeros(8, 1, 512, 512), torch.zeros(8, 1, 128, 128)
    x[:, :, 160:240, 280:360], place[:, :, 40:60, 70:90] = 1, 1
    x, place = train_ensemble.change(x, place, 256)
    for a, b in zip(x, place):
        middle = lambda m: (torch.nonzero(m[0] > m[0].max() / 2).float().mean(0) / m.shape[1])
        assert torch.allclose(middle(a), middle(b), atol=0.03)


# ── the files for the browser ─────────────────────────────────────────────
@pytest.mark.parametrize('name', ['ensemble', 'coursework', 'segmenter'])
def test_onnx_answers_like_pytorch(name, ensemble, tmp_path):
    torch.manual_seed(1)
    model, outputs = {'ensemble': lambda: (ensemble, ['fracture', 'bones']),
                      'coursework': lambda: (export_onnx.Coursework(MultiTaskClassifier(pretrained=False), 224), ['fracture', 'bones']),
                      'segmenter': lambda: (export_onnx.Coursework(FractureSegmenter(pretrained=False), 128), ['place'])}[name]()
    path = tmp_path / f'{name}.onnx'
    export_onnx.write(model, path, outputs)
    weights = sum(p.numel() for p in model.parameters())
    assert weights < path.stat().st_size < 1.25 * weights + 1e6  # a byte per weight, not four
    session = export_onnx.session(path)
    for image in (draw_bone(True), draw_bone(False)[:300, :200], cv2.resize(draw_bone(True), (1200, 900))):
        with torch.no_grad():
            ours = model(torch.from_numpy(image))
        theirs = session.run(None, {'image': image})
        for a, b in zip(ours if isinstance(ours, tuple) else (ours,), theirs, strict=True):
            far = np.abs(a.numpy() - b)
            assert a.shape == b.shape and far.mean() < 0.01
            if far.size > 5:  # a map of the place: 8-bit weights may move single pixels over the half, not many of them
                assert ((a.numpy() > 0.5) != (b > 0.5)).mean() < 0.02
            else:
                assert far.max() < 0.02


def test_coursework_file_prepares_pictures_like_the_app():
    """The browser resizes inside the file, the app with OpenCV: the network has to see nearly the same picture."""
    torch.manual_seed(2)
    p = CascadePipeline(device=torch.device('cpu'))
    seen = []
    p.classifier.forward = lambda x: seen.append(x) or (torch.zeros(1, 5), torch.zeros(1, 1))
    for image in (draw_bone(True), cv2.resize(draw_bone(True), (1200, 900))):
        p.predict(image)
        export_onnx.Coursework(p.classifier, 224)(torch.from_numpy(image))
        assert torch.abs(seen[-1] - seen[-2]).max() < 0.02  # one level of grey of 255 is 0.017 here
