"""Writes the three models as ONNX files that a browser can run: web/public/models/.

    python export_onnx.py
    python export_onnx.py --check --data data/FracAtlas

The picture goes in as it is, H x W x 3, 8 bits. Resizing and everything after it is part of the file. Weights are
stored in 8 bits, one scale per channel, and unpacked to 32 bits when the file is opened, so the arithmetic stays the
same. --check runs PyTorch and the files on the test images and compares the answers.
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from evaluate import ROOT, split
from src import FractureSegmenter, MultiTaskClassifier
from src.ensemble import IMAGENET, Ensemble

OUT = ROOT / 'web/public/models'


class Coursework(nn.Module):
    """A coursework network with its preparation of the picture inside: plain bilinear resizing, as in the coursework."""

    def __init__(self, model, size):
        super().__init__()
        self.model, self.size = model, size
        self.register_buffer('mean', IMAGENET[0][:, None, None] * 255)
        self.register_buffer('spread', IMAGENET[1][:, None, None] * 255)

    def forward(self, image):
        x = F.interpolate(image.float().permute(2, 0, 1)[None], (self.size, self.size), mode='bilinear', align_corners=False)
        said = self.model((x - self.mean) / self.spread)
        if isinstance(said, tuple):
            return torch.sigmoid(said[1]).flatten(), torch.sigmoid(said[0]).flatten()
        return torch.sigmoid(said)[0, 0]


def pack(path: Path):
    """Stores every large weight in 8 bits with one scale per output channel."""
    model = onnx.load(path)
    graph, nodes = model.graph, []
    for weight in list(graph.initializer):
        x = numpy_helper.to_array(weight)
        if x.dtype != np.float32 or x.ndim < 2 or x.size < 256:
            continue
        flat = np.abs(x.reshape(len(x), -1)).max(1)
        scale = np.where(flat > 0, flat / 127, 1).astype(np.float32)
        small = np.round(x / scale.reshape(-1, *[1] * (x.ndim - 1))).clip(-127, 127).astype(np.int8)
        graph.initializer.remove(weight)
        graph.initializer.extend([numpy_helper.from_array(small, weight.name + '_8'), numpy_helper.from_array(scale, weight.name + '_scale')])
        nodes.append(helper.make_node('DequantizeLinear', [weight.name + '_8', weight.name + '_scale'], [weight.name], axis=0))
    for i, node in enumerate(nodes):
        graph.node.insert(i, node)
    del graph.value_info[:]
    onnx.checker.check_model(model)
    onnx.save(model, path)


def write(model, path: Path, outputs, small=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    side = torch.export.Dim('height', min=16), torch.export.Dim('width', min=16)
    torch.onnx.export(model.eval(), (torch.randint(0, 255, (454, 373, 3), dtype=torch.uint8),), path, input_names=['image'],
                      output_names=outputs, dynamo=True, external_data=False, opset_version=20, dynamic_shapes=({0: side[0], 1: side[1]},), verbose=False)
    if small:
        pack(path)


def session(path: Path) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.add_session_config_entry('session.disable_quant_qdq', '1')  # unpack the weights once, when the file is opened
    return onnxruntime.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def load(kind, path):
    model = kind(pretrained=False)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model


def models(folder: Path) -> dict:
    return {'coursework.onnx': (lambda: Coursework(load(MultiTaskClassifier, folder / 'multitask_classifier.pth'), 224), ['fracture', 'bones']),
            'ensemble.onnx': (lambda: Ensemble.load(folder / 'fracture_ensemble.pth').float(), ['fracture', 'bones']),
            'segmenter.onnx': (lambda: Coursework(load(FractureSegmenter, folder / 'fracture_segmenter_v5_best.pth'), 512), ['place'])}


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--weights', type=Path, default=ROOT / 'notebooks')
    a.add_argument('--out', type=Path, default=OUT)
    a.add_argument('--data', type=Path, default=ROOT / 'data/FracAtlas')
    a.add_argument('--check', action='store_true')
    a = a.parse_args()
    images = split(a.data, 'test', None) if a.check else None
    for name, (build, outputs) in models(a.weights).items():
        model = build().eval()
        if not a.check:
            write(model, a.out / name, outputs)
            print(f'{name}: {(a.out / name).stat().st_size / 1e6:.1f} MB', flush=True)
            continue
        onnx_model, far, rows = session(a.out / name), [], images.data_frame
        for i in range(len(images)):
            if name == 'segmenter.onnx' and rows['fractured'][i] == 0:
                continue
            image, _, _, mask = images[i]
            ours, theirs = model(torch.from_numpy(image)), onnx_model.run(None, {'image': image})
            if name == 'segmenter.onnx':
                truth = np.array(F.interpolate(torch.from_numpy(mask)[None, None], (512, 512))[0, 0]) > 0.5
                dice = lambda said: 2 * (said & truth).sum() / (said.sum() + truth.sum() + 1e-7)
                far.append((dice(ours.detach().numpy() > 0.5), dice(theirs[0] > 0.5)))
            else:
                far.append((ours[0].item(), float(theirs[0][0])))
        far, broken = np.array(far), rows['fractured'].to_numpy() == 1
        if name == 'segmenter.onnx':
            print(f'{name}: Dice {far[:, 0].mean():.4f} in PyTorch, {far[:, 1].mean():.4f} in the file, {len(far)} fractured test images')
        else:
            from evaluate import auc
            print(f'{name}: {len(far)} test images, the probability differs by {np.abs(far[:, 0] - far[:, 1]).mean():.4f} on average and {np.abs(far[:, 0] - far[:, 1]).max():.4f} at most,',
                  'AUC {:.4f} in PyTorch, {:.4f} in the file'.format(*(auc(far[broken, k], far[~broken, k]) for k in (0, 1))), flush=True)
