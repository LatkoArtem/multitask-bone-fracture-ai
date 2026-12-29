"""The second version of the classifier: small networks trained on broken and healthy bones, their answers averaged.

Everything from the picture to the probability happens inside the networks' graph, so the same file gives the same
answer in Python and in a browser: only the decoded picture goes in, H x W x 3, 8 bits.
"""
import json
import math
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torch import nn

IMAGENET = torch.tensor([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]])
LUMA = torch.tensor([0.299, 0.587, 0.114])


def shrink(image: torch.Tensor, size: int) -> torch.Tensor:
    """H x W x 3 picture, 0 to 255, to one grey 1 x 1 x size x size, 0 to 1. Averages pixels, so thin lines survive."""
    grey = (image.float() * LUMA.to(image.device)).sum(-1)[None, None] / 255
    return F.interpolate(grey, (size, size), mode='bilinear', align_corners=False, antialias=True)


class Reader(nn.Module):
    """One network: where the break may be, whether there is one, and the part of the body."""

    def __init__(self, backbone: str, pretrained: bool = False):
        super().__init__()
        self.body = timm.create_model(backbone, pretrained=pretrained, num_classes=0, drop_path_rate=0.2)
        n = self.body.num_features
        self.drop = nn.Dropout(0.3)
        self.bone, self.fracture, self.place = nn.Linear(n, 5), nn.Linear(n, 1), nn.Conv2d(n, 1, 1)

    def forward(self, grey):
        # An X-ray may be dark or pale as a whole: every picture gets the same mean and contrast.
        spread = (grey - grey.mean((2, 3), keepdim=True)).square().mean((2, 3), keepdim=True).sqrt()
        x = ((grey - grey.mean((2, 3), keepdim=True)) / (spread + 0.02)).expand(-1, 3, -1, -1)
        f = self.body.forward_features(x)
        whole, place = self.drop(f.mean((2, 3))), self.place(f)
        # The answer is what the whole picture says plus a soft maximum over the places in it.
        n = place.shape[2] * place.shape[3]
        fracture = self.fracture(whole) + torch.logsumexp(place.flatten(1), 1, keepdim=True) - math.log(n)
        return self.bone(whole), fracture, place


class Ensemble(nn.Module):
    """Averages the readers. `scale` and `shift`, fitted on the validation part, make 30% mean three out of ten."""

    def __init__(self, backbone: str, size: int, count: int, scale: float = 1.0, shift: float = 0.0):
        super().__init__()
        self.settings = {'backbone': backbone, 'size': size, 'count': count, 'scale': scale, 'shift': shift}
        self.readers = nn.ModuleList(Reader(backbone) for _ in range(count))

    def forward(self, image):
        """H x W x 3 picture, 0 to 255 -> probability of a fracture, 5 probabilities for the part of the body."""
        grey = shrink(image, self.settings['size'])
        bone, fracture = zip(*(r(grey)[:2] for r in self.readers))
        p = torch.stack([torch.sigmoid(x) for x in fracture]).mean(0).flatten().clamp(1e-6, 1 - 1e-6)
        p = torch.sigmoid(torch.logit(p) * self.settings['scale'] + self.settings['shift'])
        return p, torch.stack([torch.sigmoid(x) for x in bone]).mean(0).flatten()

    def save(self, path):
        torch.save({'settings': self.settings, 'weights': {k: v.half() if v.is_floating_point() else v for k, v in self.state_dict().items()}}, path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        model = cls(**saved['settings'])
        model.load_state_dict(saved['weights'])
        return model.eval()


def limits(path=Path(__file__).resolve().parents[1] / 'results/limits.json') -> dict:
    """The two limits chosen on the validation part by evaluate_ensemble.py."""
    return json.loads(Path(path).read_text('utf-8'))


def verdict(p: float, low: float, high: float) -> str:
    """Below the lower limit: no fracture seen. From the upper one: fracture. Between them the program does not decide."""
    return 'healthy' if p < low else 'fracture' if p >= high else 'unsure'
