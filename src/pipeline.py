import torch
import numpy as np
import cv2

from .ensemble import Ensemble, limits, verdict
from .models import MultiTaskClassifier, FractureSegmenter
from .transforms import get_inference_cls_transform, get_inference_seg_transform

BONE_CLASSES = ['Hand', 'Leg', 'Hip', 'Shoulder', 'Mixed']


class CascadePipeline:
    """
    Two-stage inference pipeline:
      Stage 1 — the ensemble of the second version or the coursework MultiTaskClassifier: bone type + fracture probability
      Stage 2 — FractureSegmenter: pixel-wise mask (only if stage 1 does not call the bone healthy)
    """

    def __init__(self, classifier_path: str = None, segmenter_path: str = None, device=None):
        """Without paths the weights stay random: enough to show that the pipeline runs, useless as an answer."""
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.trained = bool(classifier_path and segmenter_path)

        self.classifier = MultiTaskClassifier(num_bone_classes=5, pretrained=False)
        self.segmenter = FractureSegmenter(in_channels=3, out_channels=1, pretrained=False)
        self.limits = None  # the coursework has one limit, the second version has two and may be not sure
        for model, path in ((self.classifier, classifier_path), (self.segmenter, segmenter_path)):
            if path:
                saved = torch.load(path, map_location='cpu', weights_only=True)
                if 'settings' in saved:
                    model = self.classifier = Ensemble.load(path)
                    self.limits = limits()['low'], limits()['high']
                else:
                    model.load_state_dict(saved)
            model.to(self.device).eval()

        self._t_cls = get_inference_cls_transform()
        self._t_seg = get_inference_seg_transform()

    @torch.no_grad()
    def predict(self, img_rgb: np.ndarray, threshold: float = 0.5) -> dict:
        """
        Args:
            img_rgb:   H×W×3 uint8 RGB numpy array
            threshold: fracture probability cut-off of the coursework classifier, the second version has its own limits

        Returns:
            bone_type    (str)   — detected bone label(s)
            bone_probs   (dict)  — {label: float probability}
            fracture_prob (float)
            is_fractured (bool)
            verdict      (str)   — fracture, healthy or unsure
            mask         (H×W uint8 ndarray or None)
        """
        h, w = img_rgb.shape[:2]

        # ── Stage 1 ──────────────────────────────────────────────────────
        if self.limits:
            p, bones = self.classifier(torch.from_numpy(img_rgb).to(self.device))
            fracture_prob, bone_probs_arr = float(p.item()), bones.cpu().numpy()
            said = verdict(fracture_prob, *self.limits)
        else:
            t_cls = self._t_cls(image=img_rgb)['image'].unsqueeze(0).to(self.device)
            logits_bone, logits_frac = self.classifier(t_cls)
            fracture_prob = float(torch.sigmoid(logits_frac).item())
            bone_probs_arr = torch.sigmoid(logits_bone).squeeze().cpu().numpy()
            said = 'fracture' if fracture_prob > threshold else 'healthy'
        bone_probs = {cls: float(p) for cls, p in zip(BONE_CLASSES, bone_probs_arr)}

        # Exclude 'Mixed' from individual detection — treat it as derived
        individual = [cls for cls, p in bone_probs.items() if p > 0.5 and cls != 'Mixed']
        if len(individual) > 1:
            bone_type = f"Mixed ({', '.join(individual)})"
        elif len(individual) == 1:
            bone_type = individual[0]
        else:
            # Nothing above 0.5 — take argmax among non-Mixed classes, or Mixed if it wins
            bone_type = BONE_CLASSES[int(np.argmax(bone_probs_arr))]

        # ── Stage 2 ──────────────────────────────────────────────────────
        mask = None
        if said != 'healthy':
            t_seg = self._t_seg(image=img_rgb)['image'].unsqueeze(0).to(self.device)
            logits_mask = self.segmenter(t_seg)
            mask_prob   = torch.sigmoid(logits_mask).squeeze().cpu().numpy()
            mask_bin    = (mask_prob > 0.5).astype(np.uint8)
            mask = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)

        return {
            'bone_type':     bone_type,
            'bone_probs':    bone_probs,
            'fracture_prob': fracture_prob,
            'is_fractured':  said == 'fracture',
            'verdict':       said,
            'mask':          mask,
        }
