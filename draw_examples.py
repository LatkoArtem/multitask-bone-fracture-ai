"""Draws the two pictures in examples/: a bone with a break and the same bone without one.

They are drawings, not X-rays of anyone. They only show what goes in and what comes out.

    python draw_examples.py
"""
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 820


def draw_bone(broken: bool) -> np.ndarray:
    """H x W x 3 uint8 picture of one long bone inside soft tissue."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    axis = 320 + 14 * np.sin(y / 260)                                       # the shaft is slightly bent
    ends = 34 * np.exp(-((y - 60) / 95) ** 2) + 42 * np.exp(-((y - 770) / 100) ** 2)  # wider at the joints
    half = 46 + ends

    side = np.abs(x - axis)
    tissue = 46 * np.clip(1 - (side / 215) ** 4, 0, 1)
    inside = side < half
    wall = np.clip((side - (half - 17)) / 13, 0, 1)                          # dense outer wall, softer core
    bone = np.where(inside, 88 + 72 * wall, 0)
    img = tissue + bone

    if broken:
        line = 415 + 0.45 * (x - 320) + 7 * np.sin(x / 9) + 4 * np.sin(x / 4)  # jagged slanted line
        below = y > line
        img = np.where(below, np.roll(img, 13, axis=1), img)                # the lower part is shifted
        img = np.where((np.abs(y - line) < 5) & (side < half + 12), tissue + 12, img)

    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.6)
    img += np.random.default_rng(0).normal(0, 4, img.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)


if __name__ == '__main__':
    out = Path(__file__).parent / 'examples'
    out.mkdir(exist_ok=True)
    for name, broken in (('drawn-broken.png', True), ('drawn-whole.png', False)):
        (out / name).write_bytes(cv2.imencode('.png', draw_bone(broken))[1].tobytes())
        print(f'examples/{name}')
