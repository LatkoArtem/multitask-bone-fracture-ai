import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def read_image(path, flag=cv2.IMREAD_COLOR) -> np.ndarray:
    """cv2.imread, except that it also opens paths with non-Latin letters on Windows and never returns None."""
    path = Path(path)
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flag)
    if image is None:
        raise ValueError(f'{path} is not a readable image, or there is not enough memory to open it')
    return image


def make_masks(root) -> int:
    """Draws a mask for every fractured image from the polygons that come with FracAtlas.

    Healthy images need no file: FracAtlasDataset reads a missing mask as an empty one. So half a set of masks would
    pass for fractures that are not there. The folder gets its name only when all of them are drawn.
    """
    root = Path(root)
    out = root / 'masks.part'
    out.mkdir(exist_ok=True)
    polygons = json.loads((root / 'Annotations/VGG JSON/VGG_fracture_masks.json').read_text('utf-8'))
    for item in polygons.values():
        image = read_image(root / 'images/Fractured' / item['filename'], cv2.IMREAD_GRAYSCALE)
        mask = np.zeros(image.shape, np.uint8)
        regions = item.get('regions', [])
        for region in regions.values() if isinstance(regions, dict) else regions:
            shape = region['shape_attributes']
            if shape.get('name') == 'polygon':
                points = np.column_stack((shape['all_points_x'], shape['all_points_y'])).astype(np.int32)
                cv2.fillPoly(mask, [points], 255)
        (out / Path(item['filename']).with_suffix('.png').name).write_bytes(cv2.imencode('.png', mask)[1].tobytes())
    out.replace(root / 'masks')
    return len(polygons)


class FracAtlasDataset(Dataset):
    """FracAtlas dataset: loads images from Fractured/Non_fractured dirs with matching masks."""

    BONE_CLASSES = ['hand', 'leg', 'hip', 'shoulder', 'mixed']

    def __init__(self, split_csv: str, dataset_csv: str, img_dir: str,
                 mask_dir: str, transform=None):
        split_df = pd.read_csv(split_csv)
        full_df  = pd.read_csv(dataset_csv)
        self.data_frame = (
            full_df[full_df['image_id'].isin(split_df['image_id'])]
            .reset_index(drop=True)
        )
        self.img_dir   = Path(img_dir)
        self.mask_dir  = Path(mask_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.data_frame)

    def __getitem__(self, idx: int):
        row      = self.data_frame.iloc[idx]
        img_name = str(row['image_id'])

        bone_tensor     = torch.tensor(row[self.BONE_CLASSES].values.astype(np.float32))
        fracture_tensor = torch.tensor(float(row['fractured']), dtype=torch.float32).unsqueeze(0)

        for folder in ('Fractured', 'Non_fractured'):
            if (self.img_dir / folder / img_name).exists():
                image = cv2.cvtColor(read_image(self.img_dir / folder / img_name), cv2.COLOR_BGR2RGB)
                break
        else:
            raise FileNotFoundError(f"Image {img_name} not found in Fractured/Non_fractured")

        mask_path = self.mask_dir / Path(img_name).with_suffix('.png').name
        if mask_path.exists():
            mask = (read_image(mask_path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.float32)

        if self.transform is not None:
            out   = self.transform(image=image, mask=mask)
            image = out['image']
            mask  = out['mask'].unsqueeze(0)

        return image, bone_tensor, fracture_tensor, mask
