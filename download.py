"""Downloads the trained models (288 MB) into notebooks/ and, if asked, FracAtlas (338 MB) into data/.

    python download.py
    python download.py --data
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE = 'https://github.com/LatkoArtem/multitask-bone-fracture-ai/releases/tag/models-v2'
DRIVE = 'https://drive.google.com/drive/folders/12xBrGNI7BdlwKPXDO2MbMS25_TzWwuTd'
FIGSHARE = 'https://doi.org/10.6084/m9.figshare.22363012.v6'
FILE = 'https://drive.usercontent.google.com/download?id={}&export=download&confirm=t'
MODELS = {
    'fracture_ensemble.pth': (RELEASE.replace('/tag/', '/download/') + '/fracture_ensemble.pth', 'b28192895f358e6df26f39e35e809a46e31a0c4b6228b0678be3852239058861', RELEASE),
    'multitask_classifier.pth': (FILE.format('1it1EERDK3dfkw0cWZ2Evu3pO3ugnLLqF'), '853374bdc4f506a11dd279e6e625c71db318a6d6ac2d921736efb045063fb172', DRIVE),
    'fracture_segmenter_v5_best.pth': (FILE.format('12GAwUfyPN8hUuDZDvsOzgiFORZ51DmL-'), '3846bac27bd9f3cf9e2bc0b0af7a910f5a6256a0a8a903d8c7bf5ee327d4c776', DRIVE),
}
# Version 6 of the dataset, the one the coursework used: 717 fractured and 3,366 healthy images.
FRACATLAS = ('https://ndownloader.figshare.com/files/43283628', '747119b26f2684e0e35a7688083b14b12a206149b0cfe5357824b69b3a5e6cf8')


def sha256(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(target: Path, url: str, checksum: str, page: str):
    """Leaves either the whole expected file or nothing."""
    if target.exists() and sha256(target) == checksum:
        print(f'{target.name} is already here')
        return
    print(f'Downloading {target.name}', flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix('.part')
    try:
        with urllib.request.urlopen(url, timeout=60) as r, part.open('wb') as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if sha256(part) != checksum:
            raise ValueError('the file that came is not the one expected')
        part.replace(target)
    except (OSError, ValueError) as e:
        part.unlink(missing_ok=True)
        sys.exit(f'{target.name}: {e}. Download it by hand from {page} to {target}')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--data', action='store_true', help='also download and unpack FracAtlas')
    a = a.parse_args()
    for name, source in MODELS.items():
        fetch(ROOT / 'notebooks' / name, *source)
    archive = ROOT / 'data/FracAtlas.zip'  # deleted after unpacking: if it is still here, unpacking was interrupted
    if a.data and (archive.exists() or not (ROOT / 'data/FracAtlas/dataset.csv').exists()):
        fetch(archive, *FRACATLAS, FIGSHARE)
        print('Unpacking')
        with zipfile.ZipFile(archive) as z:
            z.extractall(archive.parent)
        archive.unlink()
