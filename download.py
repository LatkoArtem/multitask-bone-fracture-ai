"""Downloads the two trained models (225 MB) into notebooks/ and checks that they arrived whole.

    python get_weights.py
"""
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'notebooks'
FOLDER = 'https://drive.google.com/drive/folders/12xBrGNI7BdlwKPXDO2MbMS25_TzWwuTd'
URL = 'https://drive.usercontent.google.com/download?id={}&export=download&confirm=t'
FILES = {
    'multitask_classifier.pth': ('1it1EERDK3dfkw0cWZ2Evu3pO3ugnLLqF', '853374bdc4f506a11dd279e6e625c71db318a6d6ac2d921736efb045063fb172'),
    'fracture_segmenter_v5_best.pth': ('12GAwUfyPN8hUuDZDvsOzgiFORZ51DmL-', '3846bac27bd9f3cf9e2bc0b0af7a910f5a6256a0a8a903d8c7bf5ee327d4c776'),
}


def sha256(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(name: str, url: str, checksum: str, out: Path = OUT):
    target = out / name
    if target.exists() and sha256(target) == checksum:
        print(f'{name} is already here')
        return
    print(f'Downloading {name}', flush=True)
    part = target.with_suffix('.part')
    try:
        with urllib.request.urlopen(url, timeout=60) as r, part.open('wb') as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if sha256(part) != checksum:
            raise ValueError('the file that came is not the one expected')
        part.replace(target)
    except (OSError, ValueError) as e:
        part.unlink(missing_ok=True)
        sys.exit(f'{name}: {e}. Download it by hand from {FOLDER} into {out}')


if __name__ == '__main__':
    for name, (file_id, checksum) in FILES.items():
        fetch(name, URL.format(file_id), checksum)
