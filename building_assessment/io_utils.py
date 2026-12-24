# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Small helpers for reading/writing images, unpacking archives, downloading files and writing portable paths."""
from __future__ import annotations

import shutil
import subprocess
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
ARCHIVES = {'.zip', '.tar', '.gz', '.tgz'}


# ----------------------------------------------------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------------------------------------------------
def read_rgb(p) -> np.ndarray:
    """Read an image file as an RGB uint8 array (OpenCV reads BGR, so the channels are swapped)."""
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(p, img, quality=95):
    """Save an RGB array as a JPEG file."""
    cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])


def resize_max(img, max_side, interp=cv2.INTER_AREA):
    """Shrink the image so its longer side is at most ``max_side`` (never enlarges). Returns (image, scale)."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp), s
    return img, 1.0


def is_image(p: Path) -> bool:
    """True for image files (macOS '._' metadata files are skipped)."""
    return p.suffix.lower() in IMG_EXT and '__MACOSX' not in str(p) and not p.name.startswith('._')


def prefetch(fn, items, workers=16, ahead=64):
    """Like ``map(fn, items)``, but ``fn`` runs in background threads so that reading images from disk overlaps
    with the GPU work. Results come back in the original order."""
    q = deque()
    with ThreadPoolExecutor(workers) as ex:
        for x in items:
            q.append(ex.submit(fn, x))
            if len(q) >= ahead:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


# ----------------------------------------------------------------------------------------------------------------------
# Archives and downloads
# ----------------------------------------------------------------------------------------------------------------------
def unpack(path, out_dir):
    """Extract a zip/tar file (and any zip files inside it) into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not zipfile.is_zipfile(path):
        subprocess.run(['tar', '-xf', str(path), '-C', str(out_dir)], check=True)
        return
    try:
        with zipfile.ZipFile(path) as z:
            z.extractall(out_dir)
    except Exception as e:  # noqa: BLE001 - some archives only open with the system unzip tool
        print('zipfile failed, trying unzip:', e)
        if subprocess.run(['unzip', '-q', '-o', str(path), '-d', str(out_dir)]).returncode not in (0, 1):
            raise RuntimeError(f'Could not extract {path}, the file may be damaged') from e
    for inner in list(out_dir.rglob('*.zip')):
        unpack(inner, inner.parent)
        inner.unlink()


def download(url, dest, tries=30, timeout=60):
    """Download ``url`` to ``dest`` (used for the SAM checkpoint). If the connection drops, the download continues
    from where it stopped instead of starting again."""
    import urllib.request
    dest = Path(dest)
    if dest.exists():
        return dest
    part = Path(str(dest) + '.part')
    print('downloading', url)
    for _ in range(tries):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                total = have + int(r.headers.get('Content-Length', 0))
                with open(part, 'ab' if have and r.status == 206 else 'wb') as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            if part.stat().st_size >= total:
                break
        except Exception as e:  # noqa: BLE001 - any network error: wait and retry
            size = part.stat().st_size / 1e6 if part.exists() else 0
            print(f'  download interrupted at {size:.0f} MB ({type(e).__name__}), retrying')
            time.sleep(2)
    else:
        raise RuntimeError(f'Could not download {url}; download it manually to {dest}')
    part.rename(dest)
    return dest


# ----------------------------------------------------------------------------------------------------------------------
# Portable paths (result files should not contain paths from my own computer)
# ----------------------------------------------------------------------------------------------------------------------
def portable(p, roots: dict) -> str:
    """Path relative to a named root folder, e.g. ``data/CRACK500/...``."""
    p = Path(p)
    for name, root in roots.items():
        try:
            return f'{name}/' + p.resolve().relative_to(Path(root).resolve()).as_posix()
        except (ValueError, OSError):
            continue
    return p.name


def portable_df(df, roots: dict, cols=('image', 'mask', 'image_use', 'mask_use')):
    """Copy of a table with its path columns made portable (used before saving CSV files)."""
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = [portable(v, roots) if isinstance(v, str) and v else v for v in out[c]]
    return out
