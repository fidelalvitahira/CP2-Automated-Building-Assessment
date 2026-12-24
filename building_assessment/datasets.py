# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Augmentation, the on-disk image cache, the PyTorch Dataset and the data loaders (with balanced sampling).

The Dataset class has to live in an importable module (not in the notebook): on Windows the data-loader worker
processes are started fresh and can only load classes they can import.
"""
from __future__ import annotations

import hashlib
import time

import cv2
import numpy as np
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from .config import CLASSES, TARGETS, Context
from .io_utils import prefetch, read_rgb

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------------------------------------------------
def transforms(ctx: Context):
    """Returns (training transform, evaluation transform for datasets, evaluation transform for single images).

    Training augmentation:
    * from the CP1 proposal: random zoom 0.9-1.2 and rotation +-10 degrees (p = 0.7), horizontal flip;
    * added for the final model (``strong_aug``): vertical flip, brightness/contrast +-20% (p = 0.5) and, with
      p = 0.2, a Gaussian or motion blur. These imitate the lighting and focus of photos taken in the field.
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    S = ctx.img_size
    aug = [A.Resize(S, S), A.Affine(scale=(0.9, 1.2), rotate=(-10, 10), p=0.7), A.HorizontalFlip(p=0.5)]
    if ctx.cfg['strong_aug']:
        aug += [A.VerticalFlip(p=0.5), A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5)], p=0.2)]
    # the datasets return uint8 tensors (4x less data to copy); GpuNorm normalises them on the GPU
    train_tf = A.Compose(aug + [ToTensorV2()])
    eval_ds_tf = A.Compose([A.Resize(S, S), ToTensorV2()])
    eval_tf = A.Compose([A.Resize(S, S), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])
    return train_tf, eval_ds_tf, eval_tf


class GpuNorm:
    """ImageNet normalisation of a uint8 batch, done on the GPU (same result as ``A.Normalize()``)."""

    def __init__(self, device):
        import torch
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1) * 255
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1) * 255

    def __call__(self, x):
        return (x.float() - self.mean) / self.std


# ----------------------------------------------------------------------------------------------------------------------
# Cached dataset: every image is decoded and resized once, then read from a .npy file in every epoch
# ----------------------------------------------------------------------------------------------------------------------
class CachedSegDataset(Dataset):
    """Images and masks served from pre-resized ``.npy`` files (memory-mapped, so they are not all loaded into RAM)."""

    def __init__(self, n, ip, mp, tf):
        self.n, self.ip, self.mp, self.tf = n, ip, mp, tf
        self._X = self._Y = None

    def __len__(self):
        return self.n

    def __getstate__(self):          # do not copy the open files into the worker processes
        s = self.__dict__.copy()
        s['_X'] = s['_Y'] = None
        return s

    def __getitem__(self, i):
        if self._X is None:
            cv2.setNumThreads(1)     # one OpenCV thread per worker, otherwise the workers fight over the CPU
            self._X, self._Y = np.load(self.ip, mmap_mode='r'), np.load(self.mp, mmap_mode='r')
        o = self.tf(image=np.array(self._X[i]), mask=np.array(self._Y[i]))
        return o['image'], o['mask'].long()


def _load_pair_resized(args):
    """Read one image and its mask and resize both to S x S (bilinear for the image, nearest for the mask)."""
    ip, mp, binary, S = args
    img = read_rgb(ip)
    m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(mp)
    if binary:                       # CRACK500 masks are 0/255: turn them into 0 = background, 1 = crack
        m = (m > 0).astype(np.uint8)
    if m.shape[:2] != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return (cv2.resize(img, (S, S), interpolation=cv2.INTER_LINEAR),
            cv2.resize(m, (S, S), interpolation=cv2.INTER_NEAREST))


def build_array_cache(ctx: Context, images, masks, binary):
    """Write every resized image/mask into two ``.npy`` files. The folder name is a hash of the image size and the
    file list, so the cache is reused automatically as long as the data do not change."""
    S = ctx.img_size
    h = hashlib.md5(f'{S}|{binary}|'.encode())
    for a, b in zip(images, masks):
        h.update(f'{a}|{b}\n'.encode())
    d = ctx.local_cache / f'seg_{h.hexdigest()[:16]}'
    ip, mp = d / 'images.npy', d / 'masks.npy'
    if (d / '.done').exists():
        return ip, mp
    d.mkdir(parents=True, exist_ok=True)
    n, t0 = len(images), time.time()
    X = np.lib.format.open_memmap(ip, mode='w+', dtype=np.uint8, shape=(n, S, S, 3))
    Y = np.lib.format.open_memmap(mp, mode='w+', dtype=np.uint8, shape=(n, S, S))
    for i, (img, m) in enumerate(prefetch(_load_pair_resized, [(a, b, binary, S) for a, b in zip(images, masks)],
                                          workers=ctx.cfg['io_threads'])):
        X[i], Y[i] = img, m
        if i % 1000 == 0:
            print(f'  caching {i}/{n} images to local disk')
    X.flush()
    Y.flush()
    del X, Y
    (d / '.done').touch()
    print(f'  cached {n} images in {time.time() - t0:.0f}s')
    return ip, mp


def seg_dataset(ctx: Context, df, tf, binary):
    """CachedSegDataset for a table with ``image_use`` / ``mask_use`` columns (builds the cache if needed)."""
    images, masks = list(df['image_use']), list(df['mask_use'])
    ip, mp = build_array_cache(ctx, images, masks, binary) if images else (None, None)
    return CachedSegDataset(len(images), str(ip) if ip else None, str(mp) if mp else None, tf)


def split_dataset(ctx: Context, crack_df, cb_df, split, tf):
    """CRACK500 (binary masks) followed by CODEBRIM (multi-class SAM masks) for one split."""
    return ConcatDataset([seg_dataset(ctx, crack_df[crack_df.split == split], tf, True),
                          seg_dataset(ctx, cb_df[cb_df.split == split], tf, False)])


# ----------------------------------------------------------------------------------------------------------------------
# Balanced sampling
# ----------------------------------------------------------------------------------------------------------------------
def train_class_sets(crack_df, cb_df):
    """The defect classes in each training image, in the same order as the training dataset."""
    return [{1}] * int((crack_df.split == 'train').sum()) + [set(c) for c in cb_df.loc[cb_df.split == 'train', 'classes']]


def sample_weights(sets, verbose=True):
    """Sampling weight of each training image = 1/sqrt(f), where f is the number of training images that contain the
    rarest defect class of that image. Crack images are very common, so images with spalling or corrosion are drawn
    more often than with uniform sampling."""
    import torch
    freq = {c: max(1, sum(c in s for s in sets)) for c in TARGETS}
    base = max(freq.values()) ** -0.5
    w = torch.tensor([max([freq[c] ** -0.5 for c in s], default=base) for s in sets], dtype=torch.double)
    if verbose:
        print('balanced sampling, images per class:', {CLASSES[c]: f for c, f in freq.items()},
              '| relative weights:', {CLASSES[c]: round(freq[c] ** -0.5 / base, 2) for c in TARGETS})
    return w


# ----------------------------------------------------------------------------------------------------------------------
# Data loaders
# ----------------------------------------------------------------------------------------------------------------------
def make_loader(ctx: Context, ds, train, persistent=True, weights=None):
    """DataLoader for ``ds``. With ``weights`` a weighted random sampler replaces normal shuffling."""
    cfg = ctx.cfg
    nw = cfg['num_workers'] if (train or persistent) else min(cfg['eval_workers'], cfg['num_workers'])
    sampler = None
    if weights is not None:
        assert len(weights) == len(ds), (len(weights), len(ds))
        sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True)
    return DataLoader(ds, batch_size=cfg['batch_size'], shuffle=train and sampler is None, sampler=sampler,
                      num_workers=nw, pin_memory=ctx.device.type == 'cuda',
                      drop_last=(train and len(ds) > cfg['batch_size']), persistent_workers=persistent and nw > 0,
                      prefetch_factor=cfg['prefetch_factor'] if nw > 0 else None)


def shutdown_loader(ld):
    """Stop a loader's worker processes straight away (each one holds about 0.5 GB of RAM)."""
    if ld is None:
        return
    it = getattr(ld, '_iterator', None)
    if it is not None and hasattr(it, '_shutdown_workers'):
        it._shutdown_workers()
    ld._iterator = None


def build_loaders(ctx: Context, crack_df, cb_df):
    """Train / val / test datasets and loaders. Only the training loader augments and uses balanced sampling."""
    train_tf, eval_ds_tf, _ = transforms(ctx)
    ds = {sp: split_dataset(ctx, crack_df, cb_df, sp, train_tf if sp == 'train' else eval_ds_tf) for sp in ['train', 'val', 'test']}
    weights = sample_weights(train_class_sets(crack_df, cb_df)) if ctx.cfg['balanced_sampling'] else None
    loaders = {sp: make_loader(ctx, d, sp == 'train', persistent=sp != 'test', weights=weights if sp == 'train' else None)
               for sp, d in ds.items()}
    return ds, loaders


def eval_loader(ctx: Context, df, binary):
    """Loader without augmentation, for evaluating one table of images and masks."""
    _, eval_ds_tf, _ = transforms(ctx)
    return make_loader(ctx, seg_dataset(ctx, df, eval_ds_tf, binary), False, persistent=False)
