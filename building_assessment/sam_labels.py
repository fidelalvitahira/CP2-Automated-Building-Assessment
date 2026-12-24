# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Pixel masks for CODEBRIM from its bounding boxes, using the Segment Anything Model (SAM).

CODEBRIM only gives a box around each defect, but the segmentation model needs a label for every pixel. Each box is
therefore given to SAM (ViT-H) as a prompt, and SAM returns the defect's outline inside the box. These masks are
*pseudo*-labels: CODEBRIM results measure agreement with SAM, not with a human, and the report says so.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import CLASSES, IGN, TARGETS, Context
from .io_utils import download, prefetch, read_rgb, resize_max, write_rgb

SAM_URLS = {'vit_h': 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth',
            'vit_b': 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth'}


def load_sam(ctx: Context):
    """Load SAM (the checkpoint, about 2.4 GB, is downloaded the first time) and return a SamPredictor."""
    from segment_anything import SamPredictor, sam_model_registry
    kind = ctx.cfg['sam_model_type']
    ck = download(SAM_URLS[kind], ctx.dirs['cache'] / Path(SAM_URLS[kind]).name)
    if ctx.device.type != 'cuda' and kind == 'vit_h':
        print('NOTE: SAM ViT-H without an NVIDIA GPU is slow.')
    sam = sam_model_registry[kind](checkpoint=str(ck)).to(ctx.device).eval()
    return SamPredictor(sam)


def sam_ctx(ctx: Context):
    """Half-precision mode for SAM on the GPU (faster, same masks for our purpose)."""
    import torch
    return torch.autocast(device_type='cuda', dtype=torch.float16,
                          enabled=ctx.device.type == 'cuda' and ctx.cfg['sam_fp16'])


def sam_masks_for_image(predictor, img, boxes, excluded_as_ignore=True):
    """Build one class mask (0 background, 1 crack, 2 spalling, 3 corrosion, 255 ignore) for an image from its boxes.

    Returns the mask and one record per box (SAM's confidence and how much of the box the mask fills), which are
    used for the quality audit.
    """
    h, w = img.shape[:2]
    out = np.zeros((h, w), np.uint8)
    recs = []
    predictor.set_image(img)
    layers = {c: np.zeros((h, w), bool) for c in TARGETS}
    ignore = np.zeros((h, w), bool)
    for b in boxes:
        x0, y0, x1, y1 = b['box']
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        # boxes with only out-of-scope labels (e.g. efflorescence) are not segmented, just ignored
        if b['excluded_only']:
            ignore[y0:y1, x0:x1] = True
            continue
        # SAM proposes three masks per prompt; keep the one it is most confident about, clipped to the box
        m, scores, _ = predictor.predict(box=np.array([x0, y0, x1, y1]), multimask_output=True)
        k = int(np.argmax(scores))
        mk = m[k].copy()
        clip = np.zeros_like(mk)
        clip[y0:y1, x0:x1] = True
        mk &= clip
        box_area = max(1, (x1 - x0) * (y1 - y0))
        for c in b['targets']:
            layers[c] |= mk
            recs.append(dict(cls=c, score=float(scores[k]), fill_ratio=mk.sum() / box_area))
    if excluded_as_ignore:
        out[ignore] = IGN
    for c in [3, 2, 1]:          # crack is drawn last so thin cracks are not painted over by larger regions
        out[layers[c]] = c
    return out, recs


def build_codebrim_cache(ctx: Context, cb_df: pd.DataFrame) -> pd.DataFrame:
    """Create the SAM mask of every CODEBRIM image once and store it on disk (later runs just read the files).

    Adds two columns to the table: ``cache_image`` (the resized image) and ``mask`` (its SAM mask).
    """
    cache = ctx.dirs['cache'] / 'codebrim'
    (cache / 'images').mkdir(parents=True, exist_ok=True)
    (cache / 'masks_sam').mkdir(parents=True, exist_ok=True)
    names = [Path(p).stem for p in cb_df.image]
    have_i, have_m = set(os.listdir(cache / 'images')), set(os.listdir(cache / 'masks_sam'))
    todo = [k for k, nm in enumerate(names) if not (f'{nm}.jpg' in have_i and f'{nm}.png' in have_m)]
    print(f'CODEBRIM SAM cache: {len(names) - len(todo)} done, {len(todo)} to do')
    records = []
    if todo:
        predictor = load_sam(ctx)
        t0 = time.time()
        sub = [cb_df.iloc[k] for k in todo]
        load = lambda p: resize_max(read_rgb(p), ctx.cfg['sam_max_side'])  # noqa: E731
        for j, (r, (img_s, s)) in enumerate(zip(sub, prefetch(load, [r.image for r in sub], workers=4, ahead=16))):
            name = names[todo[j]]
            # the boxes are given in original-image pixels, so scale them to the resized image
            boxes = [dict(b, box=[int(round(v * s)) for v in b['box']]) for b in r.boxes]
            with sam_ctx(ctx):
                mask, recs = sam_masks_for_image(predictor, img_s, boxes, ctx.cfg['excluded_as_ignore'])
            img_c, s2 = resize_max(img_s, ctx.cfg['cache_max_side'])
            if s2 < 1:
                mask = cv2.resize(mask, (img_c.shape[1], img_c.shape[0]), interpolation=cv2.INTER_NEAREST)
            write_rgb(cache / 'images' / f'{name}.jpg', img_c)
            cv2.imwrite(str(cache / 'masks_sam' / f'{name}.png'), mask)
            records += [dict(rc, image=name) for rc in recs]
            if j % 100 == 0:
                print(f'{j}/{len(todo)} images ({(time.time() - t0) / (j + 1):.2f} s/image)')
        del predictor
        free_gpu(ctx)
    cb_df = cb_df.copy()
    cb_df['cache_image'] = [str(cache / 'images' / f'{nm}.jpg') for nm in names]
    cb_df['mask'] = [str(cache / 'masks_sam' / f'{nm}.png') for nm in names]
    rec_path = cache / 'sam_box_records.csv'
    if records:
        pd.DataFrame(records).to_csv(rec_path, mode='a', index=False, header=not rec_path.exists())
    return cb_df


def sam_audit(ctx: Context):
    """Quality check of the SAM masks: per class, SAM's mean confidence and how much of each box the mask fills.

    A mask that fills less than 5% or more than 95% of its box is flagged as a possible under- or over-segmentation;
    the flagged boxes are listed in review/sam_flagged_boxes.csv for a visual check.
    """
    rec_path = ctx.dirs['cache'] / 'codebrim' / 'sam_box_records.csv'
    if not rec_path.exists():
        return None
    rec = pd.read_csv(rec_path).drop_duplicates()
    rec['flag'] = np.where(rec.fill_ratio < 0.05, 'possible under-seg', np.where(rec.fill_ratio > 0.95, 'possible over-seg', ''))
    audit = rec.groupby('cls').agg(boxes=('score', 'size'), mean_score=('score', 'mean'), mean_fill=('fill_ratio', 'mean'),
                                   flagged=('flag', lambda f: (f != '').sum()))
    audit['flagged_share'] = audit.flagged / audit.boxes
    audit.index = [CLASSES[i] for i in audit.index]
    ctx.save_csv(audit, 'sam_audit_summary.csv', index=True)
    rec[rec.flag != ''].to_csv(ctx.dirs['review'] / 'sam_flagged_boxes.csv', index=False)
    return audit


# ----------------------------------------------------------------------------------------------------------------------
# Helpers for scoring predicted cracks against the human CODEBRIM boxes (Section 6.2 of the notebook)
# ----------------------------------------------------------------------------------------------------------------------
def image_size(path):
    """(width, height) of an image, read from the file header without decoding the whole image."""
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def crack_boxes(boxes, scale, shape):
    """The crack boxes of an image, scaled to the resized image and clipped to its size ``shape`` (h, w)."""
    h, w = shape[:2]
    out = []
    for b in boxes:
        if 1 not in b['targets']:
            continue
        x0, y0, x1, y1 = [int(round(v * scale)) for v in b['box']]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1, y1))
    return out


def free_gpu(ctx):
    """Release memory that is no longer used (Python objects and the CUDA cache)."""
    import gc

    import torch
    gc.collect()
    if ctx.device.type == 'cuda':
        torch.cuda.empty_cache()
