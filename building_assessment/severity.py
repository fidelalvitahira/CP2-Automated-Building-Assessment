# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""From a predicted mask to a condition grade: severity measurement, rating thresholds, 0-7 ratings and the BCI.

* Crack width = 2 x the largest distance-transform value on the crack's skeleton (the distance from the centre line
  to the crack edge, doubled). Crack length = length of the skeleton (diagonal steps count sqrt 2).
  Both are divided by the image diagonal, so they do not depend on the image size.
* Spalling and corrosion staining = share of the image area they cover.
* Thresholds = the 1/7 ... 6/7 quantiles of the non-zero severities on the train + validation predictions (never
  the test set). This splits each measure into 7 bands.
* Rating 7 = defect absent, 6 ... 0 = increasingly severe band. R_crack = the worse of the width and length ratings.
* BCI = weighted mean of the ratings of the defects that are present (weights from Faqih and Zayed, 2021).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import remove_small_objects, skeletonize

from .config import DEFECTS, SEV_VARS, TARGETS, W_EQ, W_LIT

# neighbour offsets on the skeleton and their step length (diagonal = sqrt 2)
_NB = {(0, 1): 1.0, (1, 0): 1.0, (1, 1): math.sqrt(2), (1, -1): math.sqrt(2)}


def postprocess(pred, min_component_px=16, min_component_frac=2e-5):
    """Remove tiny specks: connected regions smaller than max(16 px, 2e-5 x image area) are set to background."""
    h, w = pred.shape
    min_px = max(min_component_px, int(min_component_frac * h * w))
    out = pred.copy()
    for c in TARGETS:
        m = pred == c
        if m.any():
            keep = remove_small_objects(m, min_size=min_px, connectivity=2)
            out[m & ~keep] = 0
    return out


def skeleton_length(sk):
    """Length of a skeleton: orthogonal neighbour steps count 1, diagonal steps sqrt(2)."""
    sk = sk.astype(bool)
    H, W = sk.shape
    L = 0.0
    for (dy, dx), d in _NB.items():
        ys, ye = (dy, H) if dy >= 0 else (0, H + dy)
        xs, xe = (dx, W) if dx >= 0 else (0, W + dx)
        L += d * np.count_nonzero(sk[ys - dy:ye - dy, xs - dx:xe - dx] & sk[ys:ye, xs:xe])
    return L


def crack_severity(crack_mask) -> dict:
    """Maximum crack width and total crack length of a crack mask (the skeleton is computed once for all cracks)."""
    H, W = crack_mask.shape
    diag = math.hypot(H, W)
    lab, n = ndi.label(crack_mask, structure=np.ones((3, 3)))
    if n == 0:
        return dict(crack_width_px=0.0, crack_length_px=0.0, crack_width_norm=0.0, crack_length_norm=0.0, crack_components=0)
    dist = ndi.distance_transform_edt(crack_mask)
    sk = skeletonize(crack_mask.astype(bool))
    skl = lab[sk]
    has = np.bincount(skl, minlength=n + 1) > 0
    has[0] = False
    wmax = np.zeros(n + 1)
    np.maximum.at(wmax, skl, dist[sk])
    lens = np.zeros(n + 1)
    for (dy, dx), d in _NB.items():          # per-component skeleton_length()
        ys, ye = (dy, H) if dy >= 0 else (0, H + dy)
        xs, xe = (dx, W) if dx >= 0 else (0, W + dx)
        pair = sk[ys - dy:ye - dy, xs - dx:xe - dx] & sk[ys:ye, xs:xe]
        lens += d * np.bincount(lab[ys:ye, xs:xe][pair], minlength=n + 1)
    widths, lengths = 2 * wmax[has], np.maximum(lens[has], 1.0)
    Wmax, Ltot = (float(widths.max()), float(lengths.sum())) if len(widths) else (0.0, 0.0)
    return dict(crack_width_px=Wmax, crack_length_px=Ltot, crack_width_norm=Wmax / diag, crack_length_norm=Ltot / diag,
                crack_components=len(widths))


def severity(pred) -> dict:
    """Severity measures of a class mask: crack width and length (normalised by the image diagonal) and
    the spalling and corrosion area ratios.
    """
    s = crack_severity(pred == 1)
    s['spalling_area_ratio'] = float((pred == 2).sum()) / pred.size
    s['corrosion_area_ratio'] = float((pred == 3).sum()) / pred.size
    return s


# ----------------------------------------------------------------------------------------------------------------------
# Thresholds, ratings and BCI
# ----------------------------------------------------------------------------------------------------------------------
def fit_thresholds(sev_df: pd.DataFrame) -> dict:
    """6 cut-points per severity variable = 1/7 ... 6/7 quantiles of the non-zero development values."""
    th = {}
    for v in SEV_VARS:
        nz = sev_df.loc[sev_df[v] > 0, v].values
        th[v] = np.quantile(nz, np.arange(1, 7) / 7).tolist() if len(nz) else [np.inf] * 6
        th[v + '_n_nonzero'] = int(len(nz))
    return th


def rate(value, v, th) -> int:
    """0-7 rating of one severity value: 7 = defect absent, otherwise 6 ... 0 from the six quantile thresholds of `v`."""
    if value <= 0:
        return 7
    return 6 - int(np.searchsorted(th[v], value, side='right'))


def ratings(sev, th) -> dict:
    """Ratings of every severity measure; R_crack is the worse (lower) of the width and length ratings."""
    r_w, r_l = rate(sev['crack_width_norm'], 'crack_width_norm', th), rate(sev['crack_length_norm'], 'crack_length_norm', th)
    return {'R_crack_width': r_w, 'R_crack_length': r_l, 'R_crack': min(r_w, r_l),
            'R_spalling': rate(sev['spalling_area_ratio'], 'spalling_area_ratio', th),
            'R_corrosion_staining': rate(sev['corrosion_area_ratio'], 'corrosion_area_ratio', th)}


def bci(rt, weights) -> float:
    """Building Condition Index: weighted mean of the ratings of the defects present (7.0 if none is present)."""
    present = {k: rt[f'R_{k}'] for k in weights if rt[f'R_{k}'] < 7}
    if not present:
        return 7.0
    # rounded to 10 decimals so a single-defect BCI is exactly its rating (no 2.9999999999999996 in the tables)
    return round(sum(weights[k] * r for k, r in present.items()) / sum(weights[k] for k in present), 10)


def assess(sev, th) -> dict:
    """Ratings plus the BCI with literature weights and with equal weights."""
    rt = ratings(sev, th)
    return dict(**rt, BCI_literature=bci(rt, W_LIT), BCI_equal=bci(rt, W_EQ))


def assess_frame(sev_df: pd.DataFrame, th: dict, weights=None) -> pd.DataFrame:
    """``assess`` for a whole table at once (same results, but fast enough for the 200-resample stability test)."""
    def r(v):
        x = sev_df[v].to_numpy(float)
        return np.where(x <= 0, 7, 6 - np.searchsorted(np.asarray(th[v]), x, side='right'))

    out = pd.DataFrame(index=sev_df.index)
    out['R_crack_width'], out['R_crack_length'] = r('crack_width_norm'), r('crack_length_norm')
    out['R_crack'] = np.minimum(out.R_crack_width, out.R_crack_length)
    out['R_spalling'], out['R_corrosion_staining'] = r('spalling_area_ratio'), r('corrosion_area_ratio')
    R = out[[f'R_{d}' for d in DEFECTS]].to_numpy(float)
    present = R < 7
    for name, w in [('BCI_literature', W_LIT), ('BCI_equal', W_EQ)] if weights is None else [('BCI', weights)]:
        wv = np.array([w[d] for d in DEFECTS])
        num, den = (R * wv * present).sum(1), (wv * present).sum(1)
        out[name] = np.round(np.where(den > 0, num / np.where(den > 0, den, 1), 7.0), 10)
    out['n_defect_types'] = present.sum(1)
    return out


def run_severity(ctx, predictor, df, binary, load, keep_preds=None, raw_store=None, raw_splits=('val',)):
    """Predict, post-process and measure every image of ``df``.

    The GPU predicts in batches while background threads read the next images and a CPU pool does the measuring.
    ``keep_preds`` collects the post-processed masks (reused by the monotonicity test); ``raw_store`` keeps the raw
    masks of the validation images for the post-processing check.
    """
    from .io_utils import prefetch
    from .training import predict_many
    cfg = ctx.cfg
    recs = list(df[['image_use', 'mask_use', 'source', 'split']].itertuples(index=False))

    def post(raw):
        pred = postprocess(raw, cfg['min_component_px'], cfg['min_component_frac'])
        return pred, severity(pred)

    futs = []
    with ThreadPoolExecutor(cfg['cpu_threads']) as ex:
        imgs = prefetch(load, [r.image_use for r in recs], workers=cfg['io_threads'])
        for r, raw in zip(recs, predict_many(predictor, imgs)):
            if raw_store is not None and r.split in raw_splits:
                raw_store[r.image_use] = raw
            futs.append(ex.submit(post, raw))
        rows = []
        for r, f in zip(recs, futs):
            pred, sev = f.result()
            if keep_preds is not None:
                keep_preds[r.image_use] = pred
            rows.append(dict(image=r.image_use, mask=r.mask_use, binary=binary, source=r.source, split=r.split, **sev))
    return pd.DataFrame(rows)


def threshold_stability(dev_sev: pd.DataFrame, test_sev: pd.DataFrame, n_boot=200, seed=0) -> tuple[pd.DataFrame, dict]:
    """How much do the thresholds (and the test grades) depend on which development images happened to be used?

    The development images are resampled with replacement 200 times; each time the thresholds are refitted and the
    test set is graded again. Reported: the share of test images whose rounded grade changes.
    """
    base = assess_frame(test_sev, fit_thresholds(dev_sev))
    rng = np.random.default_rng(seed)
    cuts = {v: [] for v in SEV_VARS}
    grade_change, abs_diff = [], []
    for _ in range(n_boot):
        th = fit_thresholds(dev_sev.iloc[rng.integers(0, len(dev_sev), len(dev_sev))])
        for v in SEV_VARS:
            cuts[v].append(th[v])
        a = assess_frame(test_sev, th)
        grade_change.append((a.BCI_literature.round() != base.BCI_literature.round()).mean())
        abs_diff.append((a.BCI_literature - base.BCI_literature).abs().mean())
    rows = []
    for v in SEV_VARS:
        c = np.array(cuts[v], float)
        for k in range(6):
            x = c[:, k][np.isfinite(c[:, k])]          # inf = no development values for this defect (crack-only run)
            if len(x) == 0:
                rows.append(dict(variable=v, cut=f'q{k + 1}/7', median=np.nan, ci_low=np.nan, ci_high=np.nan, cv=np.nan))
                continue
            rows.append(dict(variable=v, cut=f'q{k + 1}/7', median=np.median(x), ci_low=np.quantile(x, .025),
                             ci_high=np.quantile(x, .975), cv=np.std(x) / np.mean(x) if np.mean(x) else np.nan))
    summary = dict(n_boot=n_boot, mean_share_test_grade_changed=float(np.mean(grade_change)),
                   share_grade_changed_ci=[float(np.quantile(grade_change, .025)), float(np.quantile(grade_change, .975))],
                   mean_abs_BCI_change=float(np.mean(abs_diff)))
    return pd.DataFrame(rows), summary
