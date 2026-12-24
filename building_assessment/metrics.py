# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Segmentation metrics, bootstrap confidence intervals, a tolerance-based crack F1 and rater-agreement statistics.

All confidence intervals resample whole *images* (not pixels), because pixels from the same photo are not
independent observations.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .config import CLASSES, IGN, NUM_CLASSES, TARGETS

CRACK = 1
NO_CRACK = [c for c in TARGETS if c != CRACK]     # spalling, corrosion staining


# ----------------------------------------------------------------------------------------------------------------------
# Confusion matrices (rows = reference class, columns = predicted class)
# ----------------------------------------------------------------------------------------------------------------------
def confusion(pred, y, n=NUM_CLASSES):
    """Confusion matrix of a whole batch (ignore pixels are skipped). Works on torch tensors."""
    import torch
    v = y != IGN
    return torch.bincount(y[v] * n + pred[v], minlength=n * n).reshape(n, n)


def per_image_confusion(pred, y, n=NUM_CLASSES):
    """One confusion matrix per image of the batch, (B, n, n), computed with a single bincount."""
    import torch
    B = y.shape[0]
    v = y != IGN
    b = torch.arange(B, device=y.device).view(B, *([1] * (y.dim() - 1))).expand_as(y)
    idx = (b * n * n + y.clamp(max=n - 1) * n + pred)[v]
    return torch.bincount(idx, minlength=B * n * n).reshape(B, n, n)


def drop_class(cms, c=CRACK):
    """Copy of the confusion matrices with class ``c`` removed (its row and column set to zero).
    Used for 'Combined (no CODEBRIM crack)', where CODEBRIM's doubtful SAM crack masks are left out."""
    out = np.array(cms, dtype=np.float64, copy=True)
    out[..., c, :] = 0
    out[..., :, c] = 0
    return out


def _rates(cm):
    """IoU, Dice, precision and recall per class for cm of shape (..., n, n); NaN if a class is absent."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    fp = cm.sum(-2) - tp
    fn = cm.sum(-1) - tp
    present = cm.sum(-1) > 0
    with np.errstate(invalid='ignore', divide='ignore'):
        iou = np.where(present, tp / np.maximum(tp + fp + fn, 1), np.nan)
        dice = np.where(present, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
        prec = np.where(present, tp / np.maximum(tp + fp, 1), np.nan)
        rec = np.where(present, tp / np.maximum(tp + fn, 1), np.nan)
    return iou, dice, prec, rec, tp


def _nanmean(a, axis=None):
    """Mean that skips NaN values (and returns NaN, without a warning, if every value is NaN)."""
    a = np.asarray(a, dtype=np.float64)
    with np.errstate(all='ignore'):
        cnt = np.sum(~np.isnan(a), axis=axis)
        s = np.nansum(a, axis=axis)
        return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def metrics_from_cm(cm) -> dict:
    """Per-class and mean metrics from one confusion matrix. The headline 'mIoU_defects' is the mean IoU over the
    three defect classes (background is not included)."""
    if hasattr(cm, 'cpu'):
        cm = cm.cpu().numpy()
    cm = np.asarray(cm, dtype=np.float64)
    iou, dice, prec, rec, tp = _rates(cm)
    out = {}
    for i, c in enumerate(CLASSES):
        out.update({f'IoU_{c}': iou[i], f'Dice_{c}': dice[i], f'Precision_{c}': prec[i], f'Recall_{c}': rec[i]})
    t = TARGETS
    with np.errstate(all='ignore'):
        out['mIoU_defects'] = _nanmean(iou[t])
        out['mDice_defects'] = _nanmean(dice[t])
        out['mIoU_defects_excl_crack'] = _nanmean(iou[NO_CRACK])
        out['mDice_defects_excl_crack'] = _nanmean(dice[NO_CRACK])
        out['mPrecision_defects'] = _nanmean(prec[t])
        out['mRecall_defects'] = _nanmean(rec[t])
        out['mIoU_all_k+1'] = _nanmean(iou)
    out['pixel_accuracy'] = float(tp.sum() / max(cm.sum(), 1))
    return {k: float(v) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------------------------------
# Crack threshold: precision/recall/IoU for every threshold from two histograms (no probability maps are stored)
# ----------------------------------------------------------------------------------------------------------------------
def crack_hist(p_crack, y, bins=200):
    """Histograms of p(crack) over reference-crack pixels and over all other valid pixels (torch tensors)."""
    import torch
    idx = (p_crack * bins).long().clamp_(0, bins - 1)
    valid = y != IGN
    pos = torch.bincount(idx[valid & (y == CRACK)], minlength=bins)
    neg = torch.bincount(idx[valid & (y != CRACK)], minlength=bins)
    return pos, neg


def crack_iou_by_threshold(pos, neg, grid) -> pd.DataFrame:
    """Crack IoU, precision and recall of the rule 'crack if p(crack) >= t' for every t in ``grid``."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    bins = len(pos)
    tail_pos, tail_neg = np.cumsum(pos[::-1])[::-1], np.cumsum(neg[::-1])[::-1]   # pixel counts with bin >= k
    rows = []
    for t in grid:
        k = min(bins - 1, int(np.ceil(t * bins - 1e-9)))
        tp, fp = tail_pos[k], tail_neg[k]
        fn = pos.sum() - tp
        rows.append(dict(t=float(t), IoU_crack=tp / max(tp + fp + fn, 1), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1)))
    return pd.DataFrame(rows)


def best_crack_threshold(pos, neg, grid) -> tuple[float, pd.DataFrame]:
    """The threshold with the highest crack IoU (if several tie, the one closest to 0.5)."""
    tab = crack_iou_by_threshold(pos, neg, grid)
    best = tab.IoU_crack.max()
    cand = tab[np.isclose(tab.IoU_crack, best)]
    return float(cand.iloc[(cand.t - 0.5).abs().argsort().iloc[0]].t), tab


# ----------------------------------------------------------------------------------------------------------------------
# Bootstrap confidence intervals and the paired bootstrap test
# ----------------------------------------------------------------------------------------------------------------------
HEADLINE = (['mIoU_defects', 'mDice_defects'] + [f'IoU_{CLASSES[c]}' for c in TARGETS] + [f'Dice_{CLASSES[c]}' for c in TARGETS]
            + ['mIoU_defects_excl_crack'])


def _headline_batch(cms):
    """Headline metrics for a stack of confusion matrices (R, n, n): a dict of (R,) arrays."""
    iou, dice, *_ = _rates(cms)
    out = {'mIoU_defects': _nanmean(iou[:, TARGETS], axis=1), 'mDice_defects': _nanmean(dice[:, TARGETS], axis=1),
           'mIoU_defects_excl_crack': _nanmean(iou[:, NO_CRACK], axis=1)}
    for c in TARGETS:
        out[f'IoU_{CLASSES[c]}'] = iou[:, c]
        out[f'Dice_{CLASSES[c]}'] = dice[:, c]
    return out


def _boot_weights(n_items, n_boot, seed):
    """How often each image is drawn in each bootstrap resample, as a (n_boot, n_items) matrix. Summing the
    per-image confusion matrices with these weights gives every resample in one matrix product."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_items, np.full(n_items, 1 / n_items), size=n_boot).astype(np.float64)


def bootstrap_ci(per_image_cms, n_boot=1000, ci=0.95, seed=0) -> pd.DataFrame:
    """Estimate and 95% percentile confidence interval of each headline metric, resampling test images."""
    cms = np.asarray(per_image_cms, dtype=np.float64)
    N = len(cms)
    point = _headline_batch(cms.sum(0, keepdims=True))
    W = _boot_weights(N, n_boot, seed)
    boot = _headline_batch((W @ cms.reshape(N, -1)).reshape(n_boot, NUM_CLASSES, NUM_CLASSES))
    a = (1 - ci) / 2
    rows = []
    for k in HEADLINE:
        b = boot[k][~np.isnan(boot[k])]
        lo, hi = (np.quantile(b, [a, 1 - a]) if len(b) else (np.nan, np.nan))
        rows.append(dict(metric=k, estimate=float(point[k][0]), ci_low=float(lo), ci_high=float(hi), n_images=N))
    return pd.DataFrame(rows)


def paired_bootstrap(cms_a, cms_b, metric='mIoU_defects', n_boot=1000, ci=0.95, seed=0) -> dict:
    """Difference A - B between two models on the SAME test images, with a 95% CI and a two-sided p-value.

    Both models are scored on the same resampled images in every round, so the test accounts for some images
    simply being harder than others.
    """
    A, B = np.asarray(cms_a, dtype=np.float64), np.asarray(cms_b, dtype=np.float64)
    assert A.shape == B.shape, 'paired comparison needs predictions on the same images'
    N = len(A)
    W = _boot_weights(N, n_boot, seed)
    da = _headline_batch((W @ A.reshape(N, -1)).reshape(n_boot, NUM_CLASSES, NUM_CLASSES))[metric]
    db = _headline_batch((W @ B.reshape(N, -1)).reshape(n_boot, NUM_CLASSES, NUM_CLASSES))[metric]
    d = da - db
    d = d[~np.isnan(d)]
    est = _headline_batch(A.sum(0, keepdims=True))[metric][0] - _headline_batch(B.sum(0, keepdims=True))[metric][0]
    a = (1 - ci) / 2
    if not len(d):
        return dict(metric=metric, difference=float(est), ci_low=np.nan, ci_high=np.nan, p_value=np.nan, significant=False)
    # two-sided p-value: twice the share of resamples on the "wrong" side of zero (ties split between both sides)
    below, above, tie = (d < 0).mean(), (d > 0).mean(), (d == 0).mean()
    p = float(min(1.0, 2 * min(below + tie / 2, above + tie / 2)))
    lo, hi = float(np.quantile(d, a)), float(np.quantile(d, 1 - a))
    return dict(metric=metric, difference=float(est), ci_low=lo, ci_high=hi, p_value=p,
                significant=bool(p < 1 - ci and (lo > 0 or hi < 0)))


# ----------------------------------------------------------------------------------------------------------------------
# Tolerance-based crack F1: a predicted crack pixel within 2 px of the reference still counts as correct
# (standard for thin structures, where a one-pixel shift would otherwise count as a complete miss)
# ----------------------------------------------------------------------------------------------------------------------
def tolerant_counts(pred_crack, gt_crack, tol=2, valid=None):
    """(matched predicted px, predicted px, matched reference px, reference px) for one image."""
    pred_crack = pred_crack.astype(bool)
    gt_crack = gt_crack.astype(bool)
    if valid is not None:
        pred_crack &= valid
        gt_crack &= valid
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gt_d = cv2.dilate(gt_crack.astype(np.uint8), k).astype(bool)
    pr_d = cv2.dilate(pred_crack.astype(np.uint8), k).astype(bool)
    return np.array([(pred_crack & gt_d).sum(), pred_crack.sum(), (gt_crack & pr_d).sum(), gt_crack.sum()], dtype=np.int64)


def tolerant_f1(counts) -> dict:
    """Relaxed precision, recall and F1 from the summed ``tolerant_counts`` of all images."""
    mp, npred, mg, ngt = np.asarray(counts, dtype=np.float64).reshape(-1, 4).sum(0)
    p = mp / npred if npred else np.nan          # undefined if nothing was predicted
    r = mg / ngt if ngt else np.nan              # undefined if there is no reference crack
    if not ngt:
        f = np.nan                               # nothing to find: F1 undefined
    elif not npred or r == 0:
        f = 0.0                                  # cracks present but none found
    else:
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return dict(tol_precision=float(p), tol_recall=float(r), tol_F1=float(f))


# ----------------------------------------------------------------------------------------------------------------------
# Agreement with human raters and image-level classification statistics
# ----------------------------------------------------------------------------------------------------------------------
def weighted_kappa(a, b, labels=range(8), weights='quadratic'):
    """Cohen's quadratic-weighted kappa for 0-7 grades: disagreeing by 3 grades counts more than by 1 grade."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    labels = list(labels)
    k = len(labels)
    idx = {v: i for i, v in enumerate(labels)}
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[idx[x], idx[y]] += 1
    if O.sum() == 0:
        return np.nan
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    i, j = np.meshgrid(range(k), range(k), indexing='ij')
    Wt = ((i - j) ** 2 if weights == 'quadratic' else np.abs(i - j)) / (k - 1) ** (2 if weights == 'quadratic' else 1)
    den = (Wt * E).sum()
    return float(1 - (Wt * O).sum() / den) if den else np.nan


def agreement(pred, ref, n_boot=1000, ci=0.95, seed=0) -> dict:
    """Model grade vs reference grade: Spearman rho, quadratic kappa, mean absolute error, exact and within-one-grade
    agreement, each with a 95% bootstrap CI."""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    ok = ~(np.isnan(pred) | np.isnan(ref))
    pred, ref = pred[ok], ref[ok]
    n = len(pred)
    if n < 3:
        return dict(n=n)

    def stats(p, r):
        rho = spearmanr(p, r).correlation if (np.ptp(p) > 0 and np.ptp(r) > 0) else np.nan
        pr, rr = np.clip(np.round(p), 0, 7), np.clip(np.round(r), 0, 7)
        return dict(spearman_rho=rho, quadratic_kappa=weighted_kappa(pr, rr), MAE=np.abs(p - r).mean(),
                    exact_agreement=(pr == rr).mean(), within_one=(np.abs(p - r) <= 1).mean())

    point = stats(pred, ref)
    rng = np.random.default_rng(seed)
    boots = [stats(pred[i], ref[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    a = (1 - ci) / 2
    out = dict(n=n)
    for k, v in point.items():
        b = np.array([x[k] for x in boots], float)
        b = b[~np.isnan(b)]
        out[k] = float(v)
        out[k + '_ci'] = [float(np.quantile(b, a)), float(np.quantile(b, 1 - a))] if len(b) else [np.nan, np.nan]
    return out


def auc(scores, labels) -> float:
    """ROC AUC computed with the Mann-Whitney U statistic (ties count 1/2)."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    if not n1 or not n0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def best_f1_threshold(scores, labels) -> tuple[float, float]:
    """Threshold (predict 'cracked' if score >= t) with the highest F1; ties go to the higher threshold. The trivial
    cut that calls every image cracked is not allowed unless nothing else exists."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    if not len(s) or y.sum() == 0:
        return float('inf'), float('nan')
    order = np.argsort(-s, kind='stable')
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]       # only cut between two different scores
    f1 = 2 * tp / (tp + fp + y.sum())
    f1 = np.where(last, f1, -1)
    if (f1[:-1] >= 0).any():
        f1[-1] = -1
    best = f1.max()
    k = np.flatnonzero(np.isclose(f1, best))[0]               # first = highest threshold among ties
    return float(s_sorted[k]), float(best)


def binary_report(y_true, y_pred, scores=None, n_boot=1000, ci=0.95, seed=0) -> dict:
    """Accuracy, precision, recall, specificity, F1 (and AUC if scores are given), with 95% bootstrap CIs."""
    yt, yp = np.asarray(y_true, int), np.asarray(y_pred, int)
    sc = None if scores is None else np.asarray(scores, float)

    def stats(t, p, s):
        tp, fp = ((p == 1) & (t == 1)).sum(), ((p == 1) & (t == 0)).sum()
        fn, tn = ((p == 0) & (t == 1)).sum(), ((p == 0) & (t == 0)).sum()
        d = dict(accuracy=(tp + tn) / len(t), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                 specificity=tn / max(tn + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1))
        if s is not None:
            d['auc'] = auc(s, t)
        return d

    point = stats(yt, yp, sc)
    rng = np.random.default_rng(seed)
    n = len(yt)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        boots.append(stats(yt[i], yp[i], None if sc is None else sc[i]))
    a = (1 - ci) / 2
    out = dict(n=int(n))
    for k, v in point.items():
        b = np.array([x[k] for x in boots], float)
        b = b[~np.isnan(b)]
        out[k] = float(v)
        out[k + '_ci'] = [float(np.quantile(b, a)), float(np.quantile(b, 1 - a))]
    return out
