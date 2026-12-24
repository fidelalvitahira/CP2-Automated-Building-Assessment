# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Overlays and report figures (every figure is also saved to the run's figures folder)."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import BCA_DESCRIPTORS, CLASS_COLORS, CLASSES, IGN, NUM_CLASSES, SEV_VARS, W_LIT, Context
from .io_utils import read_rgb, resize_max


def colorize(mask):
    """Colour image of a class mask (ignore pixels are shown as background)."""
    m = mask.copy()
    m[m == IGN] = 0
    return CLASS_COLORS[m]


def overlay(img, mask, alpha=0.5):
    """Blend the class colours of `mask` over `img` (defect pixels only)."""
    col = colorize(mask)
    sel = (mask > 0) & (mask != IGN)
    out = img.copy()
    out[sel] = (img[sel] * (1 - alpha) + col[sel] * alpha).astype(np.uint8)
    return out


def savefig(ctx: Context, name):
    """Save the current figure as PNG in the run's figures folder and return its path."""
    p = ctx.dirs['figures'] / f'{name}.png'
    plt.savefig(p, dpi=150, bbox_inches='tight')
    return p


def sam_review(ctx: Context, cb_df, n=12):
    """Random CODEBRIM images with their SAM masks and boxes, for a visual check of the pseudo-labels."""
    pos = cb_df[cb_df['classes'].str.len() > 0]
    sample = pos.sample(min(n, len(pos)), random_state=ctx.cfg['seed'])
    if not len(sample):
        return
    rows = (len(sample) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(16, 4 * rows))
    for ax, (_, r) in zip(np.atleast_1d(axes).flat, sample.iterrows()):
        img = read_rgb(r.cache_image)
        mask = cv2.imread(r['mask'], 0)
        s = img.shape[1] / read_rgb(r.image).shape[1]
        vis = overlay(img, mask)
        for b in r.boxes:
            x0, y0, x1, y1 = [int(v * s) for v in b['box']]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (128, 128, 128) if b['excluded_only'] else (0, 255, 0), 2)
        ax.imshow(vis)
        ax.set_title(Path(r.image).name + ' ' + ','.join(CLASSES[c][:5] for c in r.classes), fontsize=8)
    for ax in np.atleast_1d(axes).flat:
        ax.axis('off')
    plt.suptitle('SAM masks from CODEBRIM boxes (red crack, blue spalling, orange corrosion; grey box = excluded label)')
    savefig(ctx, 'sam_mask_review_sample')
    plt.show()


def training_curves(ctx: Context, histories: dict):
    """Plot training/validation loss, validation mIoU and validation Dice per epoch."""
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for name, h in histories.items():
        ax[0].plot(h.epoch, h.train_loss, label=f'{name} train')
        ax[0].plot(h.epoch, h.val_loss, '--', label=f'{name} val')
        ax[1].plot(h.epoch, h.val_mIoU, label=name)
        ax[2].plot(h.epoch, h.val_mDice, label=name)
    for a, t in zip(ax, ['Loss (CE + 0.5 Dice)', 'Validation mIoU (defect classes)', 'Validation mean Dice']):
        a.set_title(t)
        a.set_xlabel('epoch')
        a.legend(fontsize=7)
    savefig(ctx, 'training_curves')
    plt.show()


def iou_with_ci(ctx: Context, ci_table: pd.DataFrame, test_set='Combined'):
    """Per-class test IoU with 95 % bootstrap error bars for every model."""
    t = ci_table[(ci_table.test_set == test_set) & ci_table.metric.str.startswith(('IoU_', 'mIoU'))]
    models = list(dict.fromkeys(t.model))
    metrics = list(dict.fromkeys(t.metric))
    x = np.arange(len(metrics))
    w = 0.8 / max(1, len(models))
    plt.figure(figsize=(8, 4))
    for i, m in enumerate(models):
        d = t[t.model == m].set_index('metric').loc[metrics]
        err = np.vstack([d.estimate - d.ci_low, d.ci_high - d.estimate])
        plt.bar(x + i * w - 0.4 + w / 2, d.estimate, w, yerr=err, capsize=3, label=m)
    plt.xticks(x, [m.replace('IoU_', '') for m in metrics])
    plt.ylim(0, 1)
    plt.ylabel('IoU')
    plt.title(f'Test IoU per class ({test_set}), 95 % bootstrap CI')
    plt.legend()
    savefig(ctx, 'test_iou_per_class_ci')
    plt.show()


def confusion_matrix(ctx: Context, cm, title):
    """Plot and save the row-normalised confusion matrix (rows = reference class)."""
    cm = np.asarray(cm, float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(5, 4))
    plt.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            plt.text(j, i, f'{cmn[i, j]:.2f}', ha='center', va='center', fontsize=8)
    plt.xticks(range(NUM_CLASSES), CLASSES, rotation=30)
    plt.yticks(range(NUM_CLASSES), CLASSES)
    plt.xlabel('predicted')
    plt.ylabel('reference')
    plt.title(title)
    savefig(ctx, 'confusion_matrix')
    plt.show()


def severity_thresholds(ctx: Context, dev_sev, th):
    """Histograms of the non-zero development severities with the six quantile cut-points."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.5))
    for ax, v in zip(axes, SEV_VARS):
        nz = dev_sev.loc[dev_sev[v] > 0, v]
        ax.hist(nz, bins=40, color='steelblue')
        for t_ in th[v]:
            ax.axvline(t_, color='crimson', lw=1)
        ax.set_title(f'{v}\n(n non-zero = {len(nz)})', fontsize=9)
    fig.suptitle('Development-set severity distributions with the 6 quantile cut-points (7 bands)', y=1.08)
    plt.tight_layout()
    savefig(ctx, 'severity_thresholds')
    plt.show()


def bci_hist(ctx: Context, ta):
    """Histogram of the test-set BCI (literature weights)."""
    plt.figure(figsize=(6, 3.5))
    plt.hist(ta.BCI_literature, bins=np.arange(0, 7.6, 0.25), color='seagreen')
    plt.xlabel('BCI (literature weights)')
    plt.ylabel('images')
    plt.title('Test-set BCI distribution')
    savefig(ctx, 'test_bci_hist')
    plt.show()


def weight_scatter(ctx: Context, ta):
    """BCI with equal weights against literature weights, coloured by the number of defect types."""
    plt.figure(figsize=(4.5, 4.5))
    plt.scatter(ta.BCI_equal, ta.BCI_literature, c=ta.n_defect_types, cmap='viridis', s=14)
    plt.plot([0, 7], [0, 7], 'k--', lw=1)
    plt.colorbar(label='defect types present')
    plt.xlabel('BCI equal weights')
    plt.ylabel('BCI literature weights')
    plt.title('Weight sensitivity')
    savefig(ctx, 'weight_sensitivity')
    plt.show()


def case_figure(ctx: Context, cases: dict, predict_fn, th):
    """Image -> mask -> severity -> ratings -> BCI, with the BCI arithmetic written out."""
    from .severity import assess, severity
    rows = []
    fig, axes = plt.subplots(len(cases), 3, figsize=(13, 3.6 * len(cases)))
    axes = np.atleast_2d(axes)
    for i, (k, p) in enumerate(cases.items()):
        img, _ = resize_max(read_rgb(p), ctx.cfg['cache_max_side'])
        pred = predict_fn(img)
        s = severity(pred)
        a = assess(s, th)
        present = [d for d in W_LIT if a[f'R_{d}'] < 7]
        calc = ' + '.join(f"{W_LIT[d]:.2f}×{a[f'R_{d}']}" for d in present)
        calc = f'({calc}) / {sum(W_LIT[d] for d in present):.2f}' if present else 'no defect → 7'
        rows.append(dict(case=i + 1, kind=k, image=p, **{kk: round(v, 5) if isinstance(v, float) else v for kk, v in s.items()},
                         **a, BCI_calculation=calc))
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f'Case {i + 1}: {k}', fontsize=9)
        axes[i, 1].imshow(overlay(img, pred))
        axes[i, 1].set_title('predicted mask', fontsize=9)
        g = int(round(a['BCI_literature']))
        txt = (f"crack W*={s['crack_width_norm']:.4f}  L*={s['crack_length_norm']:.3f}\n"
               f"spalling A={s['spalling_area_ratio']:.4f}  corrosion A={s['corrosion_area_ratio']:.4f}\n\n"
               f"R_width={a['R_crack_width']}  R_length={a['R_crack_length']}  → R_crack={a['R_crack']}\n"
               f"R_spalling={a['R_spalling']}  R_corrosion={a['R_corrosion_staining']}\n\n"
               f"BCI = {calc}\n    = {a['BCI_literature']:.2f}   (equal weights {a['BCI_equal']:.2f})\n"
               f"Grade ≈ {g}: {BCA_DESCRIPTORS[g]}")
        axes[i, 2].text(0, 0.5, txt, fontsize=8.5, va='center', family='monospace')
        for ax in axes[i]:
            ax.axis('off')
    plt.tight_layout()
    savefig(ctx, 'case_studies_end_to_end')
    plt.show()
    return pd.DataFrame(rows)


def image_grid(ctx: Context, items, name, title, cols=4):
    """items: list of (image, mask, caption). Shows input and overlay side by side."""
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, 2 * cols, figsize=(6 * cols, 3 * rows))
    axes = np.atleast_2d(axes)
    for k, (img, pred, cap) in enumerate(items):
        r, c = divmod(k, cols)
        axes[r, 2 * c].imshow(img)
        axes[r, 2 * c + 1].imshow(overlay(img, pred))
        axes[r, 2 * c + 1].set_title(cap, fontsize=9)
    for ax in axes.flat:
        ax.axis('off')
    plt.suptitle(title)
    savefig(ctx, name)
    plt.show()
