# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Models, loss, the training loop, prediction (with the tuned crack threshold) and test-set evaluation."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CLASSES, IGN, NUM_CLASSES, TARGETS, Context, seed_everything
from .datasets import GpuNorm, transforms
from .metrics import (best_crack_threshold, confusion, crack_hist, drop_class, metrics_from_cm, per_image_confusion,
                      tolerant_counts, tolerant_f1)


# ----------------------------------------------------------------------------------------------------------------------
# Model and loss
# ----------------------------------------------------------------------------------------------------------------------
def build_model(ctx: Context, arch):
    """U-Net or U-Net++ (Segmentation Models PyTorch) with a MobileNetV2 encoder pre-trained on ImageNet and
    four output channels, one per class."""
    import segmentation_models_pytorch as smp
    kw = dict(encoder_name=ctx.cfg['encoder'], encoder_weights=ctx.cfg['encoder_weights'], in_channels=3, classes=NUM_CLASSES)
    return {'unet': smp.Unet, 'unetplusplus': smp.UnetPlusPlus}[arch](**kw)


class CEDiceLoss(nn.Module):
    """Loss = cross-entropy + 0.5 x Dice. Cross-entropy gives stable gradients for every pixel; Dice copes better with
    the class imbalance (cracks are often under 5% of an image). Pixels labelled 255 are left out of both."""

    def __init__(self, w=0.5):
        import segmentation_models_pytorch as smp
        super().__init__()
        self.w = w
        self.ce = nn.CrossEntropyLoss(ignore_index=IGN)
        self.dice = smp.losses.DiceLoss(mode='multiclass', ignore_index=IGN)

    def forward(self, logits, y):
        return self.ce(logits, y) + self.w * self.dice(logits, y)


def decide(probs, crack_t=None):
    """Turn (B, C, H, W) scores into a class map.

    ``crack_t=None``: plain argmax. Otherwise a pixel is crack if p(crack) >= crack_t, and every other pixel gets
    its most likely non-crack class (``probs`` must then be softmax probabilities).
    """
    if crack_t is None:
        return probs.argmax(1)
    other = probs.clone()
    other[:, 1] = -float('inf')
    return torch.where(probs[:, 1] >= crack_t, torch.ones_like(other[:, 0], dtype=torch.long), other.argmax(1))


# ----------------------------------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------------------------------
def run_epoch(ctx: Context, model, loader, loss_fn, norm, opt=None, scaler=None):
    """One pass over ``loader``: trains if an optimiser is given, otherwise only evaluates.
    Returns the mean loss and the metrics of the epoch's confusion matrix."""
    train = opt is not None
    model.train(train)
    n = 0
    total = torch.zeros((), device=ctx.device)
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=ctx.cm_device)
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = norm(x.to(ctx.device, non_blocking=True)), y.to(ctx.device, non_blocking=True)
            # mixed precision (float16) on the GPU: faster, with the loss still computed in float32
            with torch.autocast(device_type=ctx.amp_dev, enabled=ctx.use_amp):
                logits = model(x)
                loss = loss_fn(logits.float(), y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            total += loss.detach().float() * x.size(0)
            n += x.size(0)
            cm += confusion(logits.argmax(1).to(ctx.cm_device), y.to(ctx.cm_device))
    return total.item() / max(n, 1), metrics_from_cm(cm.cpu())


def train_model(ctx: Context, arch, loaders, verbose=True):
    """Train one architecture and return (best model, training history).

    * Adam with a cosine learning-rate decay from 5e-4 to 1e-6 over 30 epochs.
    * Early stopping when the validation Dice has not improved for 7 epochs.
    * The checkpoint with the best validation mIoU is kept as the final weights.
    * A checkpoint is written after every epoch, so an interrupted run carries on where it stopped, and a finished
      run is simply loaded again (this is how the notebook reuses the trained model).
    """
    cfg = ctx.cfg
    epochs = cfg['epochs']
    ck_dir = ctx.dirs['checkpoints']
    ck_last, ck_best = ck_dir / f'{arch}_last.pt', ck_dir / f'{arch}_best.pt'
    seed_everything(cfg['seed'])
    model = build_model(ctx, arch).to(ctx.device)
    loss_fn = CEDiceLoss(cfg['dice_weight'])
    norm = GpuNorm(ctx.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr_max'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg['lr_min'])
    _GS = getattr(torch.amp, 'GradScaler', None) or torch.cuda.amp.GradScaler   # older PyTorch versions
    scaler = _GS(enabled=ctx.use_amp)
    state = dict(epoch=0, history=[], best_miou=-1, best_dice=-1, bad_epochs=0, stopped=False)
    # resume from the last checkpoint if there is one
    if ck_last.exists():
        ck = torch.load(ck_last, map_location=ctx.device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        state = ck['state']
        if verbose:
            print(f'{arch}: resumed at epoch {state["epoch"]}' + (' (finished)' if state['stopped'] or state['epoch'] >= epochs else ''))
    while state['epoch'] < epochs and not state['stopped']:
        t0 = time.time()
        tr_loss, tr_m = run_epoch(ctx, model, loaders['train'], loss_fn, norm, opt, scaler)
        va_loss, va_m = run_epoch(ctx, model, loaders['val'], loss_fn, norm)
        sched.step()
        state['epoch'] += 1
        row = dict(epoch=state['epoch'], lr=opt.param_groups[0]['lr'], train_loss=tr_loss, val_loss=va_loss,
                   train_mIoU=tr_m['mIoU_defects'], val_mIoU=va_m['mIoU_defects'], val_mDice=va_m['mDice_defects'],
                   **{f'val_IoU_{CLASSES[c]}': va_m[f'IoU_{CLASSES[c]}'] for c in TARGETS}, sec=time.time() - t0)
        state['history'].append(row)
        # keep the weights with the best validation mIoU
        if va_m['mIoU_defects'] > state['best_miou'] or not ck_best.exists():
            state['best_miou'] = va_m['mIoU_defects']
            torch.save(dict(model=model.state_dict(), epoch=state['epoch'], val=va_m), ck_best)
        # early stopping watches the validation Dice
        if va_m['mDice_defects'] > state['best_dice']:
            state['best_dice'], state['bad_epochs'] = va_m['mDice_defects'], 0
        else:
            state['bad_epochs'] += 1
            if state['bad_epochs'] >= cfg['early_stop_patience']:
                state['stopped'] = True
                print('early stopping')
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), state=state), ck_last)
        if verbose:
            print(f"{arch} ep{row['epoch']:02d} loss {tr_loss:.3f}/{va_loss:.3f} val mIoU {row['val_mIoU']:.3f} "
                  f"mDice {row['val_mDice']:.3f} ({row['sec']:.0f}s)")
    hist = pd.DataFrame(state['history'])
    ctx.save_csv(hist, f'history_{arch}.csv')
    best = build_model(ctx, arch).to(ctx.device)
    best.load_state_dict(torch.load(ck_best, map_location=ctx.device, weights_only=False)['model'])
    best.eval()
    return best, hist


# ----------------------------------------------------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------------------------------------------------
class Predictor:
    """Runs the model on photos of any size: the photo is resized to the model's input size, and the prediction is
    scaled back to the photo's own size.

    ``crack_t``: the crack threshold tuned on validation (None = argmax). ``predict_batch`` runs several photos per
    forward pass and gives the same result as calling the predictor on one photo at a time.
    """

    def __init__(self, ctx: Context, model, crack_t=None, batch_size=None):
        self.ctx, self.model = ctx, model.eval()
        self.tf = transforms(ctx)[2]
        self.crack_t = crack_t
        self.batch_size = batch_size or ctx.cfg['infer_batch']

    @torch.inference_mode()
    def _logits(self, imgs):
        """One (1, C, h, w) float32 score map per photo, at the photo's own size. A short batch is padded to the full
        batch size so the input shape never changes (a new shape makes cuDNN search for algorithms again, which
        takes several seconds)."""
        x = torch.stack([self.tf(image=im)['image'] for im in imgs])
        if 1 < len(imgs) < self.batch_size:
            x = torch.cat([x, x[-1:].expand(self.batch_size - len(imgs), *x.shape[1:])])
        x = x.to(self.ctx.device)
        with torch.autocast(device_type=self.ctx.amp_dev, enabled=self.ctx.use_amp):
            lg = self.model(x)
        return [F.interpolate(lg[i:i + 1].float(), size=im.shape[:2], mode='bilinear', align_corners=False)
                for i, im in enumerate(imgs)]

    def logits(self, img):
        return self._logits([img])[0]

    def _decide(self, lg):
        return decide(lg if self.crack_t is None else lg.softmax(1), self.crack_t)[0]

    def _outputs(self, lg, return_probs=False, return_crack_prob=False):
        mask = self._decide(lg).to(torch.uint8).cpu().numpy()
        if not (return_probs or return_crack_prob):
            return mask
        probs = lg.softmax(1)[0]
        return (mask, probs.cpu().numpy()) if return_probs else (mask, probs[1].cpu().numpy())

    def __call__(self, img, return_probs=False):
        return self._outputs(self.logits(img), return_probs)

    def predict_batch(self, imgs, return_probs=False, return_crack_prob=False):
        out = []
        for i in range(0, len(imgs), self.batch_size):
            out += [self._outputs(lg, return_probs, return_crack_prob) for lg in self._logits(imgs[i:i + self.batch_size])]
        return out

    def stream(self, imgs, **kw):
        """Predict photos coming from a generator, in batches; yields one result per photo, in order."""
        buf = []
        for im in imgs:
            buf.append(im)
            if len(buf) == self.batch_size:
                yield from self.predict_batch(buf, **kw)
                buf = []
        if buf:
            yield from self.predict_batch(buf, **kw)


def predict_many(predictor, imgs, **kw):
    """Batched prediction for a Predictor; one photo at a time for any other function (used in the tests)."""
    if hasattr(predictor, 'stream'):
        return predictor.stream(imgs, **kw)
    return (predictor(im) for im in imgs)


# ----------------------------------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_decisions(ctx: Context, model, loader, decisions: dict, tolerant=True, with_hist=False):
    """Score a loader under several crack decision rules with one forward pass per batch.

    ``decisions``: {name: None for argmax, or a crack threshold}. Returns {name: (per-image confusion matrices,
    per-image tolerant crack counts)} and, if ``with_hist``, histograms of the crack probability (used to tune t).
    """
    model.eval()
    norm = GpuNorm(ctx.device)
    res = {d: ([], []) for d in decisions}
    pos = neg = None
    for x, y in loader:
        x, y = norm(x.to(ctx.device, non_blocking=True)), y.to(ctx.device, non_blocking=True)
        with torch.autocast(device_type=ctx.amp_dev, enabled=ctx.use_amp):
            lg = model(x)
        probs = lg.float().softmax(1) if (with_hist or any(t is not None for t in decisions.values())) else None
        if with_hist:
            p, n = crack_hist(probs[:, 1], y)
            pos, neg = (p, n) if pos is None else (pos + p, neg + n)
        g = y.cpu().numpy() if tolerant else None
        for d, t in decisions.items():
            pred = decide(lg if t is None else probs, t)
            res[d][0].append(per_image_confusion(pred, y).cpu().numpy())
            if tolerant:
                for pi, gi in zip(pred.cpu().numpy(), g):
                    res[d][1].append(tolerant_counts(pi == 1, gi == 1, ctx.cfg['crack_tolerance_px'], valid=gi != IGN))
    out = {}
    for d, (cms, tol) in res.items():
        out[d] = (np.concatenate(cms) if cms else np.zeros((0, NUM_CLASSES, NUM_CLASSES), np.int64),
                  np.stack(tol) if tol else np.zeros((0, 4), np.int64))
    hist = (pos.cpu().numpy(), neg.cpu().numpy()) if pos is not None else None
    return out, hist


def tune_crack_threshold(ctx: Context, model, val_loaders) -> dict:
    """Choose the crack threshold t that gives the highest crack IoU on the VALIDATION images (never the test set).

    Cracks are thin and the model tends to miss their edges (precision > recall), so a threshold below 0.5 can
    recover faint crack pixels. The IoU at argmax is returned as well for comparison.
    """
    pos = neg = 0
    cms = []
    for ld in val_loaders:
        r, (p, n) = evaluate_decisions(ctx, model, ld, {'argmax': None}, tolerant=False, with_hist=True)
        pos, neg = pos + p, neg + n
        cms.append(r['argmax'][0])
    t, table = best_crack_threshold(pos, neg, ctx.cfg['crack_t_grid'])
    am = metrics_from_cm(np.concatenate(cms).sum(0))
    row = table.set_index('t').loc[t]
    return dict(t=t, val_IoU_crack_at_t=float(row.IoU_crack), val_precision_at_t=float(row.precision),
                val_recall_at_t=float(row.recall), val_IoU_crack_argmax=am['IoU_crack'],
                val_precision_argmax=am['Precision_crack'], val_recall_argmax=am['Recall_crack'], table=table)


# what each result row is measured against (written into the results table)
REFERENCE = {'CRACK500': 'manual masks', 'CODEBRIM': 'SAM pseudo-masks from manual boxes',
             'Combined': 'manual (CRACK500) + SAM pseudo (CODEBRIM)',
             'Combined (no CODEBRIM crack)': 'manual (CRACK500 crack) + SAM pseudo (CODEBRIM spalling/corrosion only)',
             'VALIDATION': 'manual + training labels', 'VALIDATION (no CODEBRIM crack)': 'manual crack + CODEBRIM spalling/corrosion'}
DECISION_LABEL = {'argmax': 'argmax (proposal method)', 'tuned': 'tuned crack threshold (validation)'}


def _combine(per, tol, parts, drop_cb_crack=False, cb='CODEBRIM'):
    """Join the per-image results of several sets (optionally leaving out CODEBRIM's crack class)."""
    cms = [drop_class(per[p]) if (drop_cb_crack and p == cb) else per[p] for p in parts]
    tols = [tol[p] for p in parts if not (drop_cb_crack and p == cb)]
    return np.concatenate(cms), (np.concatenate(tols) if tols else np.zeros((0, 4), np.int64))


def evaluate_models(ctx: Context, models: dict, test_loaders: dict, val_loaders: dict, crack_ts=None):
    """Metrics for every model x set x crack decision (argmax, and the tuned threshold if given).

    Sets: CRACK500 test, CODEBRIM test, 'Combined' (both) and 'Combined (no CODEBRIM crack)', where CODEBRIM's crack
    class is left out because its SAM crack masks are doubtful. The validation rows are used to select the model.
    Returns (results table, per-image confusion matrices, per-image tolerant counts), both keyed (arch, set, decision).
    """
    crack_ts = crack_ts or {}
    rows, per_img, tol = [], {}, {}
    for arch, m in models.items():
        dec = {'argmax': None, **({'tuned': crack_ts[arch]} if crack_ts.get(arch) is not None else {})}
        per = {d: {} for d in dec}
        tl = {d: {} for d in dec}
        for name, ld in {**test_loaders, **{f'val:{k}': v for k, v in val_loaders.items()}}.items():
            r, _ = evaluate_decisions(ctx, m, ld, dec)
            for d in dec:
                per[d][name], tl[d][name] = r[d]
        for d in dec:
            p, t = per[d], tl[d]
            sets = {n: (p[n], t[n]) for n in test_loaders}
            sets['Combined'] = _combine(p, t, ['CRACK500', 'CODEBRIM'])
            sets['Combined (no CODEBRIM crack)'] = _combine(p, t, ['CRACK500', 'CODEBRIM'], drop_cb_crack=True)
            vnames = [f'val:{k}' for k in val_loaders]
            sets['VALIDATION'] = _combine(p, t, vnames)
            sets['VALIDATION (no CODEBRIM crack)'] = _combine(p, t, vnames, drop_cb_crack=True, cb='val:CODEBRIM')
            for name, (cms, tc) in sets.items():
                per_img[(arch, name, d)], tol[(arch, name, d)] = cms, tc
                rows.append(dict(model=arch, test_set=name, reference=REFERENCE.get(name, ''), decision=d,
                                 decision_rule=DECISION_LABEL[d], crack_t=dec[d], n_images=len(cms),
                                 **metrics_from_cm(cms.sum(0)), **tolerant_f1(tc)))
    return pd.DataFrame(rows), per_img, tol


def select_best(results: pd.DataFrame, metric='mIoU_defects', decision='tuned'):
    """The architecture with the highest VALIDATION score (the test set is never used to choose)."""
    r = results[(results.test_set == 'VALIDATION') & (results.decision == decision)]
    val = r.set_index('model')[metric]
    return val.idxmax(), float(val.max())


def save_per_image(ctx: Context, per_img: dict, tol: dict, images: dict, name='per_image_confusion.npz'):
    """Save the per-image confusion matrices (and the image order of each test set), so this model can later be
    compared with another one on exactly the same test images (paired bootstrap)."""
    arrays = {f'cm|{a}|{s}|{d}': v for (a, s, d), v in per_img.items()}
    arrays.update({f'tol|{a}|{s}|{d}': v for (a, s, d), v in tol.items()})
    np.savez_compressed(ctx.dirs['results'] / name, **arrays)
    (ctx.dirs['results'] / 'per_image_order.json').write_text(json.dumps(images, indent=0), encoding='utf-8')
