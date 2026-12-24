# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""The evaluation protocol of the full pipeline (Section 9 of the notebook, Table 3.4 of the report).

Monotonicity of the severity/rating rules, weight sensitivity of the BCI, the external SDNET2018 test, the
post-processing check, CODEBRIM cracks against the human boxes, training length, case studies, inference time and
the blind human-rating study.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import BCA_DESCRIPTORS, CLASSES, NUM_CLASSES, Context
from .io_utils import prefetch, read_rgb, resize_max, write_rgb
from .metrics import agreement, binary_report, weighted_kappa
from .severity import assess, postprocess, severity


# ----------------------------------------------------------------------------------------------------------------------
# 9.2 Monotonicity: a bigger defect must never get a better rating
# ----------------------------------------------------------------------------------------------------------------------
def _is_monotonic(seq, increasing=True, tol=1e-9):
    """True if `seq` never decreases (increasing=True) or never increases (increasing=False), within `tol`."""
    d = np.diff(seq)
    return bool(np.all(d >= -tol)) if increasing else bool(np.all(d <= tol))


def monotonicity_synthetic(th) -> pd.DataFrame:
    """Synthetic masks that grow step by step: severity must rise, rating and BCI must not improve."""
    def run(masks, var, key):
        seq = [(severity(p), assess(severity(p), th)) for p in masks]
        return [s[var] for s, _ in seq], [a[key] for _, a in seq], [a['BCI_literature'] for _, a in seq]

    base = np.zeros((256, 256), np.uint8)

    def line(th_, x1=236, x0=20):
        p = base.copy()
        cv2.line(p, (x0, 128), (x1, 128), 1, th_)
        return p

    def circle(r, c):
        p = base.copy()
        cv2.circle(p, (128, 128), r, c, -1)
        return p

    tests = {
        'crack wider': run([line(t) for t in range(1, 16, 2)], 'crack_width_norm', 'R_crack'),
        'crack longer': run([line(3, 10 + L, 10) for L in range(20, 240, 30)], 'crack_length_norm', 'R_crack'),
        'spalling larger': run([circle(r, 2) for r in range(5, 120, 15)], 'spalling_area_ratio', 'R_spalling'),
        'corrosion larger': run([circle(r, 3) for r in range(5, 120, 15)], 'corrosion_area_ratio', 'R_corrosion_staining'),
    }
    return pd.DataFrame([dict(test=k, severity_monotonic=_is_monotonic(v[0]), rating_non_increasing=_is_monotonic(v[1], False),
                              BCI_non_increasing=_is_monotonic(v[2], False), severity=np.round(v[0], 4).tolist(), rating=v[1])
                         for k, v in tests.items()])


def _mono_rows(pred, th, steps=6):
    """Monotonicity check on one predicted mask.

    Each defect class is grown step by step (dilation into background only); records whether severity rises
    and the rating and BCI never improve. For cracks it also records whether the skeleton length
    shrank, which explains most crack BCI failures.
    """
    kern = np.ones((3, 3), np.uint8)
    out = []
    for c, var, key in [(1, 'crack_width_norm', 'R_crack_width'), (2, 'spalling_area_ratio', 'R_spalling'),
                        (3, 'corrosion_area_ratio', 'R_corrosion_staining')]:
        m = pred == c
        if not m.any():
            continue
        sev_seq, r_seq, b_seq, rc_seq, len_seq = [], [], [], [], []
        for k in range(steps):
            p = pred.copy()
            mk = cv2.dilate(m.astype(np.uint8), kern, iterations=k) > 0 if k else m
            p[mk & (pred == 0)] = c                 # grow into background only, other defects are kept
            s = severity(p)
            a = assess(s, th)
            sev_seq.append(s[var]); r_seq.append(a[key]); b_seq.append(a['BCI_literature'])
            rc_seq.append(a['R_crack']); len_seq.append(s['crack_length_norm'])
        row = dict(cls=CLASSES[c], severity_monotonic=_is_monotonic(sev_seq), rating_non_increasing=_is_monotonic(r_seq, False),
                   BCI_non_increasing=_is_monotonic(b_seq, False))
        if c == 1:   # diagnose crack BCI failures: dilation shortens the skeleton, which can *improve* R_crack_length
            row['R_crack_non_increasing'] = _is_monotonic(rc_seq, False)
            row['length_shrank'] = not _is_monotonic(len_seq)
        out.append(row)
    return out


def monotonicity_real(preds, th, threads=8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dilate every predicted defect on the test set; summary per class plus the cause of crack BCI failures."""
    rows = []
    with ThreadPoolExecutor(threads) as ex:
        for r in ex.map(lambda p: _mono_rows(p, th), preds):
            rows += r
    mono = pd.DataFrame(rows)
    if mono.empty:
        return mono, pd.DataFrame()
    summary = mono.groupby('cls').agg(sequences=('severity_monotonic', 'size'), severity_pass=('severity_monotonic', 'mean'),
                                      rating_pass=('rating_non_increasing', 'mean'), BCI_pass=('BCI_non_increasing', 'mean'))
    cr = mono[mono.cls == 'crack']
    if len(cr):
        fail = cr[~cr.BCI_non_increasing]
        summary.loc['crack', 'BCI_failures'] = len(fail)
        summary.loc['crack', 'BCI_failures_explained_by_length_shrink'] = float(fail.length_shrank.mean()) if len(fail) else np.nan
        summary.loc['crack', 'R_crack_pass'] = float(cr.R_crack_non_increasing.mean())
    return mono, summary


# ----------------------------------------------------------------------------------------------------------------------
# 9.3 Weight sensitivity: literature weights vs equal weights
# ----------------------------------------------------------------------------------------------------------------------
def weight_sensitivity(ta: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Literature vs equal weights. With a single defect type the weights cancel out by construction, so the
    informative figures are those for images with >= 2 defect types (reported as the headline)."""
    ta = ta.assign(diff=ta.BCI_literature - ta.BCI_equal)

    def block(d):
        if len(d) == 0:
            return dict(n=0)
        rho = spearmanr(d.BCI_literature, d.BCI_equal).correlation if d.BCI_literature.nunique() > 1 else None
        return dict(n=int(len(d)), mean_abs_diff=float(d['diff'].abs().mean()), max_abs_diff=float(d['diff'].abs().max()),
                    spearman_rho=None if rho is None else float(rho),
                    share_rounded_grade_changes=float((d.BCI_literature.round() != d.BCI_equal.round()).mean()))

    sens = dict(multi_defect_images=block(ta[ta.n_defect_types >= 2]), all_images=block(ta),
                note='With one defect type both BCIs equal that rating, so all-image figures are inflated by construction.')
    by_n = ta.groupby('n_defect_types')['diff'].agg(images='size', mean_abs=lambda d: d.abs().mean(), max_abs=lambda d: d.abs().max())
    return sens, by_n


# ----------------------------------------------------------------------------------------------------------------------
# 9.1 SDNET2018: external crack-detection test
# ----------------------------------------------------------------------------------------------------------------------
SURFACE = {'D': 'deck', 'P': 'pavement', 'W': 'wall'}


def image_scores(p_crack, pred_post, topk=(16, 64, 256)) -> dict:
    """Image-level crack scores of one patch: max crack probability, mean of the top-k probabilities, and the
    post-processed crack pixel ratio (the earlier score, 0 for most patches, hence many ties in the AUC)."""
    flat = np.asarray(p_crack, np.float32).ravel()
    out = dict(max_prob=float(flat.max()) if flat.size else 0.0,
               crack_pixel_ratio=float((pred_post == 1).mean()), any_pixel=int((pred_post == 1).any()))
    for k in topk:
        kk = min(k, flat.size)
        out[f'top{k}_mean'] = float(np.partition(flat, flat.size - kk)[-kk:].mean()) if kk else 0.0
    return out


def _balanced(pool, n, seed):
    """Sample up to n/2 cracked and n/2 uncracked SDNET2018 patches from `pool` (reproducible with `seed`)."""
    return pd.concat([pool[pool.cracked == k].sample(min((pool.cracked == k).sum(), n // 2), random_state=seed) for k in [0, 1]])


def sdnet_evaluation(ctx: Context, predictor, sd_df) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """External test on SDNET2018 (never used for training, so this measures how well the model transfers).

    1. False positives: on 25 uncracked patches, how many get some crack pixels predicted.
    2. Image-level crack detection on 1,000 balanced patches with the simple rule "cracked if any crack pixel is
       left after post-processing", with 95% CIs and per surface (deck, pavement, wall).
    3. Calibrated patch scores (max / top-k mean crack probability, crack pixel ratio): the decision threshold is
       chosen for best F1 on patches from the TRAINING groups and reported on the TEST groups only.
    """
    from .metrics import best_f1_threshold
    from .training import predict_many
    cfg = ctx.cfg
    post = lambda p: postprocess(p, cfg['min_component_px'], cfg['min_component_frac'])  # noqa: E731
    pool = sd_df
    n = cfg['sdnet_n_per_class']
    sel = pd.concat([pool[pool.cracked == k].sample(min(n, (pool.cracked == k).sum()), random_state=cfg['seed']) for k in [1, 0]])

    cache = {}            # image path -> (post-processed mask, scores), so every patch is predicted only once

    def predict(paths):
        todo = [p for p in dict.fromkeys(paths) if p not in cache]
        for p, (m, pc) in zip(todo, predict_many(predictor, prefetch(read_rgb, todo), return_crack_prob=True)):
            pm = post(m)
            cache[p] = (pm, image_scores(pc, pm, cfg['sdnet_topk']))
        return [cache[p] for p in paths]

    # 1. share of predicted defect pixels per patch (on uncracked patches every such pixel is a false positive)
    rows = [dict(image=r.image, surface=r.surface, cracked=r.cracked, defect_pixel_ratio=float((pred > 0).mean()))
            for (_, r), (pred, _) in zip(sel.iterrows(), predict(list(sel.image)))]
    ext = pd.DataFrame(rows)
    unc = ext.loc[ext.cracked == 0, 'defect_pixel_ratio']
    summary = dict(test_pool='fully external, all patches',
                   uncracked_false_positive_pixel_ratio_mean=float(unc.mean()),
                   uncracked_images_with_any_false_positive=float((unc > 0).mean()))

    # 2. image-level detection on a larger balanced sample ("any crack pixel" rule)
    supp = pd.concat([pool[pool.cracked == k].sample(min((pool.cracked == k).sum(), cfg['sdnet_supp_n'] // 2),
                                                     random_state=cfg['seed']) for k in [0, 1]])
    score = [s['crack_pixel_ratio'] for _, s in predict(list(supp.image))]
    supp = supp.assign(crack_pixel_ratio=score, predicted_cracked=(np.array(score) > 0).astype(int))
    summary['image_level'] = binary_report(supp.cracked, supp.predicted_cracked, supp.crack_pixel_ratio,
                                           n_boot=cfg['n_boot'], seed=cfg['seed'])
    summary['image_level_by_surface'] = {
        SURFACE.get(s, s): binary_report(g.cracked, g.predicted_cracked, g.crack_pixel_ratio, n_boot=200, seed=cfg['seed'])
        for s, g in supp.groupby('surface')}

    # 3. patch scores: threshold calibrated on training groups, reported on test groups
    calib_pool = sd_df[sd_df.split == 'train']
    test_pool = sd_df[sd_df.split == 'test']
    calib = _balanced(calib_pool, cfg['sdnet_calib_n'], cfg['seed'])
    rep = _balanced(test_pool, cfg['sdnet_supp_n'], cfg['seed'])
    calib_s = pd.DataFrame([s for _, s in predict(list(calib.image))], index=calib.index)
    rep_s = pd.DataFrame([s for _, s in predict(list(rep.image))], index=rep.index)
    rep = pd.concat([rep, rep_s], axis=1)
    rules, rows = {}, []
    for sc in ['max_prob'] + [f'top{k}_mean' for k in cfg['sdnet_topk']] + ['crack_pixel_ratio']:
        t, f1_cal = best_f1_threshold(calib_s[sc], calib.cracked)
        rules[sc] = dict(threshold=t, calibration_f1=f1_cal)
        rep[f'pred_{sc}'] = (rep[sc] >= t).astype(int)
    rules['any_pixel'] = dict(threshold=None, calibration_f1=None)
    rep['pred_any_pixel'] = rep['any_pixel']
    for sc, info in rules.items():
        score_col = 'crack_pixel_ratio' if sc == 'any_pixel' else sc
        for surf, g in [('all', rep)] + [(SURFACE.get(s, s), g) for s, g in rep.groupby('surface')]:
            br = binary_report(g.cracked, g[f'pred_{sc}'], g[score_col], n_boot=cfg['n_boot'] if surf == 'all' else 200,
                               seed=cfg['seed'])
            rows.append(dict(rule=('any crack pixel (baseline)' if sc == 'any_pixel' else f'{sc} >= t'), score=score_col,
                             threshold=info['threshold'], surface=surf, pool='test groups', calibration='train groups (best F1)'
                             if info['threshold'] is not None else 'none', **br))
    scores_tab = pd.DataFrame(rows)
    summary['image_level_scores'] = dict(calibration_pool=f'{len(calib)} balanced patches from training groups',
                                         report_pool=f'{len(rep)} balanced patches from test groups', rules=rules)
    best = scores_tab[(scores_tab.surface == 'all') & scores_tab.threshold.notna()].sort_values('auc', ascending=False)
    top = best.iloc[0][['rule', 'auc', 'f1', 'recall', 'precision']].to_dict() if len(best) else None
    summary['image_level_scores']['best_by_auc'] = top
    return summary, ext, supp, scores_tab


# ----------------------------------------------------------------------------------------------------------------------
# Post-processing check on validation (does removing small specks also delete real thin cracks?)
# ----------------------------------------------------------------------------------------------------------------------
def postprocess_check(raw_preds: dict, refs: dict, grid=(0, 4, 8, 16, 32, 64), frac_per_px=2e-5 / 16, default_px=16,
                      min_gain=0.002) -> tuple[pd.DataFrame, dict]:
    """Validation scores for each minimum component size. ``raw_preds``: {image: raw class map}; ``refs``: {image:
    (reference mask, classes to score)}. CRACK500 references score the crack class (manual masks), CODEBRIM references
    spalling and corrosion only (their crack labels are SAM blobs). Returns (table, chosen setting): the best mean IoU,
    but the current default is kept unless another size beats it by at least ``min_gain`` (no change for noise)."""
    from .metrics import metrics_from_cm
    rows = []
    for px in grid:
        cm = {c: np.zeros((NUM_CLASSES, NUM_CLASSES)) for c in (1, 2, 3)}
        for img, raw in raw_preds.items():
            if img not in refs:
                continue
            ref, classes = refs[img]
            p = postprocess(raw, px, px * frac_per_px) if px else raw
            if ref.shape != p.shape:
                ref = cv2.resize(ref, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_NEAREST)
            v = ref != 255
            idx = ref[v].astype(np.int64) * NUM_CLASSES + p[v]
            c_img = np.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
            for c in classes:
                cm[c] += c_img
        ious = {CLASSES[c]: metrics_from_cm(cm[c])[f'IoU_{CLASSES[c]}'] for c in (1, 2, 3)}
        rows.append(dict(min_component_px=px, min_component_frac=px * frac_per_px, **{f'IoU_{k}': v for k, v in ious.items()},
                         mean_IoU=float(np.nanmean(list(ious.values())))))
    tab = pd.DataFrame(rows)
    b = tab.loc[tab.mean_IoU.idxmax()]
    d = tab[tab.min_component_px == default_px]
    if len(d) and b.mean_IoU - d.mean_IoU.iloc[0] < min_gain:
        b = d.iloc[0]
    return tab, dict(min_component_px=int(b.min_component_px), min_component_frac=float(b.min_component_frac))


# ----------------------------------------------------------------------------------------------------------------------
# 6.2 CODEBRIM cracks against the human bounding boxes (no SAM masks involved)
# ----------------------------------------------------------------------------------------------------------------------
BOX_HIT_FRACS = (0.10, 0.25, 0.50)        # fixed in advance; 0.25 is the headline rule


def crack_box_counts(pred, boxes, crack=1, fracs=BOX_HIT_FRACS):
    """Score a predicted class map against the human crack BOXES of one image (no SAM involved).

    A box is 'found' when the skeleton of the predicted crack inside it is at least ``frac`` x the box's longer side
    (a crack box is drawn around one crack, so its long side is roughly the crack's length). Precision side: predicted
    crack pixels inside any crack box vs all predicted crack pixels."""
    from skimage.morphology import skeletonize
    p = pred == crack
    inside = np.zeros(p.shape, bool)
    lengths = []
    for x0, y0, x1, y1 in boxes:
        inside[y0:y1, x0:x1] = True
        lengths.append(skeletonize(p[y0:y1, x0:x1]).sum() / max(x1 - x0, y1 - y0, 1))
    lengths = np.array(lengths)
    return dict(n_boxes=len(boxes), **{f'found_{f:.2f}': int((lengths >= f).sum()) for f in fracs},
                crack_px=int(p.sum()), crack_px_in_boxes=int((p & inside).sum()))


def crack_box_report(counts: pd.DataFrame, n_boot=1000, seed=0, fracs=BOX_HIT_FRACS) -> dict:
    """Box recall at each rule, pixel precision and F1 (headline rule 0.25), with 95% bootstrap CIs over images."""
    c = counts
    W = np.random.default_rng(seed).multinomial(len(c), np.full(len(c), 1 / len(c)), size=n_boot).astype(float)

    def ci(num, den):
        num, den = c[num].to_numpy(float), c[den].to_numpy(float)
        b = (W @ num) / np.maximum(W @ den, 1e-9)
        return float(num.sum() / max(den.sum(), 1e-9)), [float(x) for x in np.quantile(b, [0.025, 0.975])]

    out = dict(n_images=int(len(c)), n_boxes=int(c.n_boxes.sum()),
               reference='human crack boxes from CODEBRIM (no SAM masks)',
               rule='box found if predicted crack skeleton inside it >= frac x the box long side')
    for f in fracs:
        out[f'box_recall_{f:.2f}'], out[f'box_recall_{f:.2f}_ci'] = ci(f'found_{f:.2f}', 'n_boxes')
    out['pixel_precision'], out['pixel_precision_ci'] = ci('crack_px_in_boxes', 'crack_px')
    r, p = out['box_recall_0.25'], out['pixel_precision']
    out['f1_0.25'] = 2 * p * r / (p + r) if p + r else 0.0
    return out


def codebrim_box_evaluation(ctx: Context, predictor, cb_test: pd.DataFrame):
    """Crack scores for the CODEBRIM test images against the human boxes. Returns (per-image counts, report)."""
    from .sam_labels import crack_boxes, image_size
    from .training import predict_many
    rows = list(cb_test.itertuples())
    imgs = (read_rgb(r.cache_image) for r in rows)
    recs = []
    for r, pred in zip(rows, predict_many(predictor, imgs)):
        boxes = crack_boxes(r.boxes, pred.shape[1] / image_size(r.image)[0], pred.shape)
        recs.append(dict(image=Path(r.image).name, **crack_box_counts(pred, boxes)))
    counts = pd.DataFrame(recs)
    return counts, crack_box_report(counts)


# ----------------------------------------------------------------------------------------------------------------------
# Training length: were 30 epochs enough?
# ----------------------------------------------------------------------------------------------------------------------
def training_length_report(results_dir, last=5) -> pd.DataFrame:
    """Per history_*.csv: epochs run, epoch of best validation mIoU, and whether validation mIoU was still rising over
    the last ``last`` epochs (new maximum in that window and a positive linear slope)."""
    rows = []
    for f in sorted(Path(results_dir).glob('history_*.csv')):
        h = pd.read_csv(f)
        if len(h) < last + 1:
            continue
        v = h.val_mIoU.to_numpy()
        slope = float(np.polyfit(np.arange(last), v[-last:], 1)[0])
        new_max = bool(v[-last:].max() > v[:-last].max())
        rows.append(dict(model=f.stem[len('history_'):], epochs_run=len(h), best_epoch=int(h.epoch.iloc[int(np.argmax(v))]),
                         best_val_mIoU=float(v.max()), last_val_mIoU=float(v[-1]), slope_last=slope,
                         still_rising=bool(new_max and slope > 0)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# 9.4 Case studies and 9.5 inference time
# ----------------------------------------------------------------------------------------------------------------------
def pick_cases(ta: pd.DataFrame) -> dict:
    """Choose the case-study test images.

    One image with no defect, one per single defect type, one with mixed defects and the most severe
    remaining image (lowest BCI). Returns {case name: image path}.
    """
    picks = {}

    def first(q):
        c = ta.query(q)
        c = c[~c.image.isin(list(picks.values()))]
        return None if c.empty else c.iloc[0].image

    picks['no defect'] = first('n_defect_types == 0')
    picks['crack only'] = first('R_crack < 7 and R_spalling == 7 and R_corrosion_staining == 7')
    picks['spalling only'] = first('R_spalling < 7 and R_crack == 7 and R_corrosion_staining == 7')
    picks['corrosion only'] = first('R_corrosion_staining < 7 and R_crack == 7 and R_spalling == 7')
    picks['mixed defects'] = first('n_defect_types >= 2')
    rest = ta[~ta.image.isin([p for p in picks.values() if p])].sort_values('BCI_literature')
    picks['most severe'] = rest.iloc[0].image if len(rest) else None
    return {k: v for k, v in picks.items() if v}


def inference_timing(ctx: Context, models: dict, images, predictor_cls, th) -> pd.DataFrame:
    """Batch size 1: model forward only, and the full image -> BCI pipeline."""
    import torch
    cfg = ctx.cfg

    def sync():
        if ctx.device.type == 'cuda':
            torch.cuda.synchronize()
        elif ctx.device.type == 'mps':
            torch.mps.synchronize()

    rows = []
    for arch, m in models.items():
        pr = predictor_cls(ctx, m)
        x = pr.tf(image=images[0])['image'].unsqueeze(0).to(ctx.device)
        with torch.no_grad():
            for _ in range(5):
                m(x)
        mt, pt = [], []
        for img in images:
            x = pr.tf(image=img)['image'].unsqueeze(0).to(ctx.device)
            sync()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type=ctx.amp_dev, enabled=ctx.use_amp):
                m(x)
            sync()
            mt.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            assess(severity(postprocess(pr(img), cfg['min_component_px'], cfg['min_component_frac'])), th)
            sync()
            pt.append(time.perf_counter() - t0)
        rows.append(dict(model=arch, params_M=sum(p.numel() for p in m.parameters()) / 1e6,
                         model_ms_mean=1e3 * np.mean(mt), model_ms_std=1e3 * np.std(mt),
                         pipeline_ms_mean=1e3 * np.mean(pt), pipeline_ms_std=1e3 * np.std(pt), pipeline_fps=1 / np.mean(pt)))
    t = pd.DataFrame(rows)
    t['hardware'] = ctx.hw.get('gpu') or ctx.hw.get('cpu')
    t['input'] = f"{ctx.img_size}x{ctx.img_size} model input; pipeline at <={cfg['cache_max_side']} px"
    return t


# ----------------------------------------------------------------------------------------------------------------------
# 9.7 Blind human-rating study
# ----------------------------------------------------------------------------------------------------------------------
RATER_INSTRUCTIONS = """# Building condition rating sheet

You will see {n} photos of concrete/masonry surfaces (IMG_001 ... IMG_{n:03d}). For each photo give ONE overall
condition grade from 0 to 7 for the visible surface, using the scale below. Rate each photo on its own; do not look
at any model output. Write your grade in your own column (rater_1, rater_2, ...) of `human_ratings.csv`.
Leave a cell empty if you cannot judge the photo.

| Grade | Description |
|---|---|
{table}

Rough guide: hairline cracks only -> 5-6; clear open cracks or small spalls -> 3-4; wide/long cracking, large
spalling or extensive corrosion staining -> 0-2; no visible defect -> 7.
"""


def make_rating_sheet(ctx: Context, ta: pd.DataFrame, n=60, seed=42) -> Path:
    """Export a blind, stratified sample of test images for independent human rating (created once, then kept)."""
    d = ctx.dirs['review'] / 'human_rating'
    sheet = d / 'human_ratings.csv'
    if sheet.exists():
        print('rating sheet already exists (kept so image IDs stay stable):', sheet)
        return sheet
    (d / 'images').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = ta.assign(grade=ta.BCI_literature.round().clip(0, 7).astype(int))
    strata = t.groupby(['source', 'grade'])
    per = max(1, n // max(1, strata.ngroups))
    pick = pd.concat([g.sample(min(len(g), per), random_state=seed) for _, g in strata])
    if len(pick) < n:
        rest = t.drop(pick.index)
        pick = pd.concat([pick, rest.sample(min(len(rest), n - len(pick)), random_state=seed)])
    pick = pick.sample(frac=1, random_state=int(rng.integers(1 << 30))).head(n).reset_index(drop=True)
    key = []
    for i, r in pick.iterrows():
        iid = f'IMG_{i + 1:03d}'
        write_rgb(d / 'images' / f'{iid}.jpg', resize_max(read_rgb(r.image), 1024)[0], quality=92)
        key.append(dict(id=iid, image=r.image, source=r.source))
    pd.DataFrame({'id': [k['id'] for k in key], 'rater_1': '', 'rater_2': '', 'rater_3': ''}).to_csv(sheet, index=False)
    pd.DataFrame(key).to_csv(d / '_key_do_not_give_to_raters.csv', index=False)
    table = '\n'.join(f'| {g} | {BCA_DESCRIPTORS[g]} |' for g in range(7, -1, -1))
    (d / 'INSTRUCTIONS.md').write_text(RATER_INSTRUCTIONS.format(n=len(key), table=table), encoding='utf-8')
    print(f'Exported {len(key)} images to {d / "images"}. Give raters the images, INSTRUCTIONS.md and human_ratings.csv.')
    return sheet


def human_agreement(ctx: Context, ta: pd.DataFrame) -> dict | None:
    """Agreement of the automated BCI with the human consensus, and between raters. Reads the filled sheet
    ``human_rated.csv`` if it exists (returned by the raters), else ``human_ratings.csv``."""
    d = ctx.dirs['review'] / 'human_rating'
    sheet, keyp = d / 'human_ratings.csv', d / '_key_do_not_give_to_raters.csv'
    if (d / 'human_rated.csv').exists():
        sheet = d / 'human_rated.csv'
    if not (sheet.exists() and keyp.exists()):
        return None
    hr = pd.read_csv(sheet)
    raters = [c for c in hr.columns if c.lower().startswith('rater')]
    hr[raters] = hr[raters].apply(pd.to_numeric, errors='coerce')
    raters = [c for c in raters if hr[c].notna().sum() >= 5]
    if not raters:
        print(f'No ratings yet in {sheet}.')
        return None
    # match on file name, not full path: the data folder may have moved since the sheet was made
    key = pd.read_csv(keyp).assign(_name=lambda k: k.image.map(lambda p: Path(str(p).replace('\\', '/')).name))
    tb = ta[['image', 'BCI_literature', 'BCI_equal', 'n_defect_types']].rename(columns={'image': 'image_now'})
    tb = tb.assign(_name=tb.image_now.map(lambda p: Path(str(p).replace('\\', '/')).name)).drop_duplicates('_name')
    df = key.merge(hr, on='id').merge(tb, on='_name').drop(columns='_name')
    if len(df) < len(hr):
        print(f'WARNING: only {len(df)} of {len(hr)} rated images found in this run\'s test table')
    df['consensus'] = df[raters].mean(1)
    cfg = ctx.cfg
    res = dict(raters=raters, n_images=int(df.consensus.notna().sum()),
               BCI_literature_vs_humans=agreement(df.BCI_literature, df.consensus, cfg['n_boot'], seed=cfg['seed']),
               BCI_equal_vs_humans=agreement(df.BCI_equal, df.consensus, cfg['n_boot'], seed=cfg['seed']))
    if len(raters) >= 2:
        pair = {}
        for a, b in combinations(raters, 2):
            ok = df[a].notna() & df[b].notna()
            pair[f'{a}~{b}'] = weighted_kappa(df.loc[ok, a].round(), df.loc[ok, b].round())
        res['inter_rater_quadratic_kappa'] = pair
        res['inter_rater_kappa_mean'] = float(np.nanmean(list(pair.values())))
        # model vs each rater, compared with how well raters agree with each other (human ceiling)
        res['BCI_vs_each_rater_kappa'] = {r: weighted_kappa(df.loc[df[r].notna(), 'BCI_literature'].round().clip(0, 7),
                                                            df.loc[df[r].notna(), r].round()) for r in raters}
    ctx.save_csv(df, 'human_rating_merged.csv')
    ctx.save_json(res, 'human_agreement.json')
    return res
