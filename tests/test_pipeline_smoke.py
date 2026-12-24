# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""End-to-end smoke test of the final pipeline on synthetic images (CPU, about a minute):
train -> crack threshold on validation -> test evaluation with CIs -> severity -> ratings -> BCI -> monotonicity ->
weight sensitivity -> threshold stability -> SDNET2018 scores -> timing -> human-rating sheet.
It also checks that batched inference gives the same result as one image at a time.

Run from the project folder:  python -m tests.test_pipeline_smoke
"""
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('BA_DEVICE', 'cpu')          # the test is meant to run without a GPU (BA_DEVICE=cuda to try it on one)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from building_assessment import analysis, datasets, metrics, severity, training, viz  # noqa: E402
from building_assessment.config import ARCHS, make_context  # noqa: E402
from building_assessment.io_utils import read_rgb, resize_max, write_rgb  # noqa: E402

TIMES = {}


@contextmanager
def timed(name):
    """Record how long a section of the test takes."""
    t0 = time.perf_counter()
    yield
    TIMES[name] = time.perf_counter() - t0


def boxes_from_mask(m):
    """CODEBRIM-like boxes: one per connected component of each defect class."""
    out = []
    for c in (1, 2, 3):
        n, _, stats, _ = cv2.connectedComponentsWithStats((m == c).astype(np.uint8))
        for x, y, w, h, _ in stats[1:n]:
            # padded so the fat 'SAM' crack blob (dilated 4 px) stays inside its box, as real SAM masks are clipped
            out.append(dict(box=[int(x) - 5, int(y) - 5, int(x + w) + 5, int(y + h) + 5], targets=[c], excluded_only=False))
    return out


def synth(root: Path, n, multiclass, seed):
    """Concrete-like noise with drawn cracks (and spalling/corrosion blobs when multiclass). For the multi-class set a
    'SAM-like' mask with fat crack blobs is written too (``mask_sam``), as SAM produces from CODEBRIM boxes."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        img = (rng.normal(150, 12, (96, 128, 3))).clip(0, 255).astype(np.uint8)
        m = np.zeros((96, 128), np.uint8)
        if rng.random() < .85:
            p0, p1 = tuple(int(v) for v in rng.integers(5, 90, 2)), tuple(int(v) for v in rng.integers(5, 120, 2))
            cv2.line(m, p0, p1, 1, int(rng.integers(1, 5)))
        if multiclass and rng.random() < .5:
            cv2.circle(m, tuple(int(v) for v in rng.integers(20, 80, 2)), int(rng.integers(5, 15)), 2, -1)
        if multiclass and rng.random() < .4:
            cv2.ellipse(m, (int(rng.integers(20, 100)), int(rng.integers(20, 70))), (12, 6), 0, 0, 360, 3, -1)
        img[m == 1] = 40
        img[m == 2] = 100
        img[m == 3] = (170, 90, 30)
        ip, mp = root / f'{i}.jpg', root / f'{i}.png'
        write_rgb(ip, img)
        cv2.imwrite(str(mp), m * (255 if not multiclass else 1))
        split = 'train' if i % 5 < 3 else 'val' if i % 5 == 3 else 'test'
        row = dict(image=str(ip), mask=str(mp), image_use=str(ip), mask_use=str(mp), split=split)
        if multiclass:
            sam = m.copy()
            sam[cv2.dilate((m == 1).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 1
            sp = root / f'{i}_sam.png'
            cv2.imwrite(str(sp), sam)
            row.update(mask=str(sp), mask_use=str(sp), cache_image=str(ip), boxes=boxes_from_mask(m))
        rows.append(row)
    return pd.DataFrame(rows)


def synth_sdnet(root: Path, n=48, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        s, cracked = 'DPW'[i % 3], i % 2
        d = root / s / f"{'C' if cracked else 'U'}{s}"
        d.mkdir(parents=True, exist_ok=True)
        img = rng.normal(150, 12, (64, 64, 3)).clip(0, 255).astype(np.uint8)
        if cracked:
            cv2.line(img, (5, int(rng.integers(5, 60))), (60, int(rng.integers(5, 60))), (40, 40, 40), 2)
        p = d / f'{i // 6:03d}-{i}.jpg'
        write_rgb(p, img)
        split = 'test' if (i // 6) % 4 == 0 else 'train'
        rows.append(dict(image=str(p), cracked=cracked, surface=s, group=f'{s}_{i // 6:03d}', split=split))
    return pd.DataFrame(rows)


def main():
    tmp = Path(tempfile.mkdtemp())
    ctx = make_context(project_dir=str(tmp / 'proj'), run_tag='smoke')
    # tiny settings so the test runs on a CPU in about a minute
    ctx.cfg.update(encoder_weights=None, img_size=64, epochs=2, num_workers=0, eval_workers=0, n_boot=100, threshold_boot=10, timing_n=3,
                   human_sheet_n=8, cpu_threads=2, io_threads=2, sdnet_n_per_class=4, sdnet_supp_n=16, sdnet_calib_n=16, infer_batch=8)

    crack_df = synth(tmp / 'crack', 30, False, 0).assign(source='CRACK500')
    cb_df = synth(tmp / 'cb', 30, True, 1).assign(source='CODEBRIM')
    cb_df['classes'] = [sorted(set(np.unique(cv2.imread(m, 0))) - {0}) for m in cb_df['mask_use']]

    with timed('data loaders + cache'):
        ds, loaders = datasets.build_loaders(ctx, crack_df, cb_df)
    assert len(ds['train']) == 36, len(ds['train'])
    x, y = ds['train'][0]
    assert x.dtype == torch.uint8 and y.dtype == torch.long and tuple(x.shape) == (3, 64, 64)

    # train both architectures
    models = {}
    with timed('training (2 epochs x 2 archs)'):
        for arch in ARCHS:
            m, h = training.train_model(ctx, arch, loaders, verbose=False)
            assert len(h) == 2 and (ctx.dirs['checkpoints'] / f'{arch}_best.pt').exists()
            models[arch] = m
    # resuming a finished run must not retrain
    _, h2 = training.train_model(ctx, 'unet', loaders, verbose=False)
    assert len(h2) == 2

    # crack threshold tuned on validation only, then every set scored under argmax and the tuned threshold
    def val_sets(df_c, df_b):
        return {'CRACK500': datasets.eval_loader(ctx, df_c[df_c.split == 'val'], True),
                'CODEBRIM': datasets.eval_loader(ctx, df_b[df_b.split == 'val'], False)}
    with timed('crack-threshold tuning (validation)'):
        tuned = {a: training.tune_crack_threshold(ctx, m, list(val_sets(crack_df, cb_df).values())) for a, m in models.items()}
    assert all(0 < v['t'] < 1 and v['val_IoU_crack_at_t'] >= 0 for v in tuned.values())
    test_loaders = {'CRACK500': datasets.eval_loader(ctx, crack_df[crack_df.split == 'test'], True),
                    'CODEBRIM': datasets.eval_loader(ctx, cb_df[cb_df.split == 'test'], False)}
    with timed('test evaluation (argmax + tuned, one pass)'):
        res, per_img, tol = training.evaluate_models(ctx, models, test_loaders, val_sets(crack_df, cb_df),
                                                     crack_ts={a: v['t'] for a, v in tuned.items()})
    assert {'CRACK500', 'CODEBRIM', 'Combined', 'Combined (no CODEBRIM crack)', 'VALIDATION',
            'VALIDATION (no CODEBRIM crack)'} <= set(res.test_set)
    assert set(res.decision) == {'argmax', 'tuned'} and 'tol_F1' in res and 'reference' in res
    comb = res[(res.model == 'unet') & (res.test_set == 'Combined') & (res.decision == 'argmax')].iloc[0]
    assert np.isclose(comb.mIoU_defects, metrics.metrics_from_cm(per_img[('unet', 'Combined', 'argmax')].sum(0))['mIoU_defects'])
    # the argmax numbers do not depend on whether a tuned decision is evaluated alongside
    res_a, _, _ = training.evaluate_models(ctx, models, test_loaders, val_sets(crack_df, cb_df))
    num = [c for c in res_a.columns if c not in ('crack_t',)]
    pd.testing.assert_frame_equal(res_a[num].reset_index(drop=True), res.loc[res.decision == 'argmax', num].reset_index(drop=True))
    nocrack = per_img[('unet', 'Combined (no CODEBRIM crack)', 'argmax')]
    assert nocrack[-len(cb_df[cb_df.split == 'test']):, 1, :].sum() == 0
    ci = metrics.bootstrap_ci(per_img[('unet', 'Combined', 'argmax')], n_boot=100)
    print(ci); assert (ci.ci_low.isna() | (ci.ci_low <= ci.estimate + 1e-12)).all()
    assert 'mIoU_defects_excl_crack' in set(ci.metric)
    diff = metrics.paired_bootstrap(per_img[('unet', 'Combined', 'argmax')], per_img[('unetplusplus', 'Combined', 'argmax')], n_boot=100)
    assert 'p_value' in diff
    best_arch, _ = training.select_best(res)
    training.save_per_image(ctx, per_img, tol, {'CRACK500': list(crack_df[crack_df.split == 'test'].image)})
    assert (ctx.dirs['results'] / 'per_image_confusion.npz').exists()

    # batched inference = single-image inference (identical argmax, probabilities within 1e-3)
    load = lambda p: resize_max(read_rgb(p), ctx.cfg['cache_max_side'])[0]  # noqa: E731
    pred = training.Predictor(ctx, models[best_arch])
    imgs = [load(p) for p in list(crack_df.image[:6]) + list(cb_df.image[:6])]
    imgs.append(cv2.resize(imgs[0], (77, 51)))                      # odd size in the same batch
    with timed('inference: one image at a time x13'):
        single = [pred(im, return_probs=True) for im in imgs]
    with timed('inference: batched x13'):
        batched = pred.predict_batch(imgs, return_probs=True)
    for (ms, ps), (mb, pb) in zip(single, batched):
        top2 = np.sort(ps, 0)[-2:]
        tie = (top2[1] - top2[0]) < 1e-5              # pixels where two classes are equally likely (float noise decides)
        assert np.abs(ps - pb).max() < 1e-3, np.abs(ps - pb).max()
        assert np.array_equal(ms[~tie], mb[~tie]), ((ms != mb).sum(), tie.sum())
    tuned_pred = training.Predictor(ctx, models[best_arch], crack_t=tuned[best_arch]['t'])
    mt, pt = tuned_pred(imgs[0], return_probs=True)
    assert np.array_equal(mt == 1, pt[1] >= tuned[best_arch]['t'])

    with timed('severity: development + test (batched)'):
        raw_val = {}
        dev = pd.concat([severity.run_severity(ctx, pred, d[d.split.isin(['train', 'val'])], b, load, raw_store=raw_val)
                         for d, b in [(crack_df, True), (cb_df, False)]])
        preds = {}
        test_sev = pd.concat([severity.run_severity(ctx, pred, d[d.split == 'test'], b, load, keep_preds=preds)
                              for d, b in [(crack_df, True), (cb_df, False)]], ignore_index=True)
    with timed('severity: test (one image at a time)'):
        old = pd.concat([severity.run_severity(ctx, lambda im: pred(im), d[d.split == 'test'], b, load)
                         for d, b in [(crack_df, True), (cb_df, False)]], ignore_index=True)
    pd.testing.assert_frame_equal(old, test_sev)
    assert len(raw_val) == int((crack_df.split == 'val').sum() + (cb_df.split == 'val').sum())

    # post-processing check on validation: CRACK500 scores crack (manual), CODEBRIM spalling/corrosion only
    refs = {r.image_use: (cv2.imread(r.mask_use, 0) // 255, (1,)) for _, r in crack_df[crack_df.split == 'val'].iterrows()}
    refs |= {r.image_use: (cv2.imread(r.mask_use, 0), (2, 3)) for _, r in cb_df[cb_df.split == 'val'].iterrows()}
    post_tab, post_best = analysis.postprocess_check(raw_val, refs, ctx.cfg['postprocess_grid'])
    assert len(post_tab) == len(ctx.cfg['postprocess_grid']) and 'min_component_px' in post_best

    # A 2-epoch toy model may predict (almost) nothing. Then grade the reference masks instead, so the rating, BCI,
    # monotonicity and human-agreement code is exercised on a realistic spread of grades.
    if (dev[list(severity.SEV_VARS)] > 0).sum().min() == 0:
        def ref_sev(d, b, keep=None):
            rows = []
            for _, r in d.iterrows():
                m = cv2.imread(r['mask_use'], 0) // (255 if b else 1)
                if keep is not None:
                    keep[r.image_use] = m
                rows.append(dict(image=r.image_use, mask=r['mask_use'], binary=b, source=r.source, split=r.split, **severity.severity(m)))
            return pd.DataFrame(rows)
        dev = pd.concat([ref_sev(d[d.split != 'test'], b) for d, b in [(crack_df, True), (cb_df, False)]], ignore_index=True)
        preds = {}
        test_sev = pd.concat([ref_sev(d[d.split == 'test'], b, preds) for d, b in [(crack_df, True), (cb_df, False)]], ignore_index=True)
    th = severity.fit_thresholds(dev)
    ta = pd.concat([test_sev, severity.assess_frame(test_sev, th)], axis=1)
    with timed('monotonicity + sensitivity + threshold stability'):
        mono, summ = analysis.monotonicity_real(list(preds.values()) or [cv2.imread(cb_df['mask_use'][0], 0)], th, threads=2)
        sens, by_n = analysis.weight_sensitivity(ta)
        cuts, stab = severity.threshold_stability(dev, test_sev, n_boot=10)
        syn = analysis.monotonicity_synthetic(th)
    assert syn.rating_non_increasing.all()

    # SDNET: baseline 'any pixel' rule plus calibrated patch scores (calibrated on train groups, reported on test groups)
    sd_df = synth_sdnet(tmp / 'sdnet')
    with timed('SDNET evaluation (batched, each patch once)'):
        summ_sd, ext, supp, sd_scores = analysis.sdnet_evaluation(ctx, pred, sd_df)
    assert 'image_level' in summ_sd and 'image_level_scores' in summ_sd
    assert set(sd_scores.pool) == {'test groups'} and 'any crack pixel (baseline)' in set(sd_scores.rule)
    assert {'max_prob >= t', 'top16_mean >= t'} <= set(sd_scores.rule) and 'auc_ci' in sd_scores

    with timed('inference timing'):
        t = analysis.inference_timing(ctx, models, [load(p) for p in test_sev.image[:3]], training.Predictor, th)
    assert (t.pipeline_ms_mean > 0).all()

    # figures render without error
    cis = [metrics.bootstrap_ci(per_img[(a, 'Combined', 'argmax')], n_boot=50).assign(model=a, test_set='Combined') for a in ARCHS]
    viz.iou_with_ci(ctx, pd.concat(cis))
    viz.case_figure(ctx, analysis.pick_cases(ta) or {'x': ta.image.iloc[0]}, lambda im: pred(im), th)

    # blind human-rating study round trip with simulated raters
    sheet = analysis.make_rating_sheet(ctx, ta, n=8)
    hr = pd.read_csv(sheet)
    key = pd.read_csv(sheet.parent / '_key_do_not_give_to_raters.csv').merge(ta[['image', 'BCI_literature']], on='image')
    rng = np.random.default_rng(0)
    for r in ['rater_1', 'rater_2', 'rater_3']:
        hr[r] = np.clip(np.round(key.BCI_literature.values + rng.normal(0, .7, len(key))), 0, 7)
    hr.to_csv(sheet, index=False)
    agree = analysis.human_agreement(ctx, ta)
    assert agree and 'inter_rater_kappa_mean' in agree and agree['BCI_literature_vs_humans']['n'] == len(key)

    print('smoke test passed |', res[['model', 'test_set', 'decision', 'mIoU_defects', 'tol_F1']].round(3).to_string(index=False))
    print('paired diff:', diff, '\nthreshold stability:', stab, '\ntuned crack t:', {a: v['t'] for a, v in tuned.items()},
          '\nhuman agreement (simulated):', {k: agree['BCI_literature_vs_humans'][k] for k in ('spearman_rho', 'quadratic_kappa', 'MAE')})
    print('\ntime per section (CPU, synthetic data, 64 px):')
    for k, v in TIMES.items():
        print(f'  {k:<50} {v:6.1f}s')
    print(f'total {sum(TIMES.values()):.1f}s, finished {time.strftime("%H:%M:%S")}')


if __name__ == '__main__':
    main()
