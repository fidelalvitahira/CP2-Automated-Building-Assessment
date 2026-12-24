# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Unit tests for the measurement, rating and statistics code (no GPU or datasets needed).

Run from the project folder:  python -m tests.test_core      (or: python -m pytest tests)
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from building_assessment import data, metrics, severity  # noqa: E402
from building_assessment.analysis import monotonicity_synthetic, weight_sensitivity  # noqa: E402
from building_assessment.config import SEV_VARS, W_EQ, W_LIT  # noqa: E402

RNG = np.random.default_rng(0)


def _dev_table(n=400):
    return pd.DataFrame({v: np.where(RNG.random(n) < .3, 0, RNG.gamma(2, .02, n)) for v in SEV_VARS})


# ---------------------------------------------------------------- severity
def test_crack_length_and_width():
    m = np.zeros((200, 400), np.uint8)
    cv2.line(m, (50, 100), (350, 100), 1, 7)
    s = severity.crack_severity(m > 0)
    assert abs(s['crack_length_px'] - 300) / 300 < 0.03, s
    assert 7 <= s['crack_width_px'] <= 11, s          # 2 x EDT overestimates by about 1-3 px on odd widths
    assert s['crack_components'] == 1
    assert math.isclose(s['crack_length_norm'], s['crack_length_px'] / math.hypot(200, 400))


def test_diagonal_length():
    m = np.zeros((300, 300), np.uint8)
    cv2.line(m, (20, 20), (220, 220), 1, 3)
    s = severity.crack_severity(m > 0)
    assert abs(s['crack_length_px'] - 200 * math.sqrt(2)) / (200 * math.sqrt(2)) < 0.05, s


def test_empty_mask():
    s = severity.severity(np.zeros((64, 64), np.uint8))
    assert s['crack_width_px'] == 0 and s['spalling_area_ratio'] == 0
    a = severity.assess(s, severity.fit_thresholds(_dev_table()))
    assert a['BCI_literature'] == 7.0 and a['R_crack'] == 7


def test_postprocess_removes_specks():
    p = np.zeros((100, 100), np.uint8)
    p[10:12, 10:12] = 1          # 4 px speck
    p[50:70, 50:70] = 2          # real region
    out = severity.postprocess(p, min_component_px=16)
    assert (out == 1).sum() == 0 and (out == 2).sum() == 400


# ---------------------------------------------------------------- ratings and BCI
def test_rating_bands():
    th = {v: [1, 2, 3, 4, 5, 6] for v in SEV_VARS}
    assert severity.rate(0, 'crack_width_norm', th) == 7
    assert severity.rate(0.5, 'crack_width_norm', th) == 6
    assert severity.rate(6.5, 'crack_width_norm', th) == 0
    assert [severity.rate(x, 'crack_width_norm', th) for x in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5)] == [6, 5, 4, 3, 2, 1, 0]


def test_bci_single_defect_equals_rating():
    rt = {'R_crack': 3, 'R_spalling': 7, 'R_corrosion_staining': 7}
    assert severity.bci(rt, W_LIT) == 3 == severity.bci(rt, W_EQ)


def test_bci_weighted_mean():
    rt = {'R_crack': 2, 'R_spalling': 6, 'R_corrosion_staining': 2}
    exp = (W_LIT['crack'] * 2 + W_LIT['spalling'] * 6 + W_LIT['corrosion_staining'] * 2) / sum(W_LIT.values())
    assert math.isclose(severity.bci(rt, W_LIT), exp)


def test_assess_frame_matches_scalar():
    dev, test = _dev_table(), _dev_table(300)
    th = severity.fit_thresholds(dev)
    vec = severity.assess_frame(test, th)
    for i, r in test.iterrows():
        a = severity.assess(r, th)
        for k in ['R_crack', 'R_spalling', 'R_corrosion_staining']:
            assert a[k] == vec.loc[i, k], (i, k)
        assert math.isclose(a['BCI_literature'], vec.loc[i, 'BCI_literature'], abs_tol=1e-12)
        assert math.isclose(a['BCI_equal'], vec.loc[i, 'BCI_equal'], abs_tol=1e-12)


def test_threshold_stability_runs():
    cuts, summ = severity.threshold_stability(_dev_table(), _dev_table(200), n_boot=20)
    assert len(cuts) == 4 * 6 and 0 <= summ['mean_share_test_grade_changed'] <= 1


def test_monotonicity_synthetic_passes():
    tab = monotonicity_synthetic(severity.fit_thresholds(_dev_table()))
    assert tab.severity_monotonic.all() and tab.rating_non_increasing.all() and tab.BCI_non_increasing.all(), tab


def test_weight_sensitivity_headline_is_multi_defect():
    ta = severity.assess_frame(_dev_table(300), severity.fit_thresholds(_dev_table()))
    sens, by_n = weight_sensitivity(ta)
    assert sens['multi_defect_images']['n'] == int((ta.n_defect_types >= 2).sum())
    if 1 in by_n.index:
        assert by_n.loc[1, 'max_abs'] < 1e-9      # weights cancel with one defect type


# ---------------------------------------------------------------- metrics
def test_metrics_known_values():
    cm = np.zeros((4, 4))
    cm[0, 0], cm[1, 1], cm[1, 0], cm[0, 1] = 100, 6, 2, 2       # crack: tp 6, fn 2, fp 2
    m = metrics.metrics_from_cm(cm)
    assert math.isclose(m['IoU_crack'], 0.6) and math.isclose(m['Dice_crack'], 0.75)
    assert math.isnan(m['IoU_spalling']) and math.isclose(m['mIoU_defects'], 0.6)


def test_per_image_confusion_sums_to_batch():
    import torch
    y = torch.randint(0, 4, (3, 16, 16))
    y[0, :2] = 255
    p = torch.randint(0, 4, (3, 16, 16))
    per = metrics.per_image_confusion(p, y)
    assert torch.equal(per.sum(0), metrics.confusion(p, y))
    assert per[0].sum() == 16 * 16 - 32


def test_bootstrap_ci_brackets_estimate():
    cms = RNG.integers(0, 50, (80, 4, 4)).astype(float)
    t = metrics.bootstrap_ci(cms, n_boot=300)
    r = t.set_index('metric').loc['mIoU_defects']
    assert r.ci_low <= r.estimate <= r.ci_high


def test_paired_bootstrap_identical_models():
    cms = RNG.integers(0, 50, (60, 4, 4)).astype(float)
    d = metrics.paired_bootstrap(cms, cms, n_boot=200)
    assert d['difference'] == 0 and not d['significant']


def test_tolerant_f1_forgives_one_pixel_shift():
    g = np.zeros((64, 64), bool)
    g[32, 5:60] = True
    p = np.roll(g, 1, axis=0)
    f = metrics.tolerant_f1(metrics.tolerant_counts(p, g, tol=2))
    assert f['tol_F1'] == 1.0
    assert (g & p).sum() == 0                      # while strict IoU would be 0


def test_tolerant_f1_zero_when_nothing_predicted():
    g = np.zeros((32, 32), bool)
    g[16, 2:30] = True
    assert metrics.tolerant_f1(metrics.tolerant_counts(np.zeros_like(g), g))['tol_F1'] == 0.0
    assert np.isnan(metrics.tolerant_f1(metrics.tolerant_counts(np.zeros_like(g), np.zeros_like(g)))['tol_F1'])


def test_kappa_and_auc_against_sklearn():
    a = RNG.integers(0, 8, 200)
    b = np.clip(a + RNG.integers(-1, 2, 200), 0, 7)
    assert metrics.weighted_kappa(a, a) == 1.0
    s, y = RNG.random(300), RNG.integers(0, 2, 300)
    try:
        from sklearn.metrics import cohen_kappa_score, roc_auc_score
    except ImportError:
        return
    assert math.isclose(metrics.weighted_kappa(a, b), cohen_kappa_score(a, b, weights='quadratic', labels=list(range(8))), abs_tol=1e-9)
    assert math.isclose(metrics.auc(s, y), roc_auc_score(y, s), abs_tol=1e-9)


def test_agreement_perfect():
    x = RNG.integers(0, 8, 50).astype(float)
    r = metrics.agreement(x, x, n_boot=50)
    assert math.isclose(r['spearman_rho'], 1) and math.isclose(r['quadratic_kappa'], 1) and r['MAE'] == 0


# ---------------------------------------------------------------- splits
def test_sdnet_split_has_no_leakage_and_is_deterministic():
    sd = pd.DataFrame([dict(image=f'/x/{s}/C{s}/{g:03d}-{k}.jpg', cracked=k % 2, surface=s)
                       for s in 'DPW' for g in range(40) for k in range(10)])
    wall = pd.DataFrame(dict(image=[f'w{i}.jpg' for i in range(50)], negative=0, folder=''))
    cfg = dict(seed=42, wall_test_frac=.15, sdnet_test_frac=.2)
    w1, s1 = data.split_wall_and_sdnet(wall, sd, cfg)
    w2, s2 = data.split_wall_and_sdnet(wall, sd, cfg)
    assert data.check_no_leakage(s1)
    assert (s1.split == s2.split).all() and (w1.split == w2.split).all()
    assert 0.1 < (s1.split == 'test').mean() < 0.3


def test_stratified_split_keeps_combinations():
    df = pd.DataFrame(dict(classes=[[1]] * 30 + [[2, 3]] * 30 + [[]] * 30))
    sp = data.stratified_split(df, (0.8, 0.1, 0.1), 42)
    for key in ([1], [2, 3], []):
        sub = sp[df['classes'].apply(lambda c: c == key)]
        assert set(sub) == {'train', 'val', 'test'}


# ---------------------------------------------------------------- config and CODEBRIM box scaling
def test_final_config():
    from building_assessment import config
    cfg = config.make_config()
    assert config.RUN_TAG == 'full_aug_bal_img768'
    assert cfg['img_size'] == 768 and cfg['seed'] == 42 and cfg['strong_aug'] and cfg['balanced_sampling']
    assert cfg['encoder'] == 'mobilenet_v2' and cfg['epochs'] == 30


def test_crack_box_scaling():
    from building_assessment.sam_labels import crack_boxes
    bx = crack_boxes([dict(box=[10, 10, 100, 50], targets=[1]), dict(box=[0, 0, 5, 5], targets=[2])], 0.5, (40, 40))
    assert bx == [(5, 5, 40, 25)]


# ---------------------------------------------------------------- metrics: crack threshold, class dropping, F1 threshold
def test_crack_threshold_histogram_matches_brute_force():
    import torch
    p = torch.rand(2, 32, 32)
    y = (torch.rand(2, 32, 32) < 0.3).long()
    y[0, :3] = 255
    pos, neg = metrics.crack_hist(p, y)
    tab = metrics.crack_iou_by_threshold(pos.numpy(), neg.numpy(), [0.25, 0.5, 0.75])
    for t, iou in zip(tab.t, tab.IoU_crack):
        v = y != 255
        pr, g = (p >= t) & v, (y == 1) & v
        assert math.isclose(iou, ((pr & g).sum() / (pr | g).sum()).item(), abs_tol=1e-6)   # torch divides in float32
    t, _ = metrics.best_crack_threshold(pos.numpy(), neg.numpy(), [0.25, 0.5, 0.75])
    assert t in (0.25, 0.5, 0.75)


def test_drop_class_and_excl_crack_metric():
    cm = np.zeros((4, 4))
    cm[0, 0], cm[1, 1], cm[2, 2], cm[3, 3], cm[1, 0], cm[0, 1], cm[2, 0] = 100, 4, 8, 6, 4, 4, 2
    m = metrics.metrics_from_cm(cm)
    assert math.isclose(m['mIoU_defects_excl_crack'], (0.8 + 1.0) / 2)
    d = metrics.drop_class(cm)
    assert d[1].sum() == 0 and d[:, 1].sum() == 0 and d[2, 2] == 8 and cm[1, 1] == 4      # input untouched
    assert math.isnan(metrics.metrics_from_cm(d)['IoU_crack'])


def test_best_f1_threshold_matches_brute_force():
    s, y = RNG.random(200), RNG.integers(0, 2, 200)
    t, f = metrics.best_f1_threshold(s, y)
    brute = max(2 * ((s >= c) & (y == 1)).sum() / ((s >= c).sum() + y.sum()) for c in s if c > s.min())
    assert math.isclose(f, brute) and math.isclose(2 * ((s >= t) & (y == 1)).sum() / ((s >= t).sum() + y.sum()), brute)
    z = np.r_[np.zeros(80), RNG.random(20)]                    # mostly-zero score: 'all positive' must not be chosen
    t0, _ = metrics.best_f1_threshold(z, np.r_[RNG.integers(0, 2, 80), np.ones(20, int)])
    assert t0 > 0


# ---------------------------------------------------------------- training: decision rule and loss
def test_decide_threshold_vs_argmax():
    import torch
    from building_assessment.training import decide
    p = torch.tensor([[0.5, 0.3, 0.2, 0.0], [0.2, 0.6, 0.1, 0.1], [0.3, 0.35, 0.05, 0.3]]).T.reshape(1, 4, 1, 3)
    assert decide(p).tolist() == [[[0, 1, 1]]]
    assert decide(p, 0.25).tolist() == [[[1, 1, 1]]]
    assert decide(p, 0.5).tolist() == [[[0, 1, 0]]]       # below t: best non-crack class


# ---------------------------------------------------------------- SDNET scores, post-processing check, training length
def test_image_scores():
    from building_assessment.analysis import image_scores
    p = np.zeros((32, 32), np.float32)
    p[0, :20] = np.linspace(0.1, 0.9, 20)
    s = image_scores(p, np.zeros((32, 32), np.uint8), topk=(4,))
    assert math.isclose(s['max_prob'], 0.9, rel_tol=1e-6) and s['any_pixel'] == 0 and s['crack_pixel_ratio'] == 0
    assert math.isclose(s['top4_mean'], np.sort(p.ravel())[-4:].mean(), rel_tol=1e-6)


def test_postprocess_check_finds_thin_crack_loss():
    from building_assessment.analysis import postprocess_check
    ref = np.zeros((100, 100), np.uint8)
    ref[50, 10:30] = 1                          # a short real crack segment (20 px)
    raw = ref.copy()
    tab, best = postprocess_check({'a': raw}, {'a': (ref, (1,))}, grid=(0, 16, 64))
    iou = tab.set_index('min_component_px').IoU_crack
    assert iou[0] == 1 and iou[16] == 1 and iou[64] == 0 and best['min_component_px'] == 16      # tie: keep default
    _, best_big = postprocess_check({'a': raw}, {'a': (ref, (1,))}, grid=(0, 16, 64), default_px=64)
    assert best_big['min_component_px'] in (0, 16)                                                   # real gain: change


def test_training_length_report(tmp=None):
    import tempfile
    from building_assessment.analysis import training_length_report
    d = Path(tempfile.mkdtemp())
    e = np.arange(1, 31)
    pd.DataFrame(dict(epoch=e, val_mIoU=np.minimum(e, 20) / 40)).to_csv(d / 'history_flat.csv', index=False)
    pd.DataFrame(dict(epoch=e, val_mIoU=e / 40)).to_csv(d / 'history_rising.csv', index=False)
    r = training_length_report(d).set_index('model')
    assert not r.loc['flat', 'still_rising'] and r.loc['flat', 'best_epoch'] == 20 and r.loc['rising', 'still_rising']


def test_crack_box_scores():
    from building_assessment.analysis import crack_box_counts, crack_box_report
    pred = np.zeros((100, 100), np.uint8)
    pred[10:50, 20] = 1          # 40 px vertical crack inside box A (long side 50) -> 0.8 of it
    pred[70, 60:65] = 1          # 5 px stub inside box B (long side 40) -> 0.125
    pred[90, 0:10] = 1           # 10 px outside every box
    pred[5:9, 5:9] = 2           # spalling is ignored
    c = crack_box_counts(pred, [(10, 5, 30, 55), (55, 60, 95, 80)])
    assert c['n_boxes'] == 2 and c['found_0.10'] == 2 and c['found_0.25'] == 1 and c['found_0.50'] == 1
    assert c['crack_px'] == 55 and c['crack_px_in_boxes'] == 45
    empty = crack_box_counts(np.zeros((20, 20), np.uint8), [])
    rep = crack_box_report(pd.DataFrame([c, empty]), n_boot=200)
    assert rep['box_recall_0.25'] == 0.5 and abs(rep['pixel_precision'] - 45 / 55) < 1e-9
    assert 0 <= rep['box_recall_0.25_ci'][0] <= 0.5 <= rep['box_recall_0.25_ci'][1] <= 1
    assert abs(rep['f1_0.25'] - 2 * 0.5 * (45 / 55) / (0.5 + 45 / 55)) < 1e-9


if __name__ == '__main__':
    tests =[(k, v) for k, v in dict(globals()).items() if k.startswith('test_') and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'PASS {name}')
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f'FAIL {name}: {type(e).__name__}: {e}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
