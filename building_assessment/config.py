# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Settings of the final model, project-wide constants and the ``Context`` object.

Every hyper-parameter of the final model is written out in ``make_config`` so it can be checked against Table 3.2 of
the report. The ``Context`` object bundles the settings, the device and the output folders, and is passed to every
function that needs them (so nothing relies on global variables).
"""
from __future__ import annotations

import json
import os
import platform
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
# Classes and colours
# ----------------------------------------------------------------------------------------------------------------------
CLASSES = ['background', 'crack', 'spalling', 'corrosion_staining']
TARGETS = [1, 2, 3]                       # the three defect classes (0 is background)
NUM_CLASSES = len(CLASSES)
DEFECTS = ['crack', 'spalling', 'corrosion_staining']
IGN = 255                                 # "ignore" label: pixels that are left out of the loss and the metrics
CLASS_COLORS = np.array([[0, 0, 0], [255, 40, 40], [40, 120, 255], [255, 170, 0]], dtype=np.uint8)

# The two architectures compared in the project. Both are trained; the one with the higher validation mIoU is kept.
ARCHS = ['unet', 'unetplusplus']

# The final model's results, checkpoints and figures are stored under this name (the name the run had during the
# optimisation study, so the trained checkpoints are found again).
RUN_TAG = 'full_aug_bal_img768'

# ----------------------------------------------------------------------------------------------------------------------
# Severity measures, BCI weights and the 0-7 grade descriptions
# ----------------------------------------------------------------------------------------------------------------------
# severity measure -> the defect it rates
SEV_VARS = {'crack_width_norm': 'crack', 'crack_length_norm': 'crack',
            'spalling_area_ratio': 'spalling', 'corrosion_area_ratio': 'corrosion_staining'}

# Defect weights from Faqih and Zayed (2021), rescaled to sum to 1. Equal weights are used for the sensitivity test.
W_LIT_RAW = {'crack': 0.176, 'spalling': 0.114, 'corrosion_staining': 0.102}
W_LIT = {k: v / sum(W_LIT_RAW.values()) for k, v in W_LIT_RAW.items()}
W_EQ = {k: 1 / 3 for k in W_LIT}

# Building Condition Audit grade descriptions (grade 0 is the extra, most severe band of this project)
BCA_DESCRIPTORS = {
    7: 'Near new condition with no defects or faults',
    6: 'Very good condition with signs of minor wear and tear',
    5: 'Cosmetic defects and signs of minor faults and errors',
    4: 'Requires minor repairs and parts replacement',
    3: 'Requires major part replacement; multiple defects/faults',
    2: 'Requires significant investment to replace major functional parts',
    1: 'Reached end of economic life; not worth repair/replacement',
    0: 'Most severe data-derived band (below grade 1)',
}


def env(name, default, cast=str):
    """Read an environment variable, falling back to ``default`` (used only for folders and worker counts)."""
    v = os.environ.get(name)
    if v is None:
        return default
    if cast is bool:
        return v.strip().lower() in ('1', 'true', 'yes', 'y')
    return cast(v)


# ----------------------------------------------------------------------------------------------------------------------
# Settings of the final model (Table 3.2 of the report)
# ----------------------------------------------------------------------------------------------------------------------
def make_config() -> dict:
    """All settings of the final model in one dictionary. It is saved with the results (run_config.json)."""
    cpu = os.cpu_count() or 2
    return dict(
        # --- training (Table 3.2) ---
        seed=42,                               # one training seed for the final model
        img_size=768,                          # input size: 768 x 768 keeps hairline cracks visible after resizing
        batch_size=8,
        lr_max=5e-4, lr_min=1e-6,              # Adam, cosine decay from 5e-4 to 1e-6
        epochs=30,
        early_stop_patience=7,                 # stop when validation Dice has not improved for 7 epochs
        dice_weight=0.5,                       # loss = cross-entropy + 0.5 x Dice
        encoder='mobilenet_v2',                # small ImageNet-pretrained encoder (about 6.6 million parameters)
        encoder_weights='imagenet',
        strong_aug=True,                       # + vertical flip, brightness/contrast and blur (imitates field photos)
        balanced_sampling=True,                # images with the rarer defects (spalling, corrosion) are drawn more often
        # --- crack decision: crack if p(crack) >= t, with t chosen on the validation split (never on test) ---
        crack_t_grid=tuple(float(t) for t in np.round(np.arange(0.05, 0.951, 0.025), 3)),
        # --- post-processing: remove specks smaller than max(16 px, 2e-5 x image area) ---
        min_component_px=16,
        min_component_frac=2e-5,
        postprocess_grid=(0, 4, 8, 16, 32, 64),   # sizes compared on validation (16 is kept unless clearly worse)
        # --- data ---
        codebrim_split=(0.8, 0.1, 0.1),        # CODEBRIM train/val/test, stratified by label combination
        wall_test_frac=0.15,                   # wall photos held out for testing
        sdnet_test_frac=0.2,                   # SDNET2018 source images held out for testing
        excluded_as_ignore=True,               # CODEBRIM classes outside the project (e.g. efflorescence) -> ignore
        sam_model_type='vit_h',                # SAM model that turns CODEBRIM boxes into pixel masks
        sam_fp16=True,
        sam_max_side=1024,                     # images are given to SAM at <= 1024 px
        cache_max_side=1024,                   # images are measured (severity) at <= 1024 px
        # --- evaluation ---
        n_boot=1000,                           # bootstrap resamples for the 95% confidence intervals
        ci=0.95,
        crack_tolerance_px=2,                  # tolerance of the relaxed crack F1
        threshold_boot=200,                    # resamples for the rating-threshold stability test
        sdnet_n_per_class=25,                  # SDNET2018 patches per class for the false-positive check
        sdnet_supp_n=1000,                     # balanced SDNET2018 patches for image-level crack detection
        sdnet_calib_n=1000,                    # training-group patches used to calibrate the patch-score thresholds
        sdnet_topk=(16, 64, 256),
        timing_n=50,                           # images timed for the inference-time measurement
        human_sheet_n=60,                      # images exported for the blind human-rating study
        # --- speed only (no effect on the results) ---
        num_workers=env('BA_WORKERS', min(8, cpu), int),   # data-loader worker processes (set 0 if loading hangs)
        eval_workers=env('BA_EVAL_WORKERS', 2, int),
        cpu_threads=min(8, cpu),
        io_threads=16,
        infer_batch=16,
        prefetch_factor=4,
    )


# ----------------------------------------------------------------------------------------------------------------------
# Device and reproducibility
# ----------------------------------------------------------------------------------------------------------------------
def select_device():
    """Use the NVIDIA GPU if there is one (Apple MPS or CPU otherwise). ``BA_DEVICE`` can force a device."""
    import torch
    forced = env('BA_DEVICE', '')                 # e.g. BA_DEVICE=cpu for the CPU smoke test
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def seed_everything(seed: int):
    """Seed Python, NumPy and PyTorch so that runs can be repeated."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def hardware_info(device) -> dict:
    """Device, operating system and library versions (saved with the results)."""
    import albumentations as A
    import segmentation_models_pytorch as smp
    import torch
    gpu = torch.cuda.get_device_name(0) if device.type == 'cuda' else ('Apple MPS' if device.type == 'mps' else None)
    return dict(device=str(device), gpu=gpu, os=f'{platform.system()} {platform.release()}',
                cpu=platform.processor() or platform.machine(), python=platform.python_version(),
                torch=torch.__version__, smp=smp.__version__, albumentations=A.__version__)


# ----------------------------------------------------------------------------------------------------------------------
# Context: settings + device + folders, passed to every function
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Context:
    """Everything a pipeline step needs: the settings (cfg), the device, the data folder and the output folders."""
    cfg: dict
    device: object
    project_dir: Path
    data_dir: Path
    raw_dir: Path
    local_cache: Path
    dirs: dict = field(default_factory=dict)
    hw: dict = field(default_factory=dict)
    run_tag: str = ''

    @property
    def use_amp(self) -> bool:            # mixed precision is used on NVIDIA GPUs only
        return self.device.type == 'cuda'

    @property
    def amp_dev(self) -> str:             # device type for torch.autocast
        return 'cuda' if self.use_amp else 'cpu'

    @property
    def cm_device(self):                  # where the confusion matrices are counted
        import torch
        return self.device if self.device.type == 'cuda' else torch.device('cpu')

    @property
    def img_size(self) -> int:
        return self.cfg['img_size']

    def set_run_tag(self, tag: str):
        """Checkpoints, results and figures of this run go to <project>/<checkpoints|results|figures>/<tag>/."""
        self.run_tag = tag
        for k in ('checkpoints', 'results', 'figures'):
            self.dirs[k] = self.project_dir / k / tag
            self.dirs[k].mkdir(parents=True, exist_ok=True)

    def save_json(self, obj, name: str) -> None:
        with open(self.dirs['results'] / name, 'w') as f:
            json.dump(obj, f, indent=1, default=_json_default)

    def save_csv(self, df, name: str, **kw) -> None:
        df.to_csv(self.dirs['results'] / name, **({'index': False} | kw))


def _json_default(o):
    """Turn NumPy numbers/arrays and paths into plain JSON values."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def make_context(data_dir_path: str = '', project_dir: str | None = None, run_tag: str = RUN_TAG) -> Context:
    """Create the folders, pick the device, seed everything and return the run's Context.

    ``data_dir_path``: folder with the four datasets. ``project_dir``: where caches, checkpoints and results go.
    """
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    os.environ.setdefault('NO_ALBUMENTATIONS_UPDATE', '1')
    proj = Path(project_dir or './CP2_BuildingAssessment').resolve()
    raw, local_cache = proj / 'raw', proj / 'local_cache'
    dirs = {k: proj / k for k in ['data', 'cache', 'checkpoints', 'results', 'figures', 'review', 'downloads', 'annotations']}
    for d in [*dirs.values(), raw, local_cache]:
        d.mkdir(parents=True, exist_ok=True)
    data_dir = Path(data_dir_path).expanduser().resolve() if data_dir_path else dirs['data']
    cfg = make_config()
    device = select_device()
    seed_everything(cfg['seed'])
    ctx = Context(cfg=cfg, device=device, project_dir=proj, data_dir=data_dir, raw_dir=raw,
                  local_cache=local_cache, dirs=dirs)
    ctx.hw = hardware_info(device)
    ctx.set_run_tag(run_tag)
    return ctx
