# CP2 Automated Building Assessment using Computer Vision | Fidela Alvitahira (23135742) | Sunway University
"""Finding the four datasets, indexing their images/labels and splitting them without leakage.

Split rules:
* CRACK500: its official train / val / test folders.
* CODEBRIM: 80/10/10 by image, stratified so that every label combination appears in each split.
* SDNET2018: split by *source photograph* (the patch-name prefix), so patches cut from one photo never end up in
  both training and test.
* Wall Crack Image Dataset: a random 15% hold-out (qualitative test only).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Context
from .io_utils import ARCHIVES, IMG_EXT, is_image, unpack

# (name, keyword groups the folder name must contain, why it is needed)
DATASETS = [('CRACK500', [['crack500']], 'crack masks for training and testing'),
            ('CODEBRIM', [['codebrim']], 'spalling and corrosion staining (boxes turned into masks with SAM)'),
            ('SDNET2018', [['sdnet'], ['maguire']], 'external crack-detection test'),
            ('WallCrack', [['wall', 'crack']], 'qualitative test on smartphone wall photos')]

# CODEBRIM label -> project class (1 crack, 2 spalling, 3 corrosion staining). 'excluded' labels become "ignore".
CODEBRIM_MAP = {'crack': 1, 'spallation': 2, 'corrosionstain': 3, 'corrosion': 3,
                'exposedbars': 'excluded', 'exposedbar': 'excluded', 'efflorescence': 'excluded', 'background': None}

# words that mark a "no crack" folder in the Wall Crack dataset
NEG_WORDS = ('uncrack', 'non', 'neg', 'no_crack', 'nocrack', 'without')


# ----------------------------------------------------------------------------------------------------------------------
# Locating the dataset folders
# ----------------------------------------------------------------------------------------------------------------------
def _norm(t):
    """Lower-case and keep only letters and digits, so 'Crack-500' and 'crack500' match."""
    return ''.join(ch for ch in t.lower() if ch.isalnum())


def _matches(name, alts):
    """True if ``name`` contains every keyword of at least one keyword group."""
    n = _norm(name)
    return any(all(k in n for k in keys) for keys in alts)


def _has_files(p, exts=None):
    """True if folder ``p`` holds at least one file (optionally with one of the extensions ``exts``)."""
    return next((q for q in Path(p).rglob('*') if q.is_file() and (exts is None or q.suffix.lower() in exts)), None) is not None


def find_dataset(ctx: Context, name, alts):
    """Search the data folder (and one level of wrapper folders) for a folder or archive whose name matches."""
    search = list(dict.fromkeys([ctx.data_dir, ctx.dirs['data'], ctx.dirs['downloads']]))
    skip_self = {ctx.dirs['data'], ctx.dirs['downloads']}
    any_ds = [a for _, a, _ in DATASETS]

    def candidates(d):
        d = Path(d)
        if not d.is_dir():
            return []
        out = [d] if d not in skip_self and _matches(d.name, alts) else []
        for p in sorted(d.iterdir()):
            out.append(p)
            # look one level into a wrapper folder that is not itself a dataset
            if p.is_dir() and not p.name.startswith('.') and not any(_matches(p.name, a) for a in any_ds):
                try:
                    out += sorted(p.iterdir())
                except OSError:
                    pass
        return out

    found = []
    for d in search:
        for p in candidates(d):
            if _matches(p.name, alts) and (p.is_dir() or p.suffix.lower() in ARCHIVES):
                if p.is_dir() and not _has_files(p):
                    print(f'  skipping empty folder {p.name}')
                    continue
                found.append(p)
    found = list(dict.fromkeys(found))
    found.sort(key=lambda p: (not p.is_dir(), len(p.name)))      # prefer folders, then the shortest name
    if len(found) > 1:
        print(f'  several matches for {name}: {[p.name for p in found]}, using {found[0].name}')
    return found[0] if found else None


def ensure(ctx: Context, name, alts):
    """Return the dataset folder. A zip/tar archive is unpacked once into the project's raw folder."""
    p = find_dataset(ctx, name, alts)
    if p is None:
        raise RuntimeError(f'{name} not found in {ctx.data_dir}. Put it there and re-run.')
    cache = ctx.raw_dir / 'unpacked' / _norm(name)
    if p.is_dir():
        print(f'{name}: using folder {p}')
        if _has_files(p, IMG_EXT | {'.xml'}):
            return p
        archives = sorted(q for q in p.rglob('*') if q.is_file() and q.suffix.lower() in ARCHIVES)
    else:
        archives = [p]
    if not archives:
        return p
    if not (cache / '.done').exists():
        for a in archives:
            print(f'  unpacking {a.name} to {cache}')
            unpack(a, cache)
        (cache / '.done').touch()
    return cache


# ----------------------------------------------------------------------------------------------------------------------
# Indexing: one table (DataFrame) per dataset
# ----------------------------------------------------------------------------------------------------------------------
def _split_from_path(p):
    """'train', 'val' or 'test' read from a CRACK500 file path (None if the path does not say)."""
    s = '/' + str(p).lower().replace('\\', '/')
    for key in ('train', 'val', 'test'):
        if f'/{key}' in s or f'{key}crop' in s or f'_{key}' in s:
            return key
    return None


def _is_mask_path(p):
    """True if the path looks like a mask (a mask/gt/label/annot folder, or a *_mask file name)."""
    parts = [x.lower() for x in p.parts[-4:-1]]
    return (any(k in part for part in parts for k in ('mask', 'gt', 'label', 'annot'))
            or p.stem.lower().endswith(('_mask', '-mask')))


def index_crack500(root, seed=42):
    """Pair every CRACK500 image with its mask by file name (the cropped 3,368-image release is used if present)."""
    root = Path(root)
    files = [p for p in root.rglob('*') if is_image(p)]
    crop = [p for p in files if any(k in str(p).lower() for k in ('traincrop', 'valcrop', 'testcrop'))]
    if crop:
        files = crop
    same_dir = {}
    for p in files:
        same_dir.setdefault((p.parent, p.stem), []).append(p)

    def split_of(p):
        return _split_from_path(p.relative_to(root))

    def stem_key(p):
        return p.stem.lower().replace('_mask', '').replace('-mask', '')

    # a .png next to a .jpg with the same name is the mask of that image
    masks, images = {}, []
    for p in files:
        twin_jpg = any(q.suffix.lower() in ('.jpg', '.jpeg') for q in same_dir.get((p.parent, p.stem), []) if q != p)
        if _is_mask_path(p) or (p.suffix.lower() == '.png' and twin_jpg):
            masks.setdefault((split_of(p), stem_key(p)), []).append(p)
        else:
            images.append(p)
    rows = []
    for p in images:
        cand = masks.get((split_of(p), stem_key(p))) or masks.get((None, stem_key(p)), [])
        if cand:
            cand = sorted(cand, key=lambda m: (m.parent != p.parent, len(str(m))))
            rows.append(dict(image=str(p), mask=str(cand[0]), split=split_of(p), source='CRACK500'))
    df = pd.DataFrame(rows, columns=['image', 'mask', 'split', 'source'])
    # fallback for a copy of CRACK500 without split folders: random 50/10/40 split
    if len(df) and df['split'].isna().any():
        rng = np.random.default_rng(seed)
        idx, n = rng.permutation(len(df)), len(df)
        sp = np.array(['train'] * n, dtype=object)
        sp[idx[int(.5 * n):int(.6 * n)]] = 'val'
        sp[idx[int(.6 * n):]] = 'test'
        df['split'] = sp
        print(f'  CRACK500 paths carry no split names: random 50/10/40 split (seed {seed}).')
    return df


def parse_codebrim(root):
    """Read the CODEBRIM XML annotations: the bounding boxes of every image and their project classes."""
    root = Path(root)
    images = {p.name: p for p in root.rglob('*') if p.suffix.lower() in IMG_EXT}
    by_stem = {}
    for k in images:
        by_stem.setdefault(Path(k).stem, k)
    rows = []
    for xp in sorted(root.rglob('*.xml')):
        try:
            tree = ET.parse(xp).getroot()
        except ET.ParseError:
            continue
        fn = (tree.findtext('filename') or xp.stem + '.jpg').strip()
        if fn not in images:
            fn = by_stem.get(Path(fn).stem)
            if fn is None:
                continue
        boxes = []
        for o in tree.iter('object'):
            bb = o.find('bndbox')
            if bb is None:
                continue
            box = [int(float(bb.findtext(k))) for k in ['xmin', 'ymin', 'xmax', 'ymax']]
            # each box has one flag per defect type (a box can carry several defects)
            flags = o.find('Defect')
            labels = ([c.tag for c in flags if (c.text or '0').strip() in ('1', '1.0')] if flags is not None
                      else [o.findtext('name', '')])
            mapped = [CODEBRIM_MAP.get(l.lower().replace(' ', '').replace('_', '')) for l in labels]
            targets = sorted({m for m in mapped if isinstance(m, int)})
            excluded = any(m == 'excluded' for m in mapped)
            if targets or excluded:
                boxes.append(dict(box=box, targets=targets, excluded_only=not targets))
        cls = sorted({t for b in boxes for t in b['targets']})
        rows.append(dict(image=str(images[fn]), boxes=boxes, classes=cls, source='CODEBRIM'))
    return pd.DataFrame(rows, columns=['image', 'boxes', 'classes', 'source'])


def stratified_split(df, fracs, seed):
    """Split CODEBRIM by image, keeping every label combination (e.g. 'crack + spalling') in train, val and test."""
    rng = np.random.default_rng(seed)
    split = pd.Series('train', index=df.index, dtype=object)
    key = df['classes'].apply(lambda c: '-'.join(map(str, c)) or 'none')
    for _, idx in df.groupby(key).groups.items():
        idx = rng.permutation(np.array(idx))
        n = len(idx)
        n_val = max(1, round(fracs[1] * n)) if n >= 3 else 0
        n_test = max(1, round(fracs[2] * n)) if n >= 3 else 0
        split[idx[:n_val]] = 'val'
        split[idx[n_val:n_val + n_test]] = 'test'
    return split


def index_sdnet(root):
    """SDNET2018 patches. The parent folder is two letters: C/U = cracked/uncracked, then D deck, P pavement, W wall."""
    rows = []
    for p in Path(root).rglob('*'):
        par = p.parent.name
        if p.suffix.lower() in IMG_EXT and len(par) == 2 and par[:1].upper() in 'CU' and '__MACOSX' not in str(p):
            rows.append(dict(image=str(p), cracked=int(par[0].upper() == 'C'), surface=par[1].upper()))
    return pd.DataFrame(rows, columns=['image', 'cracked', 'surface'])


def index_wall(root):
    """Wall Crack Image Dataset: one row per photo; ``negative`` = 1 for photos in a no-crack folder."""
    rows = []
    for p in sorted(Path(root).rglob('*')):
        if is_image(p):
            folders = [q.lower() for q in p.relative_to(root).parts[:-1]]
            rows.append(dict(image=str(p), negative=int(any(q.startswith(NEG_WORDS) for q in folders)),
                             folder='/'.join(folders)))
    return pd.DataFrame(rows, columns=['image', 'negative', 'folder'])


def split_wall_and_sdnet(wall_df, sd_df, cfg):
    """Wall photos: random hold-out. SDNET2018: whole source photographs (groups) are held out.

    One random generator is used for both, wall first and SDNET second. The order matters: changing it would
    give a different test split than the one reported.
    """
    rng = np.random.default_rng(cfg['seed'])
    wall_df = wall_df.copy()
    sd_df = sd_df.copy()
    wall_df['split'] = np.where(rng.random(len(wall_df)) < cfg['wall_test_frac'], 'test', 'train')
    # the group of a patch is its surface + the name of the photograph it was cut from
    sd_df['group'] = sd_df.surface + '_' + sd_df.image.map(lambda p: Path(p).stem.split('-')[0])
    groups = np.array(sorted(sd_df.group.unique()))
    rng.shuffle(groups)
    test_groups = set(groups[:max(1, int(len(groups) * cfg['sdnet_test_frac']))])
    sd_df['split'] = np.where(sd_df.group.isin(test_groups), 'test', 'train')
    return wall_df, sd_df


def check_no_leakage(sd_df):
    """Fail loudly if any SDNET2018 photograph has patches in both training and test."""
    per_group = sd_df.groupby('group')['split'].nunique()
    leaked = per_group[per_group > 1]
    assert leaked.empty, f'SDNET2018 groups in both splits: {list(leaked.index)[:5]}'
    return True
