"""
leaf_lib.py  --  Leaf study: atomic lesion reading versus holistic DR grading
(follow-up to DR6 in the Motion Canonical programme).

This file holds everything that builds the image set and the mask-derived truth.
It reuses dr6_lib for image normalisation, hashing and JSON writing, so every
image is prepared exactly as in DR6 (crop to field of view, pad square, Lanczos
to 1024 x 1024, JPEG q95 4:4:4, no metadata).

Design locks (change only with a logged amendment):
  * Images: every IDRiD segmentation image (training and testing), plus up to
    DDR_PER_GRADE DDR lesion-segmentation images per ICDR grade, fixed seed.
  * Mask-derived truth for four lesion types: microaneurysms (ma), haemorrhages
    (he), hard exudates (ex), soft exudates / cotton wool spots (se).
    A missing mask file means the lesion is absent (IDRiD convention).
  * Location truth: which quadrants of the field of view (about its centre) hold each lesion.
  * Tile ladder (IDRiD only): for each image and lesion type, one lesion chosen at random is
    shown in nested native-resolution crops of TILE_SIZES pixels, with the lesion at a random
    position inside each crop; one lesion-free location gives the matching negative crops.
    Every crop is resized to TILE_SENT pixels.  This measures the smallest tile at which a
    lesion can still be recognised, and separates a resolution limit from a perception limit.
  * Truth never goes into the registries; it lives in _KEY_DO_NOT_SHIP.

Added in 0.3.0 (after independent review 1, 20 Dec 2026; nothing was registered before this):
  * Centred tile ladder (tiles_v2): the chosen lesion sits at the exact centre of every crop, the
    matched lesion-free location likewise, and only complete ladders (all four sizes, positive and
    negative) are kept.  Both tile questions ask about the centre.  Replaces the 0.2 ladder, which
    is kept on Drive but not used.
  * Label-implied tier: grade 0 and grade 1 images from five public sources.  Their leaves follow from
    the dataset grade (grade 0: no finding; grade 1: microaneurysms only), so no reader is needed.

Changed in 0.3.1 (after independent review 2, 20 Dec 2026; still nothing registered):
  * Centred tiles, set "v3": a lesion qualifies only if every one of its pixels lies inside the smallest
    crop centred on the anchor, with the margin (0.3.0 tested the bounding box size alone, so a lesion
    with an off-centre anchor could be clipped).  The v2 tiles are kept on Drive but not used.
  * Contrast columns are named native_* (they are measured on native pixels, once per ladder).
  * audit_sets(): duplicate prepared images across tiers and pilot sets, and DR6 overlap by subset.
  * Label tier: a DR6 image taken from the reserve is checked against the patients already used.
    (This did not change the set built on 20 Dec 2026: the only source with patient identifiers drew none from DR6.)
"""
from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path

import dr6_lib as L

LIB_VERSION = "leaf-lib-0.3.1"
SEED = 20261219
DDR_PER_GRADE = 24
LESIONS = ["ma", "he", "ex", "se"]
QUADS = ["ul", "ur", "ll", "lr"]            # upper left, upper right, lower left, lower right of the field of view
TILE_SIZES = [1024, 512, 256, 128]          # native pixels; nested crops around the same anchor (IDRiD only)
TILE_SENT = 512                             # every tile is sent at 512 x 512 so all sizes cost the model the same
TILE_MARGIN = 8                             # a positive tile keeps the whole lesion at least this far from its edge
TILE_MIN_FOV = 0.70                         # share of a tile that must lie inside the field of view
TILE_NEG_TRIES = 300

ROOT = L.MYDRIVE / "retina_image_ai" / "leaf"
KEY_DIR = ROOT / "_KEY_DO_NOT_SHIP"
SETS = ROOT / "sets"
REVIEW = ROOT / "review"
PREREG = ROOT / "prereg"

_IDRID_FOLDER = {"ma": "microaneurysm", "he": "haemorrhage", "ex": "hard exudate", "se": "soft exudate"}
_DDR_FOLDER = {"ma": "MA", "he": "HE", "ex": "EX", "se": "SE"}
_IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def lib_sha() -> str:
    return L.sha256_file(Path(__file__))


def _eta(t0: float, done: int, total: int) -> str:
    el = time.time() - t0
    left = el / max(done, 1) * (total - done)
    return f"{done}/{total}, elapsed {el / 60:.1f} min, about {left / 60:.1f} min left"


# ---------------------------------------------------------------------------
# Locating the lesion-annotated subsets on Drive
# ---------------------------------------------------------------------------
def find_idrid_seg(root: Path | None = None) -> Path:
    """Folder that holds '1. Original Images' and '2. All Segmentation Groundtruths'."""
    root = Path(root or L.SOURCES["idrid"]["root"])
    hits = sorted(p.parent for p in root.rglob("2. All Segmentation Groundtruths")
                  if (p.parent / "1. Original Images").exists())
    hits = sorted(hits, key=lambda h: (".cache" in h.parts,
                  -sum(1 for q in (h / "1. Original Images").rglob("*") if q.suffix.lower() in _IMG_EXT), str(h)))
    if not hits or not any((hits[0] / "1. Original Images").rglob("*.*")):
        raise FileNotFoundError(f"no IDRiD segmentation set with images under {root}")
    return hits[0]


def list_idrid(seg: Path | None = None):
    import pandas as pd
    seg = Path(seg or find_idrid_seg())
    rows = []
    for split, sub in [("train", "a. Training Set"), ("test", "b. Testing Set")]:
        img_dir = seg / "1. Original Images" / sub
        gt_dir = seg / "2. All Segmentation Groundtruths" / sub
        if not img_dir.exists():
            continue
        les_dirs = {}
        for d in gt_dir.iterdir() if gt_dir.exists() else []:
            for k, word in _IDRID_FOLDER.items():
                if d.is_dir() and word in d.name.lower():
                    les_dirs[k] = {p.stem.lower(): p for p in d.iterdir() if p.suffix.lower() in _IMG_EXT}
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in _IMG_EXT:
                continue
            row = {"dataset": "idrid", "split": split, "stem": f"seg_{split}_{p.stem}", "source_file": str(p)}
            for k in LESIONS:
                # mask files are named <image stem>_<MA|HE|EX|SE>.tif
                m = [v for s, v in les_dirs.get(k, {}).items() if s.startswith(p.stem.lower() + "_")]
                row[f"mask_{k}"] = str(m[0]) if m else ""
            rows.append(row)
    if not rows:
        raise FileNotFoundError(f"no IDRiD segmentation images under {seg}")
    return pd.DataFrame(rows)


def find_ddr_seg(root: Path | None = None) -> Path:
    root = Path(root or L.SOURCES["ddr"]["root"])
    hits = sorted(p for p in root.rglob("lesion_segmentation")
                  if (p / "images").exists() and (p / "annotations").exists())
    # a download cache can hold an empty copy of the folder tree: keep the copy with image files
    def _n(p):
        return sum(1 for q in (p / "images").rglob("*") if q.suffix.lower() in _IMG_EXT)
    hits = [(h, _n(h)) for h in hits]
    hits = sorted((h for h in hits if h[1] > 0), key=lambda t: (".cache" in t[0].parts, -t[1], str(t[0])))
    if not hits:
        raise FileNotFoundError(f"no DDR lesion_segmentation folder with images under {root}")
    return hits[0][0]


def list_ddr(seg: Path | None = None):
    import pandas as pd
    seg = Path(seg or find_ddr_seg())
    rows = []
    for img_dir in sorted(p for p in (seg / "images").iterdir() if p.is_dir()):
        split = img_dir.name
        # the annotation folder for the test split is spelled 'tet' in some copies
        cands = [seg / "annotations" / split] + ([seg / "annotations" / "tet"] if split == "test" else [])
        ann = next((c for c in cands if c.exists()), None)
        masks = {}
        for k, name in _DDR_FOLDER.items():
            d = ann / name if ann else None
            masks[k] = {p.stem: p for p in d.iterdir() if p.suffix.lower() in _IMG_EXT} if d and d.exists() else {}
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in _IMG_EXT:
                continue
            row = {"dataset": "ddr", "split": split, "stem": f"seg_{p.stem}", "name": p.name, "source_file": str(p)}
            for k in LESIONS:
                row[f"mask_{k}"] = str(masks[k][p.stem]) if p.stem in masks[k] else ""
            rows.append(row)
    if not rows:
        raise FileNotFoundError(f"no DDR lesion images under {seg}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reference grades for the lesion-annotated images
# ---------------------------------------------------------------------------
def ddr_grades(df):
    """ICDR grade for DDR lesion images, joined by file name to the DDR grading lists."""
    g, _ = L.load_ddr()
    by_name = {Path(f).name: int(gr) for f, gr in zip(g.source_file, g.grade)}
    out = df.copy()
    out["grade"] = [by_name.get(n, -1) for n in out["name"]]
    return out


def idrid_grades(df, verbose: bool = True):
    """ICDR grade for IDRiD segmentation images.  The segmentation and grading subsets use
    different file names, so images are matched on the sha256 of the original file bytes."""
    g, _ = L.load_idrid()
    t0 = time.time()
    by_sha = {}
    for i, (f, gr) in enumerate(zip(g.source_file, g.grade), 1):
        by_sha[L.sha256_file(Path(f))] = int(gr)
        if verbose and i % 100 == 0:
            print("  hashing IDRiD grading images:", _eta(t0, i, len(g)), flush=True)
    out = df.copy()
    out["grade"] = [by_sha.get(L.sha256_file(Path(f)), -1) for f in out.source_file]
    return out


# ---------------------------------------------------------------------------
# Mask statistics
# ---------------------------------------------------------------------------
def load_mask(path: str | Path):
    """Boolean lesion mask.  IDRiD masks are colour TIFFs (lesion in red); DDR masks are
    single-channel.  Any non-zero pixel is lesion."""
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(path))
    if a.ndim == 3:
        a = a[..., :3].max(axis=-1)
    return a > 0


def mask_stats(mask, bbox, side: int = L.NORM_SIDE) -> dict:
    """present, number of separate lesions (8-connected), area and largest lesion in native
    pixels, the same areas rescaled to the prepared side x side image, and the number of
    image quadrants (about the centre of the field of view) that contain lesion pixels."""
    import numpy as np
    from scipy import ndimage as ndi
    y0, y1, x0, x1 = bbox
    m = mask[y0:y1, x0:x1]
    h, w = m.shape
    area = int(m.sum())
    if area == 0:
        return {"present": 0, "n": 0, "area_px": 0, "largest_px": 0, "area_px_norm": 0.0,
                "largest_px_norm": 0.0, "quadrants": 0, **{f"q_{q}": 0 for q in QUADS}}
    lab, n = ndi.label(m, structure=np.ones((3, 3), int))
    largest = int(np.bincount(lab.ravel())[1:].max())
    scale = (side / max(h, w)) ** 2
    cy, cx = h // 2, w // 2
    qf = {f"q_{q}": int(bool(part.any())) for q, part in
          zip(QUADS, (m[:cy, :cx], m[:cy, cx:], m[cy:, :cx], m[cy:, cx:]))}
    return {"present": 1, "n": int(n), "area_px": area, "largest_px": largest,
            "area_px_norm": round(area * scale, 2), "largest_px_norm": round(largest * scale, 2),
            "quadrants": int(sum(qf.values())), **qf}


def image_truth(row):
    """Prepared JPEG bytes, geometry info, mask-derived truth, the native RGB array and the masks."""
    import numpy as np
    from PIL import Image
    src = Path(row["source_file"])
    jpeg, info = L.normalise_image(src)
    arr = np.asarray(Image.open(src).convert("RGB"))
    bbox = L.fov_bbox(arr)
    truth, masks = {}, {}
    for k in LESIONS:
        mp = row.get(f"mask_{k}", "")
        if mp:
            m = load_mask(mp)
            if m.shape != arr.shape[:2]:
                raise ValueError(f"mask size {m.shape} differs from image size {arr.shape[:2]}: {mp}")
        else:
            m = np.zeros(arr.shape[:2], bool)
        masks[k] = m
        truth[f"{k}_mask_file"] = int(bool(mp))
        truth.update({f"{k}_{a}": v for a, v in mask_stats(m, bbox).items()})
    return jpeg, info, truth, arr, masks


# ---------------------------------------------------------------------------
# Tile ladder
# ---------------------------------------------------------------------------
def tile_jpeg(crop, side: int = TILE_SENT, q: int = L.NORM_JPEG_Q) -> bytes:
    import io
    from PIL import Image
    im = Image.fromarray(crop)
    if im.size != (side, side):
        im = im.resize((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q, subsampling=0, optimize=False)
    return buf.getvalue()


def _integral(a):
    import numpy as np
    ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.int64)
    ii[1:, 1:] = a.astype(np.int64).cumsum(0).cumsum(1)
    return ii


def _box_sum(ii, y0, x0, s):
    return int(ii[y0 + s, x0 + s] - ii[y0, x0 + s] - ii[y0 + s, x0] + ii[y0, x0])


def sample_tiles(arr, masks: dict, rng: random.Random, sizes=None, margin: int = TILE_MARGIN,
                 min_fov: float = TILE_MIN_FOV, tries: int = TILE_NEG_TRIES, fov_thresh: int = 20) -> list[dict]:
    """Nested crops for one image.  For every lesion type: a positive anchor (one lesion chosen
    at random, shown whole at a random position inside each crop size it fits in) when the lesion
    is present, and a negative anchor (a location whose crops hold no pixel of that lesion type).
    Returns one dict per crop, with the crop array under 'crop'."""
    import numpy as np
    from scipy import ndimage as ndi
    sizes = list(sizes or TILE_SIZES)
    H, W = arr.shape[:2]
    fov = arr[..., 0] > fov_thresh
    ii_fov = _integral(fov)
    ii = {k: _integral(masks[k]) for k in LESIONS}
    out = []

    def emit(k, kind, group, s, y0, x0, comp_area):
        px = {j: _box_sum(ii[j], y0, x0, s) for j in LESIONS}
        out.append({"lesion": k, "kind": kind, "group": group, "size": s, "y0": int(y0), "x0": int(x0),
                    "present": int(px[k] > 0), "lesion_px": px[k], "comp_area_px": int(comp_area),
                    "fov_share": round(_box_sum(ii_fov, y0, x0, s) / (s * s), 3),
                    **{f"px_{j}": px[j] for j in LESIONS}, "crop": arr[y0:y0 + s, x0:x0 + s]})

    for k in LESIONS:
        m = masks[k]
        if m.any():                                                   # positive anchor
            lab, n = ndi.label(m, structure=np.ones((3, 3), int))
            idx = rng.randrange(1, n + 1)
            sl = ndi.find_objects(lab)[idx - 1]
            ya, yb, xa, xb = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
            area = int((lab[sl] == idx).sum())
            for s in sizes:
                if s > H or s > W:
                    continue
                ylo, yhi = max(0, yb + margin - s), min(ya - margin, H - s)
                xlo, xhi = max(0, xb + margin - s), min(xa - margin, W - s)
                if ylo > yhi or xlo > xhi:                            # lesion too large for this crop
                    continue
                y0, x0 = rng.randint(ylo, yhi), rng.randint(xlo, xhi)
                if _box_sum(ii_fov, y0, x0, s) / (s * s) < min_fov:
                    continue
                emit(k, "pos", f"{k}_pos", s, y0, x0, area)
        ys, xs = np.nonzero(fov)                                      # negative anchor
        best, best_ok = None, []
        for _ in range(tries if len(ys) else 0):
            j = rng.randrange(len(ys))
            cy, cx = int(ys[j]), int(xs[j])
            ok = []
            for s in sizes:
                if s > H or s > W:
                    continue
                y0, x0 = min(max(cy - s // 2, 0), H - s), min(max(cx - s // 2, 0), W - s)
                if _box_sum(ii[k], y0, x0, s) == 0 and _box_sum(ii_fov, y0, x0, s) / (s * s) >= min_fov:
                    ok.append((s, y0, x0))
            if len(ok) > len(best_ok):
                best, best_ok = (cy, cx), ok
            if len(best_ok) == len([s for s in sizes if s <= H and s <= W]):
                break
        for s, y0, x0 in best_ok:
            emit(k, "neg", f"{k}_neg", s, y0, x0, 0)
    return out


# ---------------------------------------------------------------------------
# Sampling and the build
# ---------------------------------------------------------------------------
def sample_ddr(df, seed: int = SEED, n_per_grade: int = DDR_PER_GRADE):
    """Up to n_per_grade DDR lesion images per ICDR grade 0..4; images with no grade match
    (grade -1) are left out.  Deterministic given seed and the file listing."""
    d = df.sort_values("stem").reset_index(drop=True)
    rng = random.Random(f"{seed}|ddr_leaf")
    picks = []
    for g in [0, 1, 2, 3, 4]:
        pool = d[d.grade == g].index.tolist()
        rng.shuffle(pool)
        picks.extend(pool[:n_per_grade])
    return d.loc[sorted(picks)].reset_index(drop=True)


def build_set(force: bool = False, verbose: bool = True) -> dict:
    """Build sets/images, sets/registry.csv (no truth), the key, and the reading sheet."""
    import pandas as pd
    reg_path = SETS / "registry.csv"
    if reg_path.exists() and not force:
        raise RuntimeError(f"{reg_path} already exists; the set is built once (pass force=True only before registration)")
    for d in (SETS / "images", SETS / "tiles", KEY_DIR, REVIEW, PREREG):
        d.mkdir(parents=True, exist_ok=True)

    idr = idrid_grades(list_idrid(), verbose)
    ddr_all = ddr_grades(list_ddr())
    ddr = sample_ddr(ddr_all)
    if verbose:
        print("IDRiD segmentation images:", len(idr), "| by grade:", idr.grade.value_counts().sort_index().to_dict())
        print("DDR lesion images available:", len(ddr_all), "| by grade:", ddr_all.grade.value_counts().sort_index().to_dict())
        print("DDR sampled:", len(ddr), "| by grade:", ddr.grade.value_counts().sort_index().to_dict())
    todo = pd.concat([idr, ddr], ignore_index=True).sort_values(["dataset", "stem"]).reset_index(drop=True)

    rng = random.Random(f"{SEED}|ids")
    rng_tid = random.Random(f"{SEED}|tile_ids")
    reg, key, treg, tkey = [], [], [], []
    t0 = time.time()
    for i, row in todo.iterrows():
        jpeg, info, truth, arr, masks = image_truth(row)
        iid = L.new_image_id(rng)
        if row["dataset"] == "idrid":
            for t in sample_tiles(arr, masks, random.Random(f"{SEED}|tiles|{row['stem']}")):
                tid = L.new_image_id(rng_tid)
                tj = tile_jpeg(t.pop("crop"))
                (SETS / "tiles" / f"{tid}.jpg").write_bytes(tj)
                treg.append({"tile_id": tid, "tile_sha": hashlib.sha256(tj).hexdigest()})
                tkey.append({"tile_id": tid, "image_id": iid, **t})
        (SETS / "images" / f"{iid}.jpg").write_bytes(jpeg)
        sha = hashlib.sha256(jpeg).hexdigest()
        reg.append({"image_id": iid, "dataset": row["dataset"], "image_sha": sha})
        key.append({"image_id": iid, "dataset": row["dataset"], "split": row["split"], "stem": row["stem"],
                    "source_file": str(row["source_file"]).replace(str(L.MYDRIVE) + "/", ""),
                    "grade": int(row["grade"]), **info, **truth})
        if verbose and (i + 1) % 20 == 0:
            print("  preparing images:", _eta(t0, i + 1, len(todo)), flush=True)
    reg, key = pd.DataFrame(reg), pd.DataFrame(key)
    treg = pd.DataFrame(treg, columns=["tile_id", "tile_sha"])
    tkey = pd.DataFrame(tkey)

    # overlap with DR6: identical prepared bytes mean the same photograph
    dr6_reg = L.SETS / "registry.csv"
    if dr6_reg.exists():
        dr6_sha = set(pd.read_csv(dr6_reg, dtype=str).image_sha)
        key["in_dr6"] = reg.image_sha.isin(dr6_sha).astype(int).values
    else:
        key["in_dr6"] = -1

    order = reg.sample(frac=1, random_state=SEED).reset_index(drop=True)      # registry order carries no information
    order.to_csv(reg_path, index=False)
    key.to_csv(KEY_DIR / "key_leaf.csv", index=False)
    treg.sample(frac=1, random_state=SEED + 2).reset_index(drop=True).to_csv(SETS / "tiles_registry.csv", index=False)
    tkey.to_csv(KEY_DIR / "key_tiles.csv", index=False)

    # blind reading sheet for the leaves that have no masks (IDRiD only), in random order
    sheet = order[order.dataset == "idrid"][["image_id"]].sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
    for c in ("gradable", "new_vessels", "irma", "venous_beading", "notes"):
        sheet[c] = ""
    sheet.to_csv(REVIEW / "leaf_read_sheet.csv", index=False)

    man = {"lib_version": LIB_VERSION, "lib_sha256": lib_sha(), "dr6_lib_version": L.LIB_VERSION,
           "dr6_lib_sha256": L.lib_sha(), "seed": SEED, "utc": L.utc_now(),
           "n_images": int(len(reg)), "by_dataset": reg.dataset.value_counts().to_dict(),
           "registry_sha256": L.sha256_file(reg_path), "key_sha256": L.sha256_file(KEY_DIR / "key_leaf.csv"),
           "read_sheet_sha256": L.sha256_file(REVIEW / "leaf_read_sheet.csv"),
           "ddr_per_grade": DDR_PER_GRADE, "in_dr6": int((key.in_dr6 == 1).sum()),
           "n_tiles": int(len(treg)), "tile_sizes": TILE_SIZES, "tile_sent": TILE_SENT,
           "tiles_registry_sha256": L.sha256_file(SETS / "tiles_registry.csv"),
           "tiles_key_sha256": L.sha256_file(KEY_DIR / "key_tiles.csv")}
    L.write_json(SETS / "set_manifest.json", man)
    return {"manifest": man, "key": key, "registry": order, "tiles_key": tkey}


def describe_tiles(tkey) -> str:
    """Counts only: crops per lesion type, size and kind, and how large the chosen lesions are."""
    if not len(tkey):
        return "no tiles"
    lines = [f"tiles: {len(tkey)} crops from {tkey.image_id.nunique()} images"]
    tab = tkey.groupby(["lesion", "kind", "size"]).size().unstack("size").fillna(0).astype(int)
    lines.append(tab.to_string())
    pos = tkey[tkey.kind == "pos"].drop_duplicates(["image_id", "lesion"])
    for k, d in pos.groupby("lesion"):
        a = d.comp_area_px
        lines.append(f"  {k}: chosen lesion area in native pixels median {int(a.median())}, range {int(a.min())} to {int(a.max())}")
    return "\n".join(lines)


def describe_truth(key) -> str:
    """Counts only: how many images have each lesion, and the spread of lesion counts."""
    lines = []
    for ds, d in key.groupby("dataset"):
        lines.append(f"{ds}: {len(d)} images; grades {d.grade.value_counts().sort_index().to_dict()}")
        for k in LESIONS:
            pres = d[f"{k}_present"]
            n = d.loc[pres == 1, f"{k}_n"]
            med = int(n.median()) if len(n) else 0
            lines.append(f"  {k}: present in {int(pres.sum())} of {len(d)} (mask file for {int(d[f'{k}_mask_file'].sum())});"
                         f" lesions per positive image median {med}, range {int(n.min()) if len(n) else 0} to {int(n.max()) if len(n) else 0}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 0.3.0: centred tile ladder (complete ladders only)
# ---------------------------------------------------------------------------
TILE_CENTRE_DIV = 8                         # the "centre" of a crop is its middle 1/8 by 1/8 box
TILE_FIT = min(TILE_SIZES) - 2 * TILE_MARGIN   # a target lesion must fit inside the smallest crop with a margin
TILE_REACH = min(TILE_SIZES) // 2 - TILE_MARGIN   # every lesion pixel must lie within this many pixels of the anchor, in both directions
TILE_SET = "v3"                                # the tile set in use (v2 was cut before the containment rule)


def _ring_stats(arr, patch, lesion_any, fov, cy, cx, half=192):
    """Mean R, G, B of a patch and of the ring around it, on native pixels.  The ring is the band
    between 2 px and 2 px + max(4, patch radius) from the patch, leaving out annotated lesions of
    every type and pixels outside the field of view."""
    import numpy as np
    from scipy import ndimage as ndi
    H, W = arr.shape[:2]
    y0, y1, x0, x1 = max(cy - half, 0), min(cy + half, H), max(cx - half, 0), min(cx + half, W)
    p = patch[y0:y1, x0:x1]
    r = max(4, int(round((p.sum() / 3.14159) ** 0.5)))
    inner = ndi.binary_dilation(p, iterations=2)
    ring = ndi.binary_dilation(p, iterations=2 + r) & ~inner & ~lesion_any[y0:y1, x0:x1] & fov[y0:y1, x0:x1]
    a = arr[y0:y1, x0:x1].astype(float)
    out = {"native_patch_n": int(p.sum()), "native_ring_n": int(ring.sum())}
    for i, c in enumerate("rgb"):
        out[f"native_patch_{c}"] = round(float(a[..., i][p].mean()), 2) if p.any() else -1.0
        out[f"native_ring_{c}"] = round(float(a[..., i][ring].mean()), 2) if ring.any() else -1.0
    return out


def sample_tiles_centred(arr, masks: dict, rng: random.Random, sizes=None, min_fov: float = TILE_MIN_FOV,
                         tries: int = TILE_NEG_TRIES, fov_thresh: int = 20) -> list[dict]:
    """Centred, complete ladders for one image.  For each lesion type present:
      positive: one lesion chosen at random among those that lie wholly inside the smallest crop centred on
        the anchor (every lesion pixel within TILE_REACH px of the anchor) and whose anchor allows every
        crop size to lie inside the image with enough field of view.  The anchor is the lesion pixel nearest the lesion's centroid; every crop is centred on it.
      negative: one random location with the same crop requirements whose central box at the largest crop
        size holds no annotated lesion of any type.
    A ladder is kept only if both the positive and the negative exist at all sizes (8 crops).
    Returns one dict per crop, with the crop array under 'crop'."""
    import numpy as np
    from scipy import ndimage as ndi
    sizes = sorted(sizes or TILE_SIZES, reverse=True)
    H, W = arr.shape[:2]
    fov = arr[..., 0] > fov_thresh
    ii_fov = _integral(fov)
    ii = {k: _integral(masks[k]) for k in LESIONS}
    lesion_any = np.zeros((H, W), bool)
    for k in LESIONS:
        lesion_any |= masks[k]
    big = sizes[0]
    cbig = big // TILE_CENTRE_DIV

    def box(cy, cx, s):
        return cy - s // 2, cx - s // 2

    def eligible(cy, cx):
        y0, x0 = box(cy, cx, big)
        if y0 < 0 or x0 < 0 or y0 + big > H or x0 + big > W:
            return False
        return all(_box_sum(ii_fov, *box(cy, cx, s), s) / (s * s) >= min_fov for s in sizes)

    def rows(k, kind, cy, cx, comp_area, comp_h, comp_w, stats, n_comp, n_elig):
        out = []
        for s in sizes:
            y0, x0 = box(cy, cx, s)
            c = s // TILE_CENTRE_DIV
            cy0, cx0 = box(cy, cx, c)
            px = {j: _box_sum(ii[j], y0, x0, s) for j in LESIONS}
            cpx = {j: _box_sum(ii[j], cy0, cx0, c) for j in LESIONS}
            out.append({"lesion": k, "kind": kind, "size": s, "y0": int(y0), "x0": int(x0), "cy": int(cy), "cx": int(cx),
                        "present": int(cpx[k] > 0), "comp_area_px": int(comp_area), "comp_h": int(comp_h), "comp_w": int(comp_w),
                        "eq_diam_sent": round(2 * (comp_area / 3.14159) ** 0.5 * TILE_SENT / s, 2),
                        "fov_share": round(_box_sum(ii_fov, y0, x0, s) / (s * s), 3),
                        "n_components": int(n_comp), "n_eligible": int(n_elig),
                        **{f"px_{j}": px[j] for j in LESIONS}, **{f"cpx_{j}": cpx[j] for j in LESIONS}, **stats,
                        "crop": arr[y0:y0 + s, x0:x0 + s]})
        return out

    result = []
    ys, xs = np.nonzero(fov)
    for k in LESIONS:
        m = masks[k]
        if not m.any():
            continue
        lab, n = ndi.label(m, structure=np.ones((3, 3), int))
        objs = ndi.find_objects(lab)
        cands = []
        for idx in range(1, n + 1):
            sl = objs[idx - 1]
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if h > TILE_FIT or w > TILE_FIT:
                continue
            comp = lab[sl] == idx
            yy, xx = np.nonzero(comp)
            j = int(np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2))
            cy, cx = sl[0].start + int(yy[j]), sl[1].start + int(xx[j])
            reach = max(int(yy[j] - yy.min()), int(yy.max() - yy[j]), int(xx[j] - xx.min()), int(xx.max() - xx[j]))
            if reach > TILE_REACH:                       # part of the lesion would fall outside the smallest crop
                continue
            if eligible(cy, cx):
                cands.append((idx, cy, cx, int(comp.sum()), h, w))
        if not cands:
            continue
        idx, cy, cx, area, h, w = cands[rng.randrange(len(cands))]
        pos_stats = _ring_stats(arr, lab == idx, lesion_any, fov, cy, cx)
        neg = None
        for _ in range(tries if len(ys) else 0):
            j = rng.randrange(len(ys))
            ny, nx = int(ys[j]), int(xs[j])
            if not eligible(ny, nx):
                continue
            by, bx = box(ny, nx, cbig)
            if any(_box_sum(ii[t], by, bx, cbig) for t in LESIONS):
                continue
            neg = (ny, nx)
            break
        if neg is None:
            continue
        ny, nx = neg
        r = (area / 3.14159) ** 0.5
        Y, X = np.ogrid[:H, :W]
        disc = (Y - ny) ** 2 + (X - nx) ** 2 <= max(r, 1.0) ** 2
        neg_stats = _ring_stats(arr, disc, lesion_any, fov, ny, nx)
        result += rows(k, "pos", cy, cx, area, h, w, pos_stats, n, len(cands))
        result += rows(k, "neg", ny, nx, area, h, w, neg_stats, n, len(cands))
    return result


def build_tiles(force: bool = False, verbose: bool = True) -> dict:
    """Cut the centred ladders for the IDRiD study images already in the set (image ids unchanged).
    Writes sets/tiles_v2/, sets/tiles_registry_v2.csv (tile id, hash and which lesion the crop asks
    about; no truth) and the key."""
    import numpy as np
    import pandas as pd
    from PIL import Image
    reg_path = SETS / f"tiles_registry_{TILE_SET}.csv"
    if reg_path.exists() and not force:
        raise RuntimeError(f"{reg_path} already exists; the tiles are cut once (pass force=True only before registration)")
    (SETS / f"tiles_{TILE_SET}").mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(KEY_DIR / "key_leaf.csv", dtype={"image_id": str})
    key = key[key.dataset == "idrid"].sort_values("stem").reset_index(drop=True)
    files = list_idrid().set_index("stem")
    rng_tid = random.Random(f"{SEED}|tile_ids_{TILE_SET}")
    treg, tkey, t0 = [], [], time.time()
    for i, row in key.iterrows():
        f = files.loc[row["stem"]]
        arr = np.asarray(Image.open(f["source_file"]).convert("RGB"))
        masks = {k: (load_mask(f[f"mask_{k}"]) if f[f"mask_{k}"] else np.zeros(arr.shape[:2], bool)) for k in LESIONS}
        for t in sample_tiles_centred(arr, masks, random.Random(f"{SEED}|tiles_{TILE_SET}|{row['stem']}")):
            tid = "d" + L.new_image_id(rng_tid)
            tj = tile_jpeg(t.pop("crop"))
            (SETS / f"tiles_{TILE_SET}" / f"{tid}.jpg").write_bytes(tj)
            treg.append({"tile_id": tid, "tile_sha": hashlib.sha256(tj).hexdigest(), "lesion": t["lesion"]})
            tkey.append({"tile_id": tid, "image_id": row["image_id"], "ladder": f"{row['image_id']}_{t['lesion']}", **t})
        if verbose and (i + 1) % 10 == 0:
            print("  cutting tiles:", _eta(t0, i + 1, len(key)), flush=True)
    treg, tkey = pd.DataFrame(treg), pd.DataFrame(tkey)
    assert len(tkey) % (2 * len(TILE_SIZES)) == 0 and (tkey.groupby("ladder").size() == 2 * len(TILE_SIZES)).all()
    assert (tkey[tkey.kind == "pos"].present == 1).all() and (tkey[tkey.kind == "neg"].present == 0).all()
    treg.sample(frac=1, random_state=SEED + 3).reset_index(drop=True).to_csv(reg_path, index=False)
    tkey.to_csv(KEY_DIR / f"key_tiles_{TILE_SET}.csv", index=False)
    man = {"lib_version": LIB_VERSION, "lib_sha256": lib_sha(), "utc": L.utc_now(), "n_tiles": int(len(treg)),
           "n_ladders": int(tkey.ladder.nunique()), "n_images": int(tkey.image_id.nunique()),
           "ladders_by_lesion": tkey.drop_duplicates("ladder").lesion.value_counts().to_dict(),
           "tile_sizes": TILE_SIZES, "tile_sent": TILE_SENT, "tile_fit": TILE_FIT, "centre_div": TILE_CENTRE_DIV,
           "tile_set": TILE_SET, "tile_reach": TILE_REACH,
           "tiles_registry_sha256": L.sha256_file(reg_path), "tiles_key_sha256": L.sha256_file(KEY_DIR / f"key_tiles_{TILE_SET}.csv")}
    L.write_json(SETS / f"tiles_{TILE_SET}_manifest.json", man)
    return {"manifest": man, "tiles_key": tkey}


def describe_centred_tiles(tkey) -> str:
    """Counts only: ladders per lesion type and how large the chosen lesions are."""
    lad = tkey[(tkey.kind == "pos") & (tkey["size"] == min(TILE_SIZES))]
    lines = [f"centred tiles: {len(tkey)} crops in {tkey.ladder.nunique()} complete ladders from {tkey.image_id.nunique()} images"]
    for k, d in lad.groupby("lesion"):
        a = d.comp_area_px
        lines.append(f"  {k}: {len(d)} ladders; lesions that qualified per image median {int(d.n_eligible.median())} of {int(d.n_components.median())};"
                     f" chosen lesion area in native pixels median {int(a.median())}, range {int(a.min())} to {int(a.max())}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 0.3.0: label-implied tier (grade 0 and grade 1 images from five public sources)
# ---------------------------------------------------------------------------
LABEL_SEED = 20261220
LABEL_SOURCES = ["aptos", "idrid", "ddr", "sustech", "eyepacs"]      # BRSET is never sent to an outside model
LABEL_N = {0: 20, 1: 10}                                             # images per source and grade
LABEL_PARTS = SETS / "label_parts"


def _known_shas() -> dict:
    """Prepared-image hashes already used: this study, the end-to-end test set, and DR6."""
    import pandas as pd
    out = {"study": set(), "e2e": set(), "dr6": set()}
    for name, p in (("study", SETS / "registry.csv"), ("e2e", ROOT / "e2e" / "registry.csv"), ("dr6", L.SETS / "registry.csv")):
        if p.exists():
            out[name] = set(pd.read_csv(p, dtype=str).image_sha)
    return out


def build_label_source(ds: str, verbose: bool = True) -> str:
    """Draw LABEL_N images per grade from one source and prepare them exactly like study images.
    Images already in this study or in the end-to-end set are skipped.  Images used in DR6 are taken
    only when the pool has no others left, and are flagged.  One image per patient where patients are
    known.  Resumable: a finished source is not redone."""
    import pandas as pd
    LABEL_PARTS.mkdir(parents=True, exist_ok=True)
    part = LABEL_PARTS / f"{ds}.csv"
    if part.exists():
        return f"{ds}: kept existing ({len(pd.read_csv(part))} images)"
    assert ds in LABEL_SOURCES and ds not in L.RESTRICTED
    df, fetch = L.LOADERS[ds]()
    skip_stems, notes = set(), {}
    if ds == "aptos":
        try:
            skip_stems = L.paper1_aptos_stems()
        except Exception as e:                       # the earlier paper's key is not needed to build; record that it was not applied
            notes["aptos_paper1_exclusion"] = f"not applied: {type(e).__name__}"
    if ds == "ddr" and (KEY_DIR / "key_leaf.csv").exists():
        k = pd.read_csv(KEY_DIR / "key_leaf.csv", usecols=["dataset", "stem"])
        skip_stems = {s[4:] for s in k[k.dataset == "ddr"].stem}
    known = _known_shas()
    d = df[~df.stem.isin(skip_stems)].sort_values("stem").reset_index(drop=True)
    used_patients, rows, t0 = set(), [], time.time()
    (SETS / "images_label").mkdir(parents=True, exist_ok=True)
    for g, n in LABEL_N.items():
        pool = d[d.grade == g].index.tolist()
        random.Random(f"{LABEL_SEED}|label|{ds}|{g}").shuffle(pool)
        take, reserve, skipped = [], [], 0
        for i in pool:
            if len(take) == n:
                break
            p = d.at[i, "patient"]
            if p and p in used_patients:
                continue
            jpeg, info = L.normalise_image(fetch(d.at[i, "source_file"]))
            sha = hashlib.sha256(jpeg).hexdigest()
            if sha in known["study"] or sha in known["e2e"]:
                skipped += 1
                continue
            rec = (i, jpeg, sha, info)
            if sha in known["dr6"]:
                reserve.append(rec)
                continue
            take.append(rec)
            if p:
                used_patients.add(p)
        for rec in reserve:                              # DR6 images only when the pool has no others left
            if len(take) >= n:
                break
            p = d.at[rec[0], "patient"]
            if p and p in used_patients:
                continue
            take.append(rec)
            if p:
                used_patients.add(p)
        for i, jpeg, sha, info in take:
            tmp = hashlib.sha256(f"{ds}|{d.at[i, 'stem']}".encode()).hexdigest()[:20]
            (SETS / "images_label" / f"tmp_{tmp}.jpg").write_bytes(jpeg)
            rows.append({"dataset": ds, "stem": d.at[i, "stem"], "grade": int(g), "image_sha": sha, "tmp": tmp,
                         "source_file": str(d.at[i, "source_file"]).replace(str(L.MYDRIVE) + "/", ""),
                         "in_dr6": int(sha in known["dr6"]), **info})
        notes[f"grade{g}"] = {"pool": len(pool), "taken": len(take), "from_dr6": sum(r[2] in known["dr6"] for r in take), "skipped_known": skipped}
        if verbose:
            print(f"  {ds} grade {g}: {notes[f'grade{g}']} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.DataFrame(rows).to_csv(part, index=False)
    L.write_json(LABEL_PARTS / f"{ds}.json", notes)
    return f"{ds}: prepared {len(rows)} images"


def finalize_label_tier(force: bool = False) -> dict:
    """Give the prepared label-tier images their study ids and write sets/registry_label.csv (no truth)
    and the key.  Images are stored beside the other study images."""
    import pandas as pd
    reg_path = SETS / "registry_label.csv"
    if reg_path.exists() and not force:
        raise RuntimeError(f"{reg_path} already exists (pass force=True only before registration)")
    missing = [ds for ds in LABEL_SOURCES if not (LABEL_PARTS / f"{ds}.csv").exists()]
    if missing:
        raise RuntimeError(f"sources not prepared yet: {missing}")
    key = pd.concat([pd.read_csv(LABEL_PARTS / f"{ds}.csv", dtype={"stem": str, "tmp": str}) for ds in LABEL_SOURCES], ignore_index=True)
    key = key.sort_values(["dataset", "stem"]).reset_index(drop=True)
    taken = set(pd.read_csv(SETS / "registry.csv", dtype=str).image_id) if (SETS / "registry.csv").exists() else set()
    rng, ids = random.Random(f"{LABEL_SEED}|label_ids"), []
    for _ in range(len(key)):
        iid = L.new_image_id(rng)
        while iid in taken:
            iid = L.new_image_id(rng)
        taken.add(iid)
        ids.append(iid)
    key.insert(0, "image_id", ids)
    for r in key.itertuples():
        (SETS / "images" / f"{r.image_id}.jpg").write_bytes((SETS / "images_label" / f"tmp_{r.tmp}.jpg").read_bytes())
    key["tier"] = "label"
    reg = key[["image_id", "dataset", "image_sha"]].sample(frac=1, random_state=LABEL_SEED).reset_index(drop=True)
    reg.to_csv(reg_path, index=False)
    key.drop(columns=["tmp"]).to_csv(KEY_DIR / "key_label.csv", index=False)
    man = {"lib_version": LIB_VERSION, "lib_sha256": lib_sha(), "utc": L.utc_now(), "seed": LABEL_SEED, "n_images": int(len(reg)),
           "per_source_and_grade": LABEL_N, "by_dataset": reg.dataset.value_counts().to_dict(),
           "in_dr6": int(key.in_dr6.sum()), "notes": {ds: L.read_json(LABEL_PARTS / f"{ds}.json") for ds in LABEL_SOURCES},
           "registry_sha256": L.sha256_file(reg_path), "key_sha256": L.sha256_file(KEY_DIR / "key_label.csv")}
    L.write_json(SETS / "label_manifest.json", man)
    return {"manifest": man, "key": key}


def look_sustech() -> str:
    """Look only: what the SUSTech-SYSU download holds besides the grade labels (file types, folder
    names and the names of files that are not images), to see how its exudate annotations are stored."""
    from collections import Counter
    raw = Path(L.SOURCES["sustech"]["local"])
    if not raw.exists():
        return "SUSTech-SYSU has not been downloaded in this session"
    files = [p for p in raw.rglob("*") if p.is_file()]
    ext = Counter(p.suffix.lower() for p in files)
    dirs = Counter(str(p.parent.relative_to(raw)) for p in files)
    other = sorted(str(p.relative_to(raw)) for p in files if p.suffix.lower() not in _IMG_EXT + (".zip",))
    lines = ["file types: " + ", ".join(f"{k or '(none)'} {v}" for k, v in ext.most_common()),
             "folders (files in each): " + "; ".join(f"{k}: {v}" for k, v in sorted(dirs.items())[:25]),
             f"files that are not images: {len(other)}; first 25: " + "; ".join(other[:25])]
    for p in other[:60]:
        q = raw / p
        if q.suffix.lower() in (".csv", ".txt", ".xml", ".json") and q.stat().st_size < 5_000_000 and "drlabels" not in q.name.lower():
            head = q.read_text(errors="replace").splitlines()[:4]
            lines.append(f"first lines of {p}: " + " | ".join(h[:160] for h in head))
            if len(lines) > 9:
                break
    return "\n".join(lines)


def audit_sets() -> dict:
    """Counts only: duplicate prepared images within and across the study registries and the pilot set, and
    how many images in each subset are also DR6 images."""
    import pandas as pd
    core = pd.read_csv(SETS / "registry.csv", dtype=str).assign(subset=lambda d: "core_" + d.dataset)
    lab = pd.read_csv(SETS / "registry_label.csv", dtype=str).assign(subset=lambda d: "label_" + d.dataset)
    parts = [core, lab]
    if (ROOT / "e2e" / "registry.csv").exists():
        parts.append(pd.read_csv(ROOT / "e2e" / "registry.csv", dtype=str).assign(subset="pilot"))
    allr = pd.concat(parts, ignore_index=True)
    dup = allr[allr.duplicated("image_sha", keep=False)]
    dr6 = set(pd.read_csv(L.SETS / "registry.csv", dtype=str).image_sha) if (L.SETS / "registry.csv").exists() else None
    out = {"images": allr.subset.value_counts().sort_index().to_dict(), "duplicate_prepared_images": int(dup.image_sha.nunique()),
           "duplicate_subsets": sorted(set(dup.subset)), "duplicate_ids": int(allr.image_id.duplicated().sum())}
    out["also_in_dr6"] = None if dr6 is None else allr[allr.image_sha.isin(dr6)].subset.value_counts().sort_index().to_dict()
    return out
