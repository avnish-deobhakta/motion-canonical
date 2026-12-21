"""leaf_read.py: additions made after the set was built (leaf study).

Kept apart from leaf_lib.py so the library hash recorded in sets/set_manifest.json stays valid.
Nothing here changes an image, a tile, the registry or the keys written by the build.

1. match_idrid_grades  ICDR grade for the IDRiD segmentation images, matched to the grading set
                       on the decoded picture (the two sets store the same photographs as
                       different files, so matching on file bytes found only 3 of 81).
2. he_quadrant_counts  number of separate haemorrhages per quadrant of the field of view.
3. write_extra         writes _KEY_DO_NOT_SHIP/key_leaf_extra.csv (truth; do not open by hand).
4. new_read_sheet      review/leaf_read_sheet_v2.csv, the blind reading sheet for the agreed rule.
5. reader              clickable reader for that sheet (Colab); saves to Drive at every click.
"""
from __future__ import annotations

import time
from pathlib import Path

import dr6_lib as L
import leaf_lib as LL

READ_VERSION = "leaf-read-0.1.2"
SIG_SIDE = 64                 # pictures are compared as 64 x 64 thumbnails of the green channel
SIG_BLUR = 4                  # background removed with a Gaussian blur of this many thumbnail pixels
MATCH_MIN_CORR = 0.99         # set after the first run on Drive (19 Dec 2026): the three images already matched
                              # on file bytes scored 1.00 with margins 0.12 to 0.18; 60 of 81 scored above 0.99
MATCH_MIN_MARGIN = 0.05       # best match must beat the runner-up by this much ...
MATCH_DUP_CORR = 0.99         # ... unless the runner-up is a second copy of the same picture with the same grade
HE_4Q_MIN = 20                # ICDR: more than 20 intraretinal haemorrhages in each of four quadrants

EXTRA = LL.KEY_DIR / "key_leaf_extra.csv"
SHEET = LL.REVIEW / "leaf_read_sheet_v2.csv"
FIELDS = {                    # column -> (question shown to the reader, choices)
    "gradable": ("Gradable?", ["yes", "no"]),
    "vb_quadrants": ("Venous beading: quadrants", ["0", "1", "2", "3", "4", "cannot assess"]),
    "irma_quadrants": ("IRMA: quadrants", ["0", "1", "2", "3", "4", "cannot assess"]),
    "new_vessels": ("New vessels (disc or elsewhere)", ["absent", "present", "cannot assess"]),
    "prh_vh": ("Preretinal or vitreous haemorrhage", ["absent", "present", "cannot assess"]),
}


# ---------------------------------------------------------------------------
# 1. IDRiD grades by picture
# ---------------------------------------------------------------------------
def signature(path):
    """Zero-mean, unit-length 64 x 64 thumbnail of the green channel with the smooth background
    removed, so that vessels, disc and lesions decide the match and not the round outline
    that every fundus photograph shares."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi
    im = Image.open(path)
    try:
        im.draft("RGB", (SIG_SIDE * 8, SIG_SIDE * 8))      # fast JPEG decode at reduced size
    except Exception:
        pass
    a = np.asarray(im.convert("RGB").resize((SIG_SIDE, SIG_SIDE), Image.BILINEAR), dtype=float)[..., 1]
    a = a - ndi.gaussian_filter(a, SIG_BLUR)
    a = (a - a.mean()).ravel()
    n = float((a * a).sum()) ** 0.5
    return a / n if n > 0 else a


def match_pictures(seg_files, grade_files, grades, verbose=True):
    """For each segmentation picture: grade of the best-matching grading picture, or -1."""
    import numpy as np
    import pandas as pd
    t0 = time.time()
    G = []
    for i, f in enumerate(grade_files, 1):
        G.append(signature(f))
        if verbose and i % 100 == 0:
            print("  reading IDRiD grading pictures:", LL._eta(t0, i, len(grade_files)), flush=True)
    G = np.stack(G)
    rows = []
    for f in seg_files:
        c = G @ signature(f)
        order = np.argsort(-c)
        best, second = int(order[0]), int(order[1])
        twin = c[second] >= MATCH_DUP_CORR and int(grades[second]) == int(grades[best])
        ok = c[best] >= MATCH_MIN_CORR and ((c[best] - c[second]) >= MATCH_MIN_MARGIN or twin)
        rows.append({"grade_px": int(grades[best]) if ok else -1, "match_corr": round(float(c[best]), 4),
                     "match_margin": round(float(c[best] - c[second]), 4), "match_twin": int(bool(twin)),
                     "match_index": min(best, second) if (ok and twin) else (best if ok else -1)})
    out = pd.DataFrame(rows)
    dup = out[out.match_index >= 0].match_index.duplicated(keep=False)
    out.loc[dup[dup].index, "grade_px"] = -1               # one grading picture cannot be two segmentation pictures
    return out


def match_idrid_grades(key, verbose=True):
    g, _ = L.load_idrid()
    idr = key[key.dataset == "idrid"].reset_index(drop=True)
    seg_files = [L.MYDRIVE / f for f in idr.source_file]
    m = match_pictures(seg_files, [Path(f) for f in g.source_file], [int(x) for x in g.grade], verbose)
    m.insert(0, "image_id", idr.image_id.values)
    return m.drop(columns=["match_index"])


# ---------------------------------------------------------------------------
# 2. Haemorrhages per quadrant
# ---------------------------------------------------------------------------
def quadrant_counts(mask, bbox) -> dict:
    """Separate lesions (8-connected) per quadrant about the centre of the field of view;
    a lesion belongs to the quadrant that holds its centre of mass."""
    import numpy as np
    from scipy import ndimage as ndi
    y0, y1, x0, x1 = bbox
    m = mask[y0:y1, x0:x1]
    out = {f"n_{q}": 0 for q in LL.QUADS}
    if not m.any():
        return out
    lab, n = ndi.label(m, structure=np.ones((3, 3), int))
    cy, cx = m.shape[0] // 2, m.shape[1] // 2
    for y, x in ndi.center_of_mass(m, lab, range(1, n + 1)):
        out["n_" + LL.QUADS[(0 if y < cy else 2) + (0 if x < cx else 1)]] += 1
    return out


def he_quadrant_counts(key, verbose=True):
    import numpy as np
    import pandas as pd
    from PIL import Image
    lists = pd.concat([LL.list_idrid(), LL.list_ddr()], ignore_index=True)
    mask_he = {(d, s): p for d, s, p in zip(lists.dataset, lists.stem, lists.mask_he)}
    rows, t0 = [], time.time()
    for i, r in enumerate(key.itertuples(), 1):
        arr = np.asarray(Image.open(L.MYDRIVE / r.source_file).convert("RGB"))
        mp = mask_he.get((r.dataset, r.stem), "")
        m = LL.load_mask(mp) if mp else np.zeros(arr.shape[:2], bool)
        q = quadrant_counts(m, L.fov_bbox(arr))
        row = {"image_id": r.image_id, **{f"he_{k}": v for k, v in q.items()}}
        row["he_4q"] = int(all(v > HE_4Q_MIN for v in q.values()))
        rows.append(row)
        if verbose and i % 20 == 0:
            print("  counting haemorrhages:", LL._eta(t0, i, len(key)), flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. and 4. Files
# ---------------------------------------------------------------------------
def write_extra(verbose=True) -> dict:
    import pandas as pd
    key = pd.read_csv(LL.KEY_DIR / "key_leaf.csv")
    g = match_idrid_grades(key, verbose)
    q = he_quadrant_counts(key, verbose)
    ex = key[["image_id", "dataset", "grade"]].merge(g, on="image_id", how="left").merge(q, on="image_id")
    ex["grade_px"] = ex.grade_px.fillna(-1).astype(int)
    ex["grade_final"] = [int(p) if d == "idrid" else int(g) for d, g, p in zip(ex.dataset, ex.grade, ex.grade_px)]
    idr = ex[ex.dataset == "idrid"]
    both = idr[(idr.grade >= 0) & (idr.grade_px >= 0)]
    ex.to_csv(EXTRA, index=False)
    return {"read_version": READ_VERSION, "extra_sha256": L.sha256_file(EXTRA),
            "idrid_matched": int((idr.grade_px >= 0).sum()), "idrid_total": int(len(idr)),
            "idrid_grades": idr.grade_final.value_counts().sort_index().to_dict(),
            "matched_corr_min": float(idr[idr.grade_px >= 0].match_corr.min()), "matched_margin_min": float(idr[idr.grade_px >= 0].match_margin.min()),
            "matched_through_twin": int(idr[idr.grade_px >= 0].match_twin.sum()), "unmatched_corr_max": float(idr[idr.grade_px < 0].match_corr.max()) if (idr.grade_px < 0).any() else None,
            "agree_with_byte_match": f"{int((both.grade == both.grade_px).sum())} of {len(both)}",
            "he_4q_images": {k: int(v) for k, v in ex.groupby("dataset").he_4q.sum().items()},
            "he_max_per_quadrant_median": float(ex[[f"he_n_{k}" for k in LL.QUADS]].max(axis=1).median())}


def new_read_sheet() -> str:
    """Same images and order as the first sheet; columns for the agreed rule.  Never overwrites answers."""
    import pandas as pd
    if SHEET.exists():
        return f"kept existing {SHEET.name} ({len(pd.read_csv(SHEET))} rows)"
    old = pd.read_csv(LL.REVIEW / "leaf_read_sheet.csv", dtype=str)
    sheet = old[["image_id"]].copy()
    for c in list(FIELDS) + ["notes"]:
        sheet[c] = ""
    sheet.to_csv(SHEET, index=False)
    return f"wrote {SHEET.name} ({len(sheet)} rows)"


# ---------------------------------------------------------------------------
# 5. Clickable reader (Colab)
# ---------------------------------------------------------------------------
def load_sheet(path=None):
    import pandas as pd
    return pd.read_csv(path or SHEET, dtype=str, keep_default_na=False)


def first_unfinished(sheet) -> int:  # index of the first image with an unanswered question
    done = (sheet[list(FIELDS)] != "").all(axis=1)
    return int((~done).idxmax()) if (~done).any() else len(sheet) - 1


def reader(path=None, images=None, width=900, id_col="image_id", zoom=False):
    """Shows one image at a time with a row of buttons per question.  Every click is saved to
    the sheet on Drive, so the session can be closed and resumed at any point."""
    import ipywidgets as W
    path, images = Path(path or SHEET), Path(images or LL.SETS / "images")
    sheet = load_sheet(path)
    st = {"i": first_unfinished(sheet), "busy": False}
    img = W.Image(format="jpeg", layout=W.Layout(width=f"{width}px", min_width=f"{width}px"))
    head = W.HTML()
    zoomer = W.IntSlider(value=width, min=600, max=4300, step=100, description="Zoom (px)", continuous_update=False,
                         layout=W.Layout(width="600px"))

    def rezoom(ch):
        img.layout.width = img.layout.min_width = f"{ch['new']}px"
    zoomer.observe(rezoom, names="value")
    frame = W.Box([img], layout=W.Layout(overflow="scroll", width="100%", max_height="900px", border="1px solid #999")) if zoom else img
    tog = {c: W.ToggleButtons(options=opts, value=None, description="", style={"button_width": "110px"})
           for c, (_, opts) in FIELDS.items()}
    notes = W.Text(placeholder="optional note", layout=W.Layout(width="600px"))
    prev, nxt, todo = W.Button(description="Back"), W.Button(description="Next", button_style="primary"), \
        W.Button(description="First unread")

    def show():
        st["busy"] = True
        r = sheet.iloc[st["i"]]
        img.value = (images / f"{r[id_col]}.jpg").read_bytes()
        for c, t in tog.items():
            t.value = r[c] if r[c] in t.options else None
        notes.value = r["notes"]
        n_done = int((sheet[list(FIELDS)] != "").all(axis=1).sum())
        miss = [FIELDS[c][0] for c in FIELDS if r[c] == ""]
        head.value = (f"<b>Image {st['i'] + 1} of {len(sheet)}</b> &nbsp; ID {r[id_col]} &nbsp; | &nbsp; "
                      f"{n_done} of {len(sheet)} complete &nbsp; | &nbsp; "
                      + ("this image: complete" if not miss else "still to answer: " + "; ".join(miss)))
        st["busy"] = False

    def save(*_):
        if st["busy"]:
            return
        for c, t in tog.items():
            sheet.at[st["i"], c] = t.value or ""
        sheet.at[st["i"], "notes"] = notes.value
        sheet.to_csv(path, index=False)
        show()

    def move(d):
        def f(_):
            st["i"] = min(max(st["i"] + d, 0), len(sheet) - 1)
            show()
        return f

    def jump(_):
        st["i"] = first_unfinished(sheet)
        show()

    for t in tog.values():
        t.observe(save, names="value")
    notes.observe(save, names="value")
    prev.on_click(move(-1)); nxt.on_click(move(1)); todo.on_click(jump)
    rows = [W.HBox([W.HTML(f"<div style='width:260px'>{FIELDS[c][0]}</div>"), tog[c]]) for c in FIELDS]
    show()
    return W.VBox([head, W.HBox([prev, nxt, todo] + ([zoomer] if zoom else [])), frame, *rows, W.HBox([W.HTML("<div style='width:260px'>Notes</div>"), notes]),
                   W.HBox([prev, nxt, todo])])


def read_progress(path=None) -> str:
    s = load_sheet(path)
    done = int((s[list(FIELDS)] != "").all(axis=1).sum())
    lines = [f"{done} of {len(s)} images complete"]
    for c, (q, _) in FIELDS.items():
        lines.append(f"  {q}: " + ", ".join(f"{k or 'blank'} {v}" for k, v in s[c].value_counts().items()))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Full-resolution second read of a blind subset (sensitivity check)
# ---------------------------------------------------------------------------
REREAD_DIR = LL.REVIEW / "reread_fullres"
REREAD_SHEET = LL.REVIEW / "leaf_reread_sheet.csv"
REREAD_KEY = LL.KEY_DIR / "key_reread.csv"
REREAD_SEED = 20261220


def reference_rule_grade(r) -> int:
    """The agreed rule on reference leaves (mask truth plus the first read); all leaves known."""
    if r["new_vessels"] == "present" or r["prh_vh"] == "present":
        return 4
    if int(r["he_4q"]) or int(r["vb_quadrants"]) >= 2 or int(r["irma_quadrants"]) >= 1:
        return 3
    if int(r["he_present"]) or int(r["ex_present"]) or int(r["se_present"]):
        return 2
    return 1 if int(r["ma_present"]) else 0


def reread_selection(d, seed=REREAD_SEED):
    """Every image whose rule grade differs from its dataset grade, plus the same number that agree
    (all agreeing images above grade 2 first, the rest drawn at random)."""
    import random
    d = d[d.grade_final >= 0].copy()
    d["rule"] = [reference_rule_grade(r) for _, r in d.iterrows()]
    dis = d[d.rule != d.grade_final]
    con = d[d.rule == d.grade_final]
    high = con[con.grade_final > 2]
    rest = con[con.grade_final <= 2].sort_values("image_id")
    need = max(len(dis) - len(high), 0)
    pick = random.Random(seed).sample(list(rest.image_id), min(need, len(rest)))
    out = pd_concat([dis.assign(stratum="discordant"), high.assign(stratum="concordant"),
                     rest[rest.image_id.isin(pick)].assign(stratum="concordant")])
    return out[["image_id", "stratum", "grade_final", "rule"]]


def pd_concat(parts):
    import pandas as pd
    return pd.concat(parts, ignore_index=True)


def make_reread(verbose=True) -> str:
    """Writes full-resolution crops under new random IDs, a fresh blind sheet and a key.  Never overwrites answers."""
    import io
    import random
    import numpy as np
    import pandas as pd
    from PIL import Image
    if REREAD_SHEET.exists():
        return f"kept existing {REREAD_SHEET.name} ({len(pd.read_csv(REREAD_SHEET))} rows)"
    key = pd.read_csv(LL.KEY_DIR / "key_leaf.csv")
    d = load_sheet().merge(pd.read_csv(EXTRA), on="image_id").merge(
        key[["image_id", "source_file", "ma_present", "he_present", "ex_present", "se_present"]], on="image_id")
    sel = reread_selection(d).merge(key[["image_id", "source_file"]], on="image_id")
    rng = random.Random(f"{REREAD_SEED}|ids")
    sel["read_id"] = ["r" + "".join(rng.choice("0123456789abcdef") for _ in range(12)) for _ in range(len(sel))]
    (REREAD_DIR / "images").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, r in enumerate(sel.itertuples(), 1):
        arr = np.asarray(Image.open(L.MYDRIVE / r.source_file).convert("RGB"))
        y0, y1, x0, x1 = L.fov_bbox(arr)
        buf = io.BytesIO()
        Image.fromarray(arr[y0:y1, x0:x1]).save(buf, "JPEG", quality=95)
        (REREAD_DIR / "images" / f"{r.read_id}.jpg").write_bytes(buf.getvalue())
        if verbose and i % 10 == 0:
            print("  writing full-resolution images:", LL._eta(t0, i, len(sel)), flush=True)
    sel[["read_id", "image_id", "stratum", "grade_final", "rule"]].to_csv(REREAD_KEY, index=False)
    sheet = sel[["read_id"]].sample(frac=1, random_state=REREAD_SEED).reset_index(drop=True)
    for c in list(FIELDS) + ["notes"]:
        sheet[c] = ""
    sheet.to_csv(REREAD_SHEET, index=False)
    return f"wrote {REREAD_SHEET.name} ({len(sheet)} images, full resolution, new random IDs)"


def reread_reader():
    return reader(path=REREAD_SHEET, images=REREAD_DIR / "images", id_col="read_id", zoom=True)
