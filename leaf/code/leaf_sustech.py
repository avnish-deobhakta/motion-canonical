"""leaf_sustech.py: an exudate check on SUSTech-SYSU (leaf study).  Version 0.1.1.

SUSTech-SYSU gives bounding boxes for hard exudates ("ex") and soft exudates ("se"), labelled separately,
for its images of grade 2 and above.  That gives box truth for two leaves in a third population, including
annotated negatives inside diseased eyes: an image with hard-exudate boxes and no soft-exudate box is a
soft-exudate negative, and the reverse.  Images of grade 0 and 1 have no annotation file at all, so they add
nothing here beyond their grade; they are already in the label tier.

Only two questions are asked of these images (hard exudates, soft exudates), three repeats each.  They take
no part in the grade comparisons.  Truth lives in _KEY_DO_NOT_SHIP; the registry holds none.
"""
from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

import dr6_lib as L
import leaf_lib as LL
import leaf_rules as RU

SUSTECH_VERSION = "leaf-sustech-0.1.1"     # 0.1.1: own arm name and own log, so these calls never enter the own-findings stage
SEED = 20261220
QUOTA = {"ex_only": 16, "se_only": 8, "both": 16}     # images per box pattern; fewer if the dataset has fewer
LEAVES = ["ex", "se"]
REPEATS = 3


def box_counts(xml_path) -> dict:
    """Number of boxes of each name in one annotation file."""
    names = re.findall(r"<object>.*?<name>\s*(.*?)\s*</name>", Path(xml_path).read_text(errors="replace"), flags=re.S)
    names = [n.lower() for n in names]
    return {"ex": names.count("ex"), "se": names.count("se"), "other": len([n for n in names if n not in ("ex", "se")])}


def listing():
    """Graded images (0 to 4) with their box counts; images without an annotation file have none."""
    import pandas as pd
    df, fetch = L.load_sustech()
    raw = Path(L.SOURCES["sustech"]["local"])
    xml = {p.stem: p for p in raw.rglob("exudatesLabels/*.xml")}
    df = df.copy()
    df["file_stem"] = df.source_file.map(lambda f: Path(f).stem)
    df["has_file"] = df.file_stem.isin(xml)
    counts = [box_counts(xml[s]) if s in xml else {"ex": 0, "se": 0, "other": 0} for s in df.file_stem]
    for k in ("ex", "se", "other"):
        df[f"{k}_boxes"] = [c[k] for c in counts]
    df["pattern"] = ["none" if not h else "both" if e and s else "ex_only" if e else "se_only" if s else "file_without_ex_or_se"
                     for h, e, s in zip(df.has_file, df.ex_boxes, df.se_boxes)]
    return df, fetch


def describe(df) -> str:
    import pandas as pd
    lines = ["images by grade (rows) and box pattern (columns):", pd.crosstab(df.grade, df.pattern).to_string(),
             f"boxes with a name other than ex or se: {int(df.other_boxes.sum())}"]
    return "\n".join(lines)


def build(force=False, verbose=True) -> dict:
    """Draw up to QUOTA images per box pattern from grades 2 to 4, prepare them like study images, and write
    sets/registry_sustech.csv (no truth) and the key.  Images used in DR6 are taken only when a pattern has
    no others left, and are flagged."""
    import pandas as pd
    reg_path = LL.SETS / "registry_sustech.csv"
    if reg_path.exists() and not force:
        raise RuntimeError(f"{reg_path} already exists (pass force=True only before registration)")
    df, fetch = listing()
    d = df[(df.grade >= 2) & df.pattern.isin(QUOTA)].sort_values("stem").reset_index(drop=True)
    known = LL._known_shas()
    taken_ids = set()
    for p in (LL.SETS / "registry.csv", LL.SETS / "registry_label.csv"):
        if p.exists():
            r = pd.read_csv(p, dtype=str)
            taken_ids |= set(r.image_id)
            known["study"] |= set(r.image_sha)
    rng_id, rows, notes = random.Random(f"{SEED}|sustech_ids"), [], {}
    for pat, n in QUOTA.items():
        pool = d[d.pattern == pat].index.tolist()
        random.Random(f"{SEED}|sustech|{pat}").shuffle(pool)
        take, reserve = [], []
        for i in pool:
            if len(take) == n:
                break
            jpeg, info = L.normalise_image(fetch(d.at[i, "source_file"]))
            sha = hashlib.sha256(jpeg).hexdigest()
            if sha in known["study"] or sha in known["e2e"]:
                continue
            (reserve if sha in known["dr6"] else take).append((i, jpeg, sha))
        take += reserve[:max(n - len(take), 0)]
        for i, jpeg, sha in take:
            iid = L.new_image_id(rng_id)
            while iid in taken_ids:
                iid = L.new_image_id(rng_id)
            taken_ids.add(iid)
            (LL.SETS / "images").mkdir(parents=True, exist_ok=True)
            (LL.SETS / "images" / f"{iid}.jpg").write_bytes(jpeg)
            rows.append({"image_id": iid, "dataset": "sustech", "image_sha": sha, "stem": d.at[i, "stem"], "grade": int(d.at[i, "grade"]),
                         "pattern": pat, "ex_boxes": int(d.at[i, "ex_boxes"]), "se_boxes": int(d.at[i, "se_boxes"]),
                         "ex_present": int(d.at[i, "ex_boxes"] > 0), "se_present": int(d.at[i, "se_boxes"] > 0), "in_dr6": int(sha in known["dr6"])})
        notes[pat] = {"pool": len(pool), "taken": len(take), "from_dr6": sum(s in known["dr6"] for _, _, s in take)}
        if verbose:
            print(f"  {pat}: {notes[pat]}", flush=True)
    key = pd.DataFrame(rows)
    assert key.image_sha.is_unique
    key[["image_id", "dataset", "image_sha"]].sample(frac=1, random_state=SEED).reset_index(drop=True).to_csv(reg_path, index=False)
    key.to_csv(LL.KEY_DIR / "key_sustech.csv", index=False)
    man = {"version": SUSTECH_VERSION, "lib_sha256": L.sha256_file(Path(__file__)), "utc": L.utc_now(), "seed": SEED, "n_images": int(len(key)),
           "by_pattern": notes, "by_grade": key.grade.value_counts().sort_index().to_dict(), "in_dr6": int(key.in_dr6.sum()),
           "registry_sha256": L.sha256_file(reg_path), "key_sha256": L.sha256_file(LL.KEY_DIR / "key_sustech.csv")}
    L.write_json(LL.SETS / "sustech_manifest.json", man)
    return man


def queue(vendors, repeats=REPEATS, seed=SEED) -> list:
    """Two isolated questions per image (hard exudates, soft exudates), worded exactly as for study images."""
    import pandas as pd
    reg = pd.read_csv(LL.SETS / "registry_sustech.csv", dtype=str)
    rows = []
    for r in reg.itertuples():
        for v in vendors:
            for k in LEAVES:
                for rep in range(repeats):
                    rows.append({"task_id": L.task_id("sustech", v, r.image_id, f"leaf_{k}", rep), "stage": 1, "arm": "exudate_check", "vendor": v,
                                 "image_id": r.image_id, "dataset": "sustech", "prompt_id": f"leaf_{k}", "rep": rep,
                                 "prompt": RU.leaf_prompt(k), "with_image": True})
    random.Random(seed + 7).shuffle(rows)
    for i, t in enumerate(rows):
        t["queue_pos"] = i
    return rows


def score(run_dir, vendors) -> dict:
    """Voted answers against box truth, per model and leaf; every scheduled image is in the denominator."""
    import pandas as pd
    import leaf_run as RN
    import leaf_score as SC
    key = pd.read_csv(LL.KEY_DIR / "key_sustech.csv", dtype={"image_id": str}).set_index("image_id")
    got = {}
    for r in RN.read_calls(run_dir):
        c = RN.check_leaf_call(r) if r.get("ok") else None
        got.setdefault((r["vendor"], r["image_id"], r["prompt_id"][5:]), {})[int(r["rep"])] = c["answer"] if c and c["valid"] else None
    out = {}
    for v in vendors:
        out[v] = {}
        for name, ids in (("all", list(key.index)), ("without_dr6_images", [i for i in key.index if not int(key.in_dr6[i])])):
            out[v][name] = {}
            for k in LEAVES:
                ans = [RU.vote([got.get((v, i, k), {}).get(rep) for rep in range(REPEATS)])[0] for i in ids]
                out[v][name][k] = SC.leaf_accuracy(ans, [int(key.loc[i, f"{k}_present"]) for i in ids])
    return out
