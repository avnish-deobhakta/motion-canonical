"""leaf_run.py: queues, reference and own-findings text requests, call checks, and the end-to-end
test with its report (leaf study).  Version 0.3.5.

Model calls go through the DR6 Runner (dr6_lib), so both studies call the vendors identically:
vendor default sampling and reasoning, one shuffled queue, resumable, served-model lock.

Arms (prompt_id in brackets):
  image      gradable, leaf_<ma|he|ex|se|vb|irma|nv|prh>, bundled, forced (the DR6 direct-grade prompt)
  tile       tile_appearance_<dark|bright>, tile_label_<ma|he|ex|se>   (centred crops)
  text_ref   reference findings as text plus the rule; the model returns the grade        [text]
             (text_ref_mask and text_ref_reread: the same with mask-only or second-read findings)
  text_own   the model's own voted findings as text plus the rule (second stage)          [text]
  text_syn   fixed synthetic findings, a rule-execution check with no study data          [text]
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import dr6_lib as L
import leaf_lib as LL
import leaf_rules as RU

RUN_VERSION = "leaf-run-0.3.5"
SEED = 20261220
IMAGE_REPEATS = 3
TILE_REPEATS = 1
TEXT_REPEATS = 3
LEAF_PROMPTS = list(RU.ASKED_LEAVES)
E2E = LL.ROOT / "e2e"
RUNS = LL.ROOT / "runs"
TEXT_REF_REQUESTS = LL.KEY_DIR / "text_ref_requests.jsonl"      # holds reference findings: sealed with the keys
SUCCESS_FLOOR = 0.98                                            # share of scheduled calls with a usable reply, per vendor and kind


# ---------------------------------------------------------------------------
# Queues (no ground truth: image ids, tile ids and the lesion each tile asks about)
# ---------------------------------------------------------------------------
def study_registry():
    """Core images (IDRiD and DDR lesion sets) plus the label-implied tier, with no truth."""
    import pandas as pd
    core = pd.read_csv(LL.SETS / "registry.csv", dtype=str).assign(tier="core")
    lab = pd.read_csv(LL.SETS / "registry_label.csv", dtype=str).assign(tier="label")
    reg = pd.concat([core, lab], ignore_index=True)
    assert reg.image_id.is_unique
    return reg


def image_prompts() -> dict:
    p = {"gradable": RU.GRADABLE_PROMPT, "bundled": RU.BUNDLED_PROMPT, "forced": L.PROMPTS["forced"]}
    p.update({f"leaf_{k}": RU.leaf_prompt(k) for k in LEAF_PROMPTS})
    return p


def image_queue(registry, vendors, repeats=IMAGE_REPEATS, seed=SEED) -> list:
    rows = []
    for r in registry.itertuples():
        for v in vendors:
            for pid, prompt in image_prompts().items():
                for rep in range(repeats):
                    rows.append({"task_id": L.task_id("leaf2", v, r.image_id, pid, rep), "stage": 1, "arm": "image", "vendor": v,
                                 "image_id": r.image_id, "dataset": r.dataset, "prompt_id": pid, "rep": rep,
                                 "prompt": prompt, "with_image": True})
    return _shuffle(rows, seed)


def tile_queue(tile_tasks, vendors, repeats=TILE_REPEATS, seed=SEED) -> list:
    """tile_tasks: DataFrame with tile_id and lesion (which lesion the crop asks about; not whether it is there)."""
    rows = []
    for r in tile_tasks.itertuples():
        kind = RU.TILE_APPEARANCE_KIND[r.lesion]
        prompts = {"tile_appearance_" + kind: RU.TILE_APPEARANCE[kind], "tile_label_" + r.lesion: RU.tile_label_prompt(r.lesion)}
        for v in vendors:
            for pid, prompt in prompts.items():
                for rep in range(repeats):
                    rows.append({"task_id": L.task_id("tile2", v, r.tile_id, pid, rep), "stage": 1, "arm": "tile", "vendor": v,
                                 "image_id": r.tile_id, "dataset": "idrid", "prompt_id": pid, "rep": rep,
                                 "prompt": prompt, "with_image": True})
    return _shuffle(rows, seed + 1)


def text_queue(requests, vendors, arm, repeats=TEXT_REPEATS, seed=SEED, stage=1) -> list:
    """requests: list of {"image_id", "dataset", "text"} and, for text_own, "vendor" (each model is sent
    its own findings).  No image is attached."""
    rows = []
    for q in requests:
        if q.get("variant", "ref") != {"text_ref_mask": "mask", "text_ref_reread": "reread"}.get(arm, "ref"):
            continue
        for v in ([q["vendor"]] if "vendor" in q else vendors):
            if v not in vendors:
                continue
            for rep in range(repeats):
                rows.append({"task_id": L.task_id(arm, v, q["image_id"], "text", rep), "stage": stage, "arm": arm, "vendor": v,
                             "image_id": q["image_id"], "dataset": q.get("dataset", ""), "prompt_id": "text", "rep": rep,
                             "prompt": RU.text_prompt(q["text"]), "with_image": False})
    return _shuffle(rows, seed + {"text_ref": 2, "text_own": 3, "text_syn": 4, "text_ref_mask": 5, "text_ref_reread": 6}[arm])


def synthetic_requests() -> list:
    return [{"image_id": p["profile_id"], "dataset": "synthetic", "text": p["text"]} for p in RU.synthetic_profiles()]


def _shuffle(rows, seed):
    ids = [t["task_id"] for t in rows]
    assert len(ids) == len(set(ids)), "task_id collision"
    random.Random(seed).shuffle(rows)
    for i, t in enumerate(rows):
        t["queue_pos"] = i
    return rows


# ---------------------------------------------------------------------------
# Reference findings (reads the sealed keys; the output stays in the key folder)
# ---------------------------------------------------------------------------
def _n_quarters(x):
    s = str(x).strip().lower()
    return int(float(s)) if s.replace(".", "", 1).isdigit() else None


def _pa(x):
    s = str(x).strip().lower().replace(" ", "_")
    return s if s in ("present", "absent") else "cannot_assess"


def _core_row(r, s, extra, reader=True) -> dict:
    """Rule inputs for one core IDRiD image from the key row `r`, a reading-sheet row `s` and the extra key.
    reader=False sets every reader-dependent leaf to absent (the mask-only variant)."""
    leaves = {k: ("present" if int(getattr(r, f"{k}_present")) else "absent") for k in ("ma", "he", "ex", "se")}
    leaves["he_4q"] = "present" if int(extra.loc[r.image_id, "he_4q"]) else "absent"
    if not reader:
        leaves.update(vb2="absent", irma="absent", nv="absent", prh="absent")
        return {**leaves, "gradable": "present", "vb_n": 0}
    vb_n, irma_n = _n_quarters(s["vb_quadrants"]), _n_quarters(s["irma_quadrants"])
    leaves["vb2"] = "cannot_assess" if vb_n is None else ("present" if vb_n >= 2 else "absent")
    leaves["irma"] = "cannot_assess" if irma_n is None else ("present" if irma_n >= 1 else "absent")
    leaves["nv"], leaves["prh"] = _pa(s["new_vessels"]), _pa(s["prh_vh"])
    g = {"yes": "present", "no": "absent"}.get(str(s["gradable"]).strip().lower(), "unknown")
    return {**leaves, "gradable": g, "vb_n": vb_n}


def reference_findings(sheet_path=None):
    """One row per image and variant that has a full set of reference leaves.
      variant "ref"     core IDRiD images: mask truth (ma, he, ex, se, more than 20 haemorrhages per quarter)
                        plus the blind read; label tier: grade 0 means no finding, grade 1 microaneurysms only
      variant "mask"    core IDRiD images with every reader-dependent leaf set to absent (mask-only rule)
      variant "reread"  the images read a second time at full resolution, with the second read's answers
    Columns: image_id, dataset, tier, variant, the rule's leaves, gradable, vb_n, text, ref_grade."""
    import pandas as pd
    rows = []
    key = pd.read_csv(LL.KEY_DIR / "key_leaf.csv", dtype={"image_id": str})
    extra = pd.read_csv(LL.KEY_DIR / "key_leaf_extra.csv", dtype={"image_id": str}).set_index("image_id")
    sheet = pd.read_csv(sheet_path or LL.REVIEW / "leaf_read_sheet_v2.csv", dtype=str, keep_default_na=False).set_index("image_id")
    core = key[key.dataset == "idrid"]
    for r in core.itertuples():
        rows.append({"image_id": r.image_id, "dataset": "idrid", "tier": "core", "variant": "ref", **_core_row(r, sheet.loc[r.image_id], extra)})
        rows.append({"image_id": r.image_id, "dataset": "idrid", "tier": "core", "variant": "mask", **_core_row(r, None, extra, reader=False)})
    rk, rs = LL.KEY_DIR / "key_reread.csv", LL.REVIEW / "leaf_reread_sheet.csv"
    if rk.exists() and rs.exists():
        link = pd.read_csv(rk, dtype=str).set_index("image_id").read_id
        again = pd.read_csv(rs, dtype=str, keep_default_na=False).set_index("read_id")
        for r in core[core.image_id.isin(link.index)].itertuples():
            rows.append({"image_id": r.image_id, "dataset": "idrid", "tier": "core", "variant": "reread", **_core_row(r, again.loc[link[r.image_id]], extra)})
    lab = pd.read_csv(LL.KEY_DIR / "key_label.csv", dtype={"image_id": str})
    for r in lab.itertuples():
        assert int(r.grade) in (0, 1)
        leaves = {k: "absent" for k in RU.RULE_LEAVES}
        leaves["ma"] = "present" if int(r.grade) == 1 else "absent"
        rows.append({"image_id": r.image_id, "dataset": r.dataset, "tier": "label", "variant": "ref", **leaves, "gradable": "present", "vb_n": 0})
    for row in rows:
        lv = {k: row[k] for k in RU.RULE_LEAVES}
        row["text"] = RU.serialize_findings(lv, row["gradable"], row["vb_n"])
        row["ref_grade"] = RU.rule_grade(lv, row["gradable"])["grade"]
    return pd.DataFrame(rows)


def write_text_ref_requests(sheet_path=None) -> dict:
    """Writes the sealed request file for the reference-findings text arms and returns counts and its hash.
    A "mask" or "reread" request is written only when its text differs from the image's primary text;
    where it is the same, the primary reply serves both (same input, same call)."""
    ref = reference_findings(sheet_path).sort_values(["variant", "image_id"])
    primary = ref[ref.variant == "ref"].set_index("image_id").text
    n = {}
    with open(TEXT_REF_REQUESTS, "w") as fh:
        for r in ref.itertuples():
            if r.variant != "ref" and primary[r.image_id] == r.text:
                continue
            n[r.variant] = n.get(r.variant, 0) + 1
            fh.write(json.dumps({"image_id": r.image_id, "dataset": r.dataset, "variant": r.variant, "text": r.text}) + "\n")
    p = ref[ref.variant == "ref"]
    return {"requests": n, "primary_by_tier": p.tier.value_counts().to_dict(), "unique_primary_texts": int(p.text.nunique()),
            "all_reference_grades_numeric": bool(ref.ref_grade.map(lambda g: isinstance(g, int)).all()),
            "sha256": L.sha256_file(TEXT_REF_REQUESTS)}


def read_requests(path) -> list:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------------------
# Reading replies
# ---------------------------------------------------------------------------
def read_calls(run_dir) -> list:
    p = Path(run_dir) / "calls.jsonl"
    return list(L.load_done(p).values()) if p.exists() else []


def reply_json(rec):
    """The reply as a JSON object, or None.  The open-weight model writes its reasoning first and closes it
    with "</think>"; the parse stored by the runner may have read an example quoted inside that reasoning, so
    for any text holding the tag only what follows the last tag is read.  An open-weight reply without the
    tag stopped at the output ceiling before giving an answer and is unusable.  (Same rule as the companion
    study's scoring amendment.)  API replies carry no tag and are read exactly as before."""
    t = rec.get("text")
    if isinstance(t, str) and "</think>" in t:
        return RU.parse_json(t)
    if rec.get("vendor") == "qwen":
        return None
    p = rec.get("parsed")
    return p if isinstance(p, dict) else RU.parse_json(t)


def call_kind(rec) -> str:
    pid, arm = rec["prompt_id"], rec.get("arm")
    if str(arm).startswith("text_"):
        return arm
    if pid.startswith("leaf_"):
        return "leaf"
    return "_".join(pid.split("_")[:2]) if pid.startswith("tile_") else pid


def call_check(rec) -> dict:
    """{"kind", "usable", "complete", "problems"} for one logged call.  usable: the answer the arm needs can be
    read.  complete: every requested field is there (quarters when present, the haemorrhage threshold)."""
    kind, j = call_kind(rec), (reply_json(rec) or {})
    if not rec.get("ok"):
        return {"kind": kind, "usable": False, "complete": False, "problems": ["no_response"]}
    if kind == "leaf":
        c = check_leaf_call(rec)
        return {"kind": kind, "usable": c["valid"], "complete": c["valid"] and not c["problems"] and c["schema_complete"],
                "problems": c["problems"] + ([] if c["schema_complete"] else ["schema_incomplete"])}
    if kind == "bundled":
        b = RU.check_bundled(j)
        probs = sorted({p for k in LEAF_PROMPTS for p in b[k]["problems"]} | ({"no_gradable"} if b["gradable"] is None else set()))
        return {"kind": kind, "usable": b["gradable"] is not None and all(b[k]["valid"] for k in LEAF_PROMPTS),
                "complete": b["complete"], "problems": probs}
    if kind == "gradable":
        ok = RU.norm_answer(j.get("answer")) in ("present", "absent")
    elif kind == "forced":
        ok = L.norm_grade(j.get("icdr_grade")) is not None
    elif kind.startswith("tile"):
        ok = RU.norm_answer(j.get("answer")) is not None
    else:
        ok = RU.norm_text_grade(j.get("grade")) is not None
    return {"kind": kind, "usable": ok, "complete": ok, "problems": [] if ok else ["no_answer"]}


def check_leaf_call(rec) -> dict:
    return RU.check_leaf(rec["prompt_id"][5:], reply_json(rec))


def reconcile(queue, calls):
    """Scheduled, logged, answered, usable and complete calls by vendor and kind, with the share usable
    out of scheduled (the denominator of the success criterion)."""
    import pandas as pd
    by_id = {r["task_id"]: r for r in calls}
    rows = []
    for t in queue:
        r = by_id.get(t["task_id"])
        c = call_check(r) if r else {"usable": False, "complete": False}
        rows.append({"vendor": t["vendor"], "kind": call_kind(t), "scheduled": 1, "logged": int(r is not None),
                     "answered": int(bool(r and r.get("ok"))), "usable": int(c["usable"]), "complete": int(c["complete"])})
    d = pd.DataFrame(rows).groupby(["vendor", "kind"]).sum()
    d["usable_share"] = (d.usable / d.scheduled).round(4)
    d["meets_floor"] = d.usable >= SUCCESS_FLOOR * d.scheduled          # compared before rounding
    return d, sorted(set(by_id) - {t["task_id"] for t in queue})


# ---------------------------------------------------------------------------
# From logged image calls to each model's own voted findings
# ---------------------------------------------------------------------------
def own_findings(calls, repeats=IMAGE_REPEATS, source="isolated") -> list:
    """One item per vendor and image: voted leaves, reasons, gradability, the rule's grade on them (vote
    first, then rule), the grade when the rule is applied per repeat and then voted, and the findings text.
    source: "isolated" (one call per leaf) or "bundled" (one call for all leaves)."""
    groups = {}
    for r in calls:
        if r.get("arm") != "image":
            continue
        g = groups.setdefault((r["vendor"], r["image_id"]), {"dataset": r.get("dataset"), "leaf": {}, "grad": {}, "bundled": {}, "forced": {}})
        rep, pid = int(r["rep"]), r["prompt_id"]
        if not r.get("ok"):
            continue
        j = reply_json(r) or {}
        if pid.startswith("leaf_"):
            g["leaf"].setdefault(rep, {})[pid[5:]] = check_leaf_call(r)
        elif pid == "gradable":
            a = RU.norm_answer(j.get("answer"))
            g["grad"][rep] = a if a in ("present", "absent") else None
        elif pid == "bundled":
            g["bundled"][rep] = RU.check_bundled(j)
        elif pid == "forced":
            g["forced"][rep] = L.norm_grade(j.get("icdr_grade"))
    out = []
    for (v, iid), g in sorted(groups.items()):
        if source == "isolated":
            reps = [RU.repeat_inputs(g["leaf"].get(i, {})) for i in range(repeats)]
            grad = [g["grad"].get(i) for i in range(repeats)]
        else:
            reps = [RU.repeat_inputs({k: g["bundled"][i][k] for k in LEAF_PROMPTS} if i in g["bundled"] else {}) for i in range(repeats)]
            grad = [g["bundled"][i]["gradable"] if i in g["bundled"] else None for i in range(repeats)]
        agg = RU.aggregate(reps, grad)
        res = RU.rule_grade(agg["leaves"], agg["gradable"])
        per_rep = [None if all(r[k] is None for k in RU.RULE_LEAVES) else
                   RU.rule_grade({k: (r[k] or "cannot_assess") for k in RU.RULE_LEAVES}, gr or "unknown")["grade"] for r, gr in zip(reps, grad)]
        forced = [g["forced"].get(i) for i in range(repeats)]
        out.append({"vendor": v, "image_id": iid, "dataset": g["dataset"], "leaves": agg["leaves"], "reasons": agg["reasons"],
                    "gradable": agg["gradable"], "gradable_reason": agg["gradable_reason"], "vb_n": agg["vb_n"], "n_invalid": agg["n_invalid"], "valid_votes": agg["valid_votes"],
                    "n_unknown": sum(v == "cannot_assess" for v in agg["leaves"].values()) + (agg["gradable"] == "unknown"),
                    "rule_grade": res["grade"], "possible": res["possible"], "rule_per_repeat": per_rep,
                    "rule_then_vote": RU.classify_votes(per_rep), "direct_grades": forced, "direct_vote": RU.classify_votes(forced),
                    "text": RU.serialize_findings(agg["leaves"], agg["gradable"], agg["vb_n"])})
    return out


def validate_log(queue, run_dir) -> dict:
    """Checks a run's log against its schedule.  Two separate questions:
      clean     no answered record contradicts the schedule: each belongs to a scheduled task, agrees with it on
                vendor, arm, image, repeat and prompt id, carries the prompt hash and the hash matches; no task
                has two answered records; the schedule itself has no repeated task id
      complete  every scheduled task has an answered record
    An empty log is clean and not complete.  Returns counts, by-arm completion and up to ten examples."""
    ids = [t["task_id"] for t in queue]
    sched = {t["task_id"]: t for t in queue}
    seen, extra, mismatch = {}, [], []
    p = Path(run_dir) / "calls.jsonl"
    for line in (p.read_text().splitlines() if p.exists() else []):
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("ok"):
            continue
        tid = r.get("task_id")
        seen[tid] = seen.get(tid, 0) + 1
        t = sched.get(tid)
        if t is None:
            extra.append(tid)
            continue
        bad = [k for k in ("vendor", "arm", "image_id", "rep", "prompt_id") if r.get(k) != t.get(k)]
        want = L.sha256_bytes(t["prompt"].encode())[:16]
        if r.get("prompt_sha") is None:
            bad.append("prompt_sha_missing")
        elif r["prompt_sha"] != want:
            bad.append("prompt_sha")
        if r.get("prompt") is not None and L.sha256_bytes(str(r["prompt"]).encode())[:16] != want:
            bad.append("prompt_text")
        if bad:
            mismatch.append((tid, bad))
    dup = [k for k, n in seen.items() if n > 1 and k in sched]
    arms = {}
    for t in queue:
        a_ = arms.setdefault(f"{t['vendor']}|{t['arm']}", {"scheduled": 0, "answered": 0})
        a_["scheduled"] += 1
        a_["answered"] += t["task_id"] in seen
    answered = len([k for k in seen if k in sched])
    return {"scheduled": len(sched), "answered_tasks": answered, "duplicates": len(dup), "not_scheduled": len(set(extra)),
            "mismatched": len(mismatch), "repeated_ids_in_schedule": len(ids) - len(sched),
            "examples": {"duplicates": dup[:10], "not_scheduled": sorted(set(extra))[:10], "mismatched": mismatch[:10]},
            "by_vendor_and_arm": arms, "arms_not_run": sorted(k for k, v in arms.items() if v["answered"] == 0),
            "clean": not (dup or extra or mismatch or len(ids) != len(sched)), "complete": answered == len(sched) and len(sched) > 0}


def empty_findings(repeats=IMAGE_REPEATS) -> dict:
    """What own_findings holds for an image with no usable reply at all: every finding unresolved for lack of
    valid votes.  Used so that a scheduled image is never dropped."""
    agg = RU.aggregate([RU.repeat_inputs({}) for _ in range(repeats)], [None] * repeats)
    none = RU.classify_votes([None] * repeats)
    return {"leaves": agg["leaves"], "reasons": agg["reasons"], "valid_votes": agg["valid_votes"], "gradable": agg["gradable"],
            "gradable_reason": agg["gradable_reason"], "vb_n": None, "n_invalid": agg["n_invalid"], "n_unknown": len(RU.RULE_LEAVES) + 1,
            "rule_grade": "cannot_assess", "possible": [], "rule_per_repeat": [None] * repeats, "rule_then_vote": none,
            "direct_grades": [None] * repeats, "direct_vote": none,
            "text": RU.serialize_findings(agg["leaves"], agg["gradable"], None)}


def write_text_own_requests(image_run_dir, out_path, repeats=IMAGE_REPEATS, registry_ids=None, vendors=None) -> dict:
    """Second stage: each model's own voted findings as text.  Derived only from logged replies (no truth).
    With registry_ids and vendors (the study run), exactly one request is written for every vendor and every
    registry image, whether or not any reply came back, and nothing else: images outside the registry (such as
    the exudate-check images) are never included."""
    own = {(o["vendor"], o["image_id"]): o for o in own_findings(read_calls(image_run_dir), repeats)}
    if registry_ids is None:
        grid = sorted(own)
    else:
        grid = [(v, i) for v in vendors for i in registry_ids]
    datasets = {i: o["dataset"] for (_, i), o in own.items()}
    n_empty = 0
    with open(out_path, "w") as fh:
        for v, i in grid:
            o = own.get((v, i))
            if o is None:
                o, n_empty = empty_findings(repeats), n_empty + 1
            fh.write(json.dumps({"vendor": v, "image_id": i, "dataset": datasets.get(i, ""), "text": o["text"], "rule_grade": o["rule_grade"]}) + "\n")
    assert registry_ids is None or len(grid) == len(vendors) * len(registry_ids)
    return {"n": len(grid), "images_with_no_reply": n_empty, "outside_registry_ignored": len([k for k in own if registry_ids is not None and k[1] not in set(registry_ids)]),
            "sha256": L.sha256_file(Path(out_path))}


# ---------------------------------------------------------------------------
# End-to-end test on images that are not in the study
# ---------------------------------------------------------------------------
def _e2e_pick(n_images=10):
    import pandas as pd
    study = set(pd.read_csv(LL.KEY_DIR / "key_leaf.csv", usecols=["dataset", "stem"]).query("dataset == 'ddr'").stem)
    ddr = LL.ddr_grades(LL.list_ddr())
    pool = ddr[~ddr.stem.isin(study) & (ddr.grade >= 0)].sort_values("stem")
    return pool.sample(n=n_images, random_state=SEED).reset_index(drop=True)


def e2e_build(n_images=10, verbose=True) -> str:
    """Draws DDR lesion images that are not in the study, prepares them like study images, and writes
    an answer key that is open (these are not study images)."""
    import pandas as pd
    if (E2E / "registry.csv").exists():
        return f"kept existing end-to-end set ({len(pd.read_csv(E2E / 'registry.csv'))} images)"
    (E2E / "images").mkdir(parents=True, exist_ok=True)
    rng, reg, key = random.Random(f"{SEED}|e2e"), [], []
    for i, row in _e2e_pick(n_images).iterrows():
        jpeg, info, truth, arr, masks = LL.image_truth(row)
        iid = "e" + L.new_image_id(rng)
        (E2E / "images" / f"{iid}.jpg").write_bytes(jpeg)
        reg.append({"image_id": iid, "dataset": "ddr", "image_sha": hashlib.sha256(jpeg).hexdigest()})
        key.append({"image_id": iid, "grade": int(row["grade"]), **{f"{k}_present": truth[f"{k}_present"] for k in LL.LESIONS},
                    **{f"{k}_q_{q}": truth[f"{k}_q_{q}"] for k in LL.LESIONS for q in LL.QUADS}})
        if verbose:
            print(f"  prepared {i + 1}/{n_images}", flush=True)
    pd.DataFrame(reg).to_csv(E2E / "registry.csv", index=False)
    pd.DataFrame(key).to_csv(E2E / "key_e2e.csv", index=False)
    return f"wrote end-to-end set: {len(reg)} images (none of them study images)"


def e2e_tiles(verbose=True) -> str:
    """Centred ladders for the end-to-end images.  The images are drawn again with the same seed and
    checked against the stored hashes, so the crops come from exactly the images already in the set."""
    import pandas as pd
    out = E2E / f"key_e2e_tiles_{LL.TILE_SET}.csv"
    if out.exists():
        return f"kept existing end-to-end centred tiles ({len(pd.read_csv(out))} crops)"
    (E2E / f"tiles_{LL.TILE_SET}").mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(E2E / "registry.csv", dtype=str)
    sha = dict(zip(reg.image_id, reg.image_sha))
    rng, rng_t, tkey = random.Random(f"{SEED}|e2e"), random.Random(f"{SEED}|e2e_tiles_{LL.TILE_SET}"), []
    for i, row in _e2e_pick(len(reg)).iterrows():
        jpeg, info, truth, arr, masks = LL.image_truth(row)
        iid = "e" + L.new_image_id(rng)
        assert sha.get(iid) == hashlib.sha256(jpeg).hexdigest(), "end-to-end image does not match the stored set"
        for t in LL.sample_tiles_centred(arr, masks, random.Random(f"{SEED}|e2e_{LL.TILE_SET}|{row['stem']}")):
            tid = "w" + L.new_image_id(rng_t)
            (E2E / f"tiles_{LL.TILE_SET}" / f"{tid}.jpg").write_bytes(LL.tile_jpeg(t.pop("crop")))
            tkey.append({"tile_id": tid, "image_id": iid, "ladder": f"{iid}_{t['lesion']}", **t})
        if verbose:
            print(f"  cut centred tiles for {i + 1}/{len(reg)} images", flush=True)
    pd.DataFrame(tkey).to_csv(out, index=False)
    return f"wrote {len(tkey)} centred crops in {len({t['ladder'] for t in tkey})} ladders (none from study images)"


# The first pilot (draft 0.1 questions) and the second (run2_*: image questions three times, centred v2 tiles,
# one call per text input) are kept on Drive with the library versions that ran them.  The third pilot below
# re-tests only what changed after review 2: the text rule wording (three repeats, all text arms through the
# live runner) and the tile wording on the v3 tiles.  The image questions did not change, so the second
# pilot's image replies (run2_image) are reused to build each model's own findings.
def pilot3_queues(vendors, tile_images=5) -> dict:
    import pandas as pd
    tiles = pd.read_csv(E2E / f"key_e2e_tiles_{LL.TILE_SET}.csv", usecols=["tile_id", "image_id", "lesion"])
    keep = sorted(tiles.image_id.unique())[:tile_images]
    own_path = E2E / "text_own_requests_p3.jsonl"
    if not own_path.exists():
        write_text_own_requests(E2E / "run2_image", own_path)
    syn = synthetic_requests()
    # stand-ins for the sealed reference requests, so the three reference arms run through the live runner
    # with no study data: synthetic findings tagged as primary, mask-only and second-read requests
    fix = ([{**q, "variant": "ref"} for q in syn[:12]] + [{**q, "variant": "mask"} for q in syn[12:15]]
           + [{**q, "variant": "reread"} for q in syn[15:17]])
    q = {"tile": tile_queue(tiles[tiles.image_id.isin(keep)], vendors, repeats=1),
         "text_syn": text_queue(syn, vendors, "text_syn"),
         "text_own": text_queue(read_requests(own_path), vendors, "text_own", stage=2)}
    q.update({arm: text_queue(fix, vendors, arm) for arm in ("text_ref", "text_ref_mask", "text_ref_reread")})
    return q


async def pilot3_run(models: dict, limit=None, concurrency=None) -> dict:
    q = pilot3_queues(list(models))
    print("calls: " + ", ".join(f"{k} {len(v)}" for k, v in q.items()))
    out = {"tile": await L.Runner(E2E / "run3_tile", models, E2E / f"tiles_{LL.TILE_SET}", concurrency).run(q["tile"], progress_every=200, limit=limit)}
    text = [t for k, v in q.items() if k != "tile" for t in v]
    out["text"] = await L.Runner(E2E / "run3_text", models, None, concurrency).run(sorted(text, key=lambda t: t["task_id"]), progress_every=400, limit=limit)
    return out


def _pilot_tables(lines, all_q, txt, til, other, own_path) -> list:
    """Shared tables of the pilot reports: txt = text-arm records, til = tile records, other = any other
    scheduled records (image questions)."""
    import pandas as pd
    rec, extra = reconcile(all_q, txt + til + other)
    lines.append("every scheduled call accounted for:\n" + rec.to_string())
    lines.append(f"every vendor and kind at or above {SUCCESS_FLOOR:.0%} usable: {bool(rec.meets_floor.all())}")
    bad = [r for r in txt + til + other if r.get("ok") and not call_check(r)["usable"]]
    lines.append("answered but unusable, by vendor and finish reason: " + json.dumps(pd.Series([f"{r['vendor']}|{r.get('finish_reason')}" for r in bad]).value_counts().to_dict() if bad else {}))

    by = {}
    for r in txt:
        g = RU.norm_text_grade((reply_json(r) or {}).get("grade")) if r.get("ok") else None
        by.setdefault((r["vendor"], r["arm"], r["image_id"]), {})[int(r["rep"])] = g
    syn = {p["profile_id"]: p for p in RU.synthetic_profiles()}
    own = {(o["vendor"], o["image_id"]): o for o in read_requests(own_path)} if Path(own_path).exists() else {}
    rows, wrong = [], {}
    for (v, arm, iid), reps in by.items():
        if arm not in ("text_syn", "text_own"):
            continue
        want = syn[iid]["expected"] if arm == "text_syn" else own[(v, iid)]["rule_grade"]
        slots = [reps.get(i) for i in range(TEXT_REPEATS)]
        c = RU.classify_votes(slots)
        state = ("same as rule" if RU.matches_rule(c, want) else "split" if c["reason"] == "split" else
                 "too few usable" if c["reason"] == "too_few_valid" else "different answer")
        kind = "a number" if isinstance(want, int) else ("unresolved" if want == "cannot_assess" else str(want))
        src = syn[iid]["source"] if arm == "text_syn" else "own findings"
        rows.append({"vendor": v, "arm": arm, "source": src, "rule gives": kind, "voted": state, "calls same as rule": sum(g == want for g in slots), "calls": len(slots)})
        if arm == "text_syn" and state != "same as rule":
            wrong.setdefault(v, []).append(f"{iid}:{state}")
    d = pd.DataFrame(rows)
    lines.append("rule-following from written findings, voted over three repeats (rows: where the findings came from and what the rule gives):\n"
                 + pd.crosstab([d.vendor, d.source, d["rule gives"]], d.voted).to_string())
    pc = d.groupby(["vendor", "arm"]).agg(calls=("calls", "sum"), same_as_rule=("calls same as rule", "sum"))
    lines.append("the same, per single call:\n" + pc.to_string())
    lines.append("synthetic profiles not matched after voting: " + json.dumps({v: sorted(x) for v, x in sorted(wrong.items())}))
    fx = pd.DataFrame([{"vendor": v, "arm": arm, "usable repeats": sum(g is not None for g in reps.values())}
                       for (v, arm, iid), reps in by.items() if arm.startswith("text_ref")])
    if len(fx):
        lines.append("reference-arm stand-ins (inputs per arm, usable replies):\n" + fx.groupby(["vendor", "arm"])["usable repeats"].agg(["size", "sum"]).to_string())

    if til:
        tkey = pd.read_csv(E2E / f"key_e2e_tiles_{LL.TILE_SET}.csv").set_index("tile_id")
        t = pd.DataFrame([{"vendor": r["vendor"], "question": "appearance" if "appearance" in r["prompt_id"] else "label",
                           "lesion at centre": "yes" if tkey.loc[r["image_id"], "kind"] == "pos" else "no",
                           "answer": RU.norm_answer((reply_json(r) or {}).get("answer")) or "unusable"} for r in til if r.get("ok")])
        lines.append("centred tile answers (v3 tiles, new wording) by whether a lesion is at the centre:\n"
                     + pd.crosstab([t.vendor, t.question, t["lesion at centre"]], t.answer).to_string())
    return lines


def pilot3_report(vendors=None) -> str:
    """Counts only (synthetic findings, and 10 images that are not in the study)."""
    import pandas as pd
    til, txt = read_calls(E2E / "run3_tile"), read_calls(E2E / "run3_text")
    if not txt:
        return "no calls logged yet"
    vendors = vendors or sorted({r["vendor"] for r in txt})
    q = pilot3_queues(vendors)
    text_q = [t for k, v in q.items() if k != "tile" for t in v]
    lines = [f"{RUN_VERSION} | {RU.RULES_VERSION} | {LL.LIB_VERSION}"]
    lines.append("log against schedule, text: " + json.dumps({k: v for k, v in validate_log(text_q, E2E / "run3_text").items() if k != "examples"})
                 + " | tiles: " + json.dumps({k: v for k, v in validate_log(q["tile"], E2E / "run3_tile").items() if k != "examples"}))
    return "\n\n".join(_pilot_tables(lines, text_q + q["tile"], txt, til, [], E2E / "text_own_requests_p3.jsonl"))


# ---------------------------------------------------------------------------
# Open-weight model (Qwen) on the pilot images.  Run as a separate script on a GPU machine, exactly as in the
# companion study (vLLM, the pinned revision, the model's own sampling defaults); nothing leaves that machine.
# ---------------------------------------------------------------------------
# Runs handed to the engine at a time.  The engine itself keeps 32 replies going and starts the next as one ends, so a
# chunk larger than 32 stops one long reply from holding up 31 finished ones (in the pilot, chunk time tracked the
# longest reply, r = 0.99).  The log is written once per chunk, so a disconnect repeats at most one chunk.
QWEN_CHUNK = 256
QWEN_STAGE1, QWEN_STAGE2, QWEN_OWN = E2E / "runq_stage1", E2E / "runq_stage2", E2E / "text_own_requests_qwen.jsonl"


def qwen_pilot_queue(stage: int, tile_images=5) -> list:
    """Stage 1: every image question on the 10 pilot images, the pilot tiles, the synthetic findings and the
    reference-arm stand-ins.  Stage 2: the model's own findings from stage 1 as text."""
    import pandas as pd
    V = ["qwen"]
    if stage == 2:
        v1 = validate_log(qwen_pilot_queue(1, tile_images), QWEN_STAGE1)
        if not (v1["clean"] and v1["complete"]):
            raise RuntimeError(f"stage 1 is not finished ({v1['answered_tasks']} of {v1['scheduled']} runs answered, clean={v1['clean']}): "
                               "run stage 1 to the end before stage 2")
        if not QWEN_OWN.exists() or not read_requests(QWEN_OWN):      # also replaces an empty file left by an earlier failed attempt
            write_text_own_requests(QWEN_STAGE1, QWEN_OWN)
        q2 = text_queue(read_requests(QWEN_OWN), V, "text_own", stage=2)
        assert len(q2) == 10 * TEXT_REPEATS, len(q2)
        return q2
    reg = pd.read_csv(E2E / "registry.csv", dtype=str)
    tiles = pd.read_csv(E2E / f"key_e2e_tiles_{LL.TILE_SET}.csv", usecols=["tile_id", "image_id", "lesion"])
    keep = sorted(tiles.image_id.unique())[:tile_images]
    syn = synthetic_requests()
    fix = ([{**q, "variant": "ref"} for q in syn[:12]] + [{**q, "variant": "mask"} for q in syn[12:15]]
           + [{**q, "variant": "reread"} for q in syn[15:17]])
    tq = [{**t, "dataset": "tiles"} for t in tile_queue(tiles[tiles.image_id.isin(keep)], V, repeats=1)]   # own folder for the local runner
    q = image_queue(reg, V) + tq + text_queue(syn, V, "text_syn")
    for arm in ("text_ref", "text_ref_mask", "text_ref_reread"):
        q += text_queue(fix, V, arm)
    return sorted(q, key=lambda t: t["task_id"])


def qwen_engine_settings() -> None:
    """Engine memory settings only, as in the companion study; model, prompts and sampling are unchanged."""
    import vllm
    if getattr(vllm.LLM, "_leaf_light", False):
        return
    _LLM = vllm.LLM

    class _LLMLight(_LLM):
        _leaf_light = True

        def __init__(self, *a, **k):
            k.update(enforce_eager=True, max_num_seqs=32, gpu_memory_utilization=0.90)
            super().__init__(*a, **k)

    vllm.LLM = _LLMLight


def qwen_local_run(stage: int) -> dict:
    """Call only from a script with a main-module guard (vLLM starts its engine with 'spawn')."""
    qwen_engine_settings()
    rev = L.read_json(L.CONFIG / "qwen_revision.json")
    q = qwen_pilot_queue(stage)
    print(RUN_VERSION, "stage", stage, rev["model_id"], rev["revision"], len(q), "tasks", flush=True)
    return L.run_local(QWEN_STAGE1 if stage == 1 else QWEN_STAGE2, q, E2E / "images", rev["model_id"], rev["revision"],
                       image_dirs={"ddr": E2E / "images", "tiles": E2E / f"tiles_{LL.TILE_SET}"}, batch=QWEN_CHUNK)


def qwen_pilot_report() -> str:
    """Counts only (10 images that are not in the study, and synthetic findings)."""
    import pandas as pd
    s1, s2 = read_calls(QWEN_STAGE1), read_calls(QWEN_STAGE2)
    if not s1:
        return "no calls logged yet"
    q1 = qwen_pilot_queue(1)
    v1 = validate_log(q1, QWEN_STAGE1)
    q2 = qwen_pilot_queue(2) if (v1["clean"] and v1["complete"]) else []
    lines = [f"{RUN_VERSION} | {RU.RULES_VERSION} | {LL.LIB_VERSION} | served: {sorted({str(r.get('served_model')) for r in s1 + s2})}"]
    lines.append("log against schedule, stage 1: " + json.dumps({k: v for k, v in validate_log(q1, QWEN_STAGE1).items() if k != "examples"})
                 + (" | stage 2: " + json.dumps({k: v for k, v in validate_log(q2, QWEN_STAGE2).items() if k != "examples"}) if q2 else " | stage 2 not run yet"))
    allr = s1 + s2
    lines.append("replies with no end-of-reasoning tag (stopped at the output ceiling, unusable), by arm: "
                 + json.dumps(pd.Series([r["arm"] for r in allr if "</think>" not in (r.get("text") or "")]).value_counts().to_dict() if allr else {})
                 + " | finish reasons: " + json.dumps(pd.Series([str(r.get("finish_reason")) for r in allr]).value_counts().to_dict())
                 + " | median output tokens by arm: " + json.dumps(pd.DataFrame([{"arm": r["arm"], "n": (r.get("usage") or {}).get("completion_tokens")} for r in allr]).groupby("arm").n.median().round().to_dict()))
    key = pd.read_csv(E2E / "key_e2e.csv", dtype={"image_id": str}).set_index("image_id").grade
    img = [r for r in s1 if r["arm"] == "image"]
    rows = []
    for src in ("isolated", "bundled"):
        for o in own_findings(img, source=src):
            rows.append({"image": o["image_id"], "dataset grade": int(key[o["image_id"]]), src: str(o["rule_grade"])})
    if rows:
        d = pd.DataFrame(rows).groupby(["image", "dataset grade"]).first().reset_index()
        lines.append("rule on the model's own findings (isolated questions, bundled question) beside the dataset grade:\n" + d.to_string(index=False))
    txt = [r for r in allr if str(r["arm"]).startswith("text_")]
    return "\n\n".join(_pilot_tables(lines, q1 + q2, txt, [r for r in s1 if r["arm"] == "tile"], img, QWEN_OWN))



# ---------------------------------------------------------------------------
# Small helpers for the notebooks
# ---------------------------------------------------------------------------
async def probe(models: dict) -> dict:
    """One text-only call per vendor (no image): confirms the key, the identifier and the model served."""
    import httpx
    out = {}
    async with httpx.AsyncClient() as client:
        for v, m in models.items():
            res = await L.call_once(client, v, m, 'Reply with JSON only: {"ok": true}', None, L.get_api_key(v))
            out[v] = {"requested": m, "served": res.served_model, "ok": bool(res.ok), "error": None if res.ok else str(res.error)[:200]}
    return out


def planned_calls() -> dict:
    """Calls per model in the study run, from the registries now on Drive (no truth is read)."""
    import pandas as pd
    reg = study_registry()
    tiles = pd.read_csv(LL.SETS / f"tiles_registry_{LL.TILE_SET}.csv")
    n_ref = len(read_requests(TEXT_REF_REQUESTS)) if TEXT_REF_REQUESTS.exists() else 0     # primary, mask-only and second-read requests
    per = {"image": len(reg) * len(image_prompts()) * IMAGE_REPEATS, "tile": len(tiles) * 2 * TILE_REPEATS,
           "text_reference_findings": n_ref * TEXT_REPEATS, "text_own_findings": len(reg) * TEXT_REPEATS,
           "text_synthetic": len(RU.synthetic_profiles()) * TEXT_REPEATS}
    sus = LL.SETS / "registry_sustech.csv"
    per["exudate_check"] = (len(pd.read_csv(sus)) * 2 * IMAGE_REPEATS) if sus.exists() else 0
    return {"images": int(len(reg)), "by_tier": reg.tier.value_counts().to_dict(), "tiles": int(len(tiles)),
            "per_model": per, "per_model_total": sum(per.values()), "four_api_models_total": 4 * sum(per.values())}


BUILD_COUNTS = {"primary_requests": 231, "mask_requests": 15, "reread_requests": 10, "reread_images": 38, "core_idrid": 81, "core": 177, "label": 150,
                "tiles": 2048, "synthetic": 187, "exudate_check_images": 38, "per_model_total": 17425}


def check_reference_requests() -> dict:
    """The sealed request file must hold exactly: every primary text, and a mask-only or second-read text for
    exactly those images whose text differs from the primary, each equal to the text rebuilt from the keys.
    Raises on any difference; a variant reply may be replaced by the primary reply only after this passes."""
    ref = reference_findings()
    want = {(r.variant, r.image_id): r.text for r in ref.itertuples()}
    primary = {i: t for (v, i), t in want.items() if v == "ref"}
    need = {k: t for k, t in want.items() if k[0] == "ref" or t != primary[k[1]]}
    got = {(q.get("variant", "ref"), q["image_id"]): q["text"] for q in read_requests(TEXT_REF_REQUESTS)}
    problems = {"missing": sorted(map(str, set(need) - set(got)))[:10], "not_expected": sorted(map(str, set(got) - set(need)))[:10],
                "text_differs": sorted(str(k) for k in set(need) & set(got) if need[k] != got[k])[:10]}
    if any(problems.values()) or len(read_requests(TEXT_REF_REQUESTS)) != len(got):
        raise RuntimeError(f"sealed reference requests do not match the keys: {problems}")
    n = {v: sum(1 for k in got if k[0] == v) for v in ("ref", "mask", "reread")}
    return {"requests": n, "reread_images": int((ref.variant == "reread").sum()), "sha256": L.sha256_file(TEXT_REF_REQUESTS)}


def check_build_counts() -> dict:
    """Asserts the counts of the build registered for this study (BUILD_COUNTS)."""
    import pandas as pd
    c, p, reg = check_reference_requests(), planned_calls(), study_registry()
    got = {"primary_requests": c["requests"]["ref"], "mask_requests": c["requests"]["mask"], "reread_requests": c["requests"]["reread"],
           "reread_images": c["reread_images"], "core_idrid": int(((reg.tier == "core") & (reg.dataset == "idrid")).sum()),
           "core": int((reg.tier == "core").sum()), "label": int((reg.tier == "label").sum()), "tiles": p["tiles"],
           "synthetic": len(RU.synthetic_profiles()), "exudate_check_images": p["per_model"]["exudate_check"] // (2 * IMAGE_REPEATS),
           "per_model_total": p["per_model_total"]}
    assert got == BUILD_COUNTS, {k: (got[k], BUILD_COUNTS[k]) for k in got if got[k] != BUILD_COUNTS[k]}
    return got
