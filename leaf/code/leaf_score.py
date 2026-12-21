"""leaf_score.py: scoring for the leaf study.  Version 0.3.1.

Two layers:
  * statistics on plain tables (no Drive, no keys): exact paired test, Holm, the paired outcome table,
    its decomposition and bounds, leaf attribution of image-workflow failures, the block permutation
    test for unanimous error, leaf accuracy, tile accuracy.  These are unit-tested on synthetic data.
  * build_tables(): joins frozen replies to the sealed keys and calls the statistics.  It is run once,
    after the response files are frozen and their hashes committed.
"""
from __future__ import annotations

import itertools
import random
from math import comb

import leaf_rules as RU

SCORE_VERSION = "leaf-score-0.3.1"
SEED = 20261220
N_PERM = 10000
N_BOOT = 2000
STATES = ["correct", "wrong", "unresolved", "ungradable", "invalid"]
MASK_LEAVES = ["ma", "he", "ex", "se"]
READER_LEAVES = ["vb2", "irma", "nv", "prh"]
SIZE_BINS = [(0, 10, "under 10"), (10, 50, "10 to under 50"), (50, float("inf"), "50 or more")]     # largest lesion, square pixels in the prepared image; lower edge included
PANEL = ("anthropic", "google", "openai", "xai")                    # the registered panel; all four are required
HIGH_TRIGGERS = ["he_4q", "vb2", "irma", "nv", "prh"]
REQUIRED_ARMS = ("image", "text_ref", "text_own", "text_syn")       # a registered comparison needs every one of these from every panel model
CONTRAST_THRESHOLDS = {"dark": {"threshold": 0.0414}, "bright": {"threshold": 0.0958}}   # fixed from pilot crops on 20 Dec 2026 (notebook 08); contrast strictly above is "above"
EXTENT_BINS = [(0, 8, "under 8"), (8, 16, "8 to under 16"), (16, 32, "16 to under 32"), (32, 64, "32 to under 64"), (64, float("inf"), "64 or more")]   # lesion diameter, pixels as sent


def agreement(a_state, a_reason, b_state, b_reason) -> str:
    """How two voted answers to the same question relate.  Only two valid winners can match; a pair of
    technical failures or splits is never an agreement."""
    tech = {"too_few_valid", "split"}
    if a_reason in tech or b_reason in tech:
        return "split" if "split" in (a_reason, b_reason) and "too_few_valid" not in (a_reason, b_reason) else "too few valid replies"
    if a_state == "cannot_assess" or b_state == "cannot_assess":
        return "both abstained" if a_state == b_state else "one abstained"
    return "same definite answer" if a_state == b_state else "different definite answers"


def repair_summary(records) -> dict:
    """records: list of (ungrouped attribute result, grouped attribute result).  One summary for a set of images."""
    A = {"images": len(records), "failures": 0, "smallest_fix_size": {}, "smallest_fix_size_he_as_one_question": {}, "tied": 0, "in_any_smallest_fix": {},
         "in_every_smallest_fix": {}, "weight_units": {}, "repair_sets": {}, "grade_correct_images": 0, "grade_correct_with_a_discordant_finding": 0,
         "discordant_findings_in_grade_correct_images": {}}
    for a, g in records:
        lab = lambda k: f"{k} | {KIND_WORDS[a['kinds'][k]]}"
        if not a["failed"]:
            A["grade_correct_images"] += 1
            A["grade_correct_with_a_discordant_finding"] += a["n_discordant"] > 0
            for k in a["kinds"]:
                A["discordant_findings_in_grade_correct_images"][lab(k)] = A["discordant_findings_in_grade_correct_images"].get(lab(k), 0) + 1
            continue
        A["failures"] += 1
        for name, val in (("smallest_fix_size", a["size"]), ("smallest_fix_size_he_as_one_question", g["size"])):
            A[name][str(val)] = A[name].get(str(val), 0) + 1
        A["tied"] += len(a["minimal_sets"]) > 1
        for k in a["union"]:
            A["in_any_smallest_fix"][lab(k)] = A["in_any_smallest_fix"].get(lab(k), 0) + 1
        for k in a["intersection"]:
            A["in_every_smallest_fix"][lab(k)] = A["in_every_smallest_fix"].get(lab(k), 0) + 1
        for k, w in a["weights"].items():
            A["weight_units"][lab(k)] = A["weight_units"].get(lab(k), 0.0) + w
        rs = " OR ".join("+".join(st) for st in a["minimal_sets"]) or "none found"
        A["repair_sets"][rs] = A["repair_sets"].get(rs, 0) + 1
    A["weighted_share"] = {k: round(w / A["failures"], 4) for k, w in A["weight_units"].items()} if A["failures"] else {}
    A["weight_units"] = {k: round(w, 4) for k, w in A["weight_units"].items()}
    for name in ("in_any_smallest_fix", "in_every_smallest_fix", "weight_units", "weighted_share", "repair_sets", "discordant_findings_in_grade_correct_images"):
        A[name] = dict(sorted(A[name].items(), key=lambda kv: -kv[1]))
    return A
KIND_WORDS = {"false_present": "model positive, reference negative", "false_absent": "model negative, reference positive", "unresolved": "model unresolved"}


# ---------------------------------------------------------------------------
# Paired comparison of two workflows (H1)
# ---------------------------------------------------------------------------
def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact p-value for b image-only failures against c text-only failures:
    twice the smaller binomial tail at one half, capped at one."""
    m = b + c
    if m == 0:
        return 1.0
    tail = sum(comb(m, k) for k in range(0, min(b, c) + 1)) / 2 ** m
    return min(1.0, 2 * tail)


def holm(pvals: dict) -> dict:
    """Holm-adjusted p-values, keyed like the input."""
    order = sorted(pvals, key=lambda k: pvals[k])
    out, running, m = {}, 0.0, len(order)
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def paired_summary(image_states, text_states) -> dict:
    """image_states and text_states: equal-length lists of outcome states, one pair per image.
    Failure is any state other than "correct"."""
    assert len(image_states) == len(text_states)
    n = len(image_states)
    table = {a: {b: 0 for b in STATES} for a in STATES}
    for a, b in zip(image_states, text_states):
        table[a][b] += 1
    fi, ft = [s != "correct" for s in image_states], [s != "correct" for s in text_states]
    b = sum(x and not y for x, y in zip(fi, ft))           # image workflow fails, text workflow does not
    c = sum(y and not x for x, y in zip(fi, ft))
    wrong_i, wrong_t = image_states.count("wrong"), text_states.count("wrong")
    non_i, non_t = sum(fi) - wrong_i, sum(ft) - wrong_t
    both_num = [(a, t) for a, t in zip(image_states, text_states) if a in ("correct", "wrong") and t in ("correct", "wrong")]
    un_i, un_t = image_states.count("unresolved"), text_states.count("unresolved")
    lo = (sum(fi) - un_i) - sum(ft)             # every unresolved image-workflow result counted correct, unresolved text results stay failures
    hi = sum(fi) - (sum(ft) - un_t)             # the reverse; ungradable and invalid results are failures in both
    return {"n": n, "table": table, "image_fail": sum(fi), "text_fail": sum(ft), "image_only_fail": b, "text_only_fail": c,
            "difference": (sum(fi) - sum(ft)) / n if n else float("nan"), "p_exact": exact_mcnemar(b, c),
            "difference_wrong_number": (wrong_i - wrong_t) / n if n else float("nan"),
            "difference_non_answer": (non_i - non_t) / n if n else float("nan"),
            "image_numeric": sum(a in ("correct", "wrong") for a in image_states), "text_numeric": sum(t in ("correct", "wrong") for t in text_states),
            "both_numeric": len(both_num), "both_numeric_image_wrong": sum(a == "wrong" for a, _ in both_num),
            "both_numeric_text_wrong": sum(t == "wrong" for _, t in both_num),
            "states_image": {k: image_states.count(k) for k in STATES}, "states_text": {k: text_states.count(k) for k in STATES},
            "bound_unresolved_low": lo / n if n else float("nan"), "bound_unresolved_high": hi / n if n else float("nan")}


def pattern_weighted(image_states, text_states, texts) -> dict:
    """Each distinct text input counts once: the paired difference is averaged within a text, then across
    texts; text success is the mean of within-text success rates."""
    g = {}
    for a, t, x in zip(image_states, text_states, texts):
        g.setdefault(x, []).append(((a != "correct") - (t != "correct"), t == "correct"))
    n = len(g)
    return {"distinct_texts": n, "largest_share": round(max(len(v) for v in g.values()) / len(texts), 3) if texts else None,
            "difference": sum(sum(d for d, _ in v) / len(v) for v in g.values()) / n if n else float("nan"),
            "text_success": sum(sum(c for _, c in v) / len(v) for v in g.values()) / n if n else float("nan")}


def bootstrap_difference(image_states, text_states, strata, n_boot=N_BOOT, seed=SEED):
    """95% percentile interval for the failure-rate difference, resampling images within strata."""
    rng = random.Random(seed)
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    d = [(a != "correct") - (t != "correct") for a, t in zip(image_states, text_states)]
    n, vals = len(d), []
    for _ in range(n_boot):
        tot = 0
        for idx in groups.values():
            tot += sum(d[rng.choice(idx)] for _ in idx)
        vals.append(tot / n)
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


# ---------------------------------------------------------------------------
# Which leaves account for an image-workflow failure
# ---------------------------------------------------------------------------
def attribute(model_leaves: dict, model_gradable: str, ref_leaves: dict, ref_gradable: str = "present", grouped: bool = False) -> dict:
    """A minimum rule-input repair analysis for one image: the smallest sets of the model's findings that, set
    to the reference value, make the rule return the reference grade.  It measures distance to the grade in
    this representation; it does not say why a model failed or how many separate visual mistakes it made.
    grouped=True counts haemorrhage presence and the more-than-20 criterion as one item (they come from one
    question).  "gradable" is treated as one more finding.  Returns failed, minimal_sets, size, kinds, and for
    ties: union, intersection and weights (one unit per failed image, shared equally among the tied sets and
    then among the members of each set; a convention, labelled as such)."""
    target = RU.rule_grade(ref_leaves, ref_gradable)["grade"]
    diff = [k for k in RU.RULE_LEAVES if model_leaves.get(k) != ref_leaves.get(k)]
    if model_gradable != ref_gradable:
        diff.append("gradable")
    val = lambda k: model_gradable if k == "gradable" else model_leaves.get(k)
    kind = {k: ("unresolved" if val(k) in ("cannot_assess", "unknown", None) else "false_present" if val(k) == "present" else "false_absent") for k in diff}
    name = (lambda k: "he_question" if k in ("he", "he_4q") else k) if grouped else (lambda k: k)
    items = list(dict.fromkeys(name(k) for k in diff))

    def grade_with(fix):
        lv = {k: (ref_leaves[k] if name(k) in fix else model_leaves.get(k, "cannot_assess")) for k in RU.RULE_LEAVES}
        if lv["he"] == "absent" and lv["he_4q"] == "present":
            return None                                    # a partial correction that contradicts itself
        return RU.rule_grade(lv, ref_gradable if "gradable" in fix else model_gradable)["grade"]
    base = {"kinds": kind, "n_discordant": len(diff)}
    if grade_with(()) == target:
        return {"failed": False, "minimal_sets": [], "size": 0, "union": [], "intersection": [], "weights": {}, **base}
    for size in range(1, len(items) + 1):
        sets = [list(x) for x in itertools.combinations(items, size) if grade_with(x) == target]
        if sets:
            w = {}
            for st in sets:
                for k in st:
                    w[k] = w.get(k, 0.0) + 1.0 / len(sets) / len(st)
            return {"failed": True, "minimal_sets": sets, "size": size, "union": sorted({k for st in sets for k in st}),
                    "intersection": sorted(set(sets[0]).intersection(*sets[1:])), "weights": w, **base}
    return {"failed": True, "minimal_sets": [], "size": None, "union": [], "intersection": [], "weights": {}, **base}


# ---------------------------------------------------------------------------
# Unanimous error across models (H2)
# ---------------------------------------------------------------------------
def unanimous_test(errors: dict, strata: list, truth: list, n_perm=N_PERM, seed=SEED) -> dict:
    """errors: {model: [per image: tuple of 0/1 for each mask leaf]} (1 = definite wrong answer).
    strata: per image stratum label (dataset and four-leaf truth pattern).  truth: per image tuple of 0/1.
    Statistic: image-leaf pairs on which every model is in error.  Null: each model's whole answer vector is
    permuted among the images of its stratum, independently per model.  Expected count under independence of
    models given the stratum margins: sum over strata and leaves of n times the product of error fractions."""
    models = sorted(errors)
    n, L = len(strata), len(truth[0])
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)

    def stat(E):
        return sum(all(E[m][i][j] for m in models) for i in range(n) for j in range(L))
    obs = stat(errors)
    by = {"miss": {"at_risk": 0, "observed": 0, "expected": 0.0}, "false_alarm": {"at_risk": 0, "observed": 0, "expected": 0.0}}
    for s, idx in groups.items():
        for j in range(L):
            side = "miss" if truth[idx[0]][j] else "false_alarm"
            prod = 1.0
            for m in models:
                prod *= sum(errors[m][i][j] for i in idx) / len(idx)
            by[side]["at_risk"] += len(idx)
            by[side]["expected"] += len(idx) * prod
            by[side]["observed"] += sum(all(errors[m][i][j] for m in models) for i in idx)
    fixed = [i for idx in groups.values() if len(idx) == 1 for i in idx]
    rng, ge, null = random.Random(seed), 0, []
    for _ in range(n_perm):
        E = {}
        for m in models:
            col = list(errors[m])
            for idx in groups.values():
                vals = [errors[m][i] for i in idx]
                rng.shuffle(vals)
                for i, v in zip(idx, vals):
                    col[i] = v
            E[m] = col
        null.append(stat(E))
        ge += null[-1] >= obs
    null.sort()
    for v in by.values():
        v["excess"] = round(v["observed"] - v["expected"], 3)
    expected = by["miss"]["expected"] + by["false_alarm"]["expected"]
    return {"models": models, "n_images": n, "pairs": n * L, "observed": obs, "expected": round(expected, 3),
            "excess": round(obs - expected, 3), "ratio": round(obs / expected, 3) if expected > 0 else None,
            "p_upper": (1 + ge) / (n_perm + 1), "n_perm": n_perm, "seed": seed,
            "strata": len(groups), "strata_with_more_than_one_image": sum(len(v) > 1 for v in groups.values()),
            "images_in_single_image_strata": len(fixed),
            "observed_in_single_image_strata": sum(all(errors[m][i][j] for m in models) for i in fixed for j in range(L)),
            "null_mean": round(sum(null) / len(null), 3) if null else None,
            "null_quantiles": {q: null[min(int(q * len(null)), len(null) - 1)] for q in (0.5, 0.95, 0.99)} if null else None,
            "by_truth": {k: {**v, "expected": round(v["expected"], 3)} for k, v in by.items()}}


def refined_excess(errors: dict, cells: list, image_of: list, strata_of_image: dict, n_boot: int = 300, seed: int = SEED) -> dict:
    """Observed minus expected unanimous error with the expectation computed inside finer cells (one label per
    image-leaf pair: dataset, truth pattern, leaf and lesion-size bin).  Interval: images resampled within
    their dataset-and-truth stratum, expectation recomputed each time.  Exploratory."""
    models = sorted(errors)

    def calc(pairs):
        g = {}
        for x in pairs:
            g.setdefault(cells[x], []).append(x)
        obs = sum(all(errors[m][x] for m in models) for x in pairs)
        exp = 0.0
        for idx in g.values():
            p = 1.0
            for m in models:
                p *= sum(errors[m][x] for x in idx) / len(idx)
            exp += len(idx) * p
        return obs, exp
    allp = list(range(len(cells)))
    obs, exp = calc(allp)
    by_img = {}
    for x, i in enumerate(image_of):
        by_img.setdefault(i, []).append(x)
    by_str = {}
    for i, sname in strata_of_image.items():
        by_str.setdefault(sname, []).append(i)
    rng, vals = random.Random(seed), []
    for _ in range(n_boot):
        pairs = [x for imgs in by_str.values() for _ in imgs for x in by_img[rng.choice(imgs)]]
        o, e = calc(pairs)
        vals.append(o - e)
    vals.sort()
    return {"cells": len(set(cells)), "observed": obs, "expected": round(exp, 3), "excess": round(obs - exp, 3),
            "ci95": [round(vals[int(0.025 * n_boot)], 3), round(vals[int(0.975 * n_boot) - 1], 3)] if vals else None}


def phi(x, y):
    """Phi coefficient of two 0/1 lists, or None when a margin is empty."""
    n = len(x)
    a = sum(p and q for p, q in zip(x, y)); b = sum(x) - a; c = sum(y) - a; d = n - a - b - c
    den = ((a + b) * (c + d) * (a + c) * (b + d)) ** 0.5
    return round((a * d - b * c) / den, 3) if den else None


# ---------------------------------------------------------------------------
# Leaf accuracy and tiles
# ---------------------------------------------------------------------------
def leaf_accuracy(answers, truths) -> dict:
    """answers: voted states (present, absent, cannot_assess); truths: 0/1.  Sensitivity and specificity over
    all lesion-present and all lesion-absent images, the same among definite answers, and coverage."""
    out = {}
    for name, t, right in (("present", 1, "present"), ("absent", 0, "absent")):
        sel = [a for a, tr in zip(answers, truths) if int(tr) == t]
        definite = [a for a in sel if a in ("present", "absent")]
        out[name] = {"n": len(sel), "correct": sel.count(right), "definite": len(definite),
                     "rate_all": round(sel.count(right) / len(sel), 3) if sel else None,
                     "rate_definite": round(definite.count(right) / len(definite), 3) if definite else None,
                     "coverage": round(len(definite) / len(sel), 3) if sel else None}
    return out


def balanced_accuracy(pos_answers, neg_answers) -> dict:
    """Lesion-centred crops answered present and lesion-free crops answered absent; anything else is not correct."""
    sp = pos_answers.count("present") / len(pos_answers) if pos_answers else None
    sn = neg_answers.count("absent") / len(neg_answers) if neg_answers else None
    cov = (sum(a in ("present", "absent") for a in pos_answers + neg_answers) / len(pos_answers + neg_answers)) if pos_answers or neg_answers else None
    return {"n_pos": len(pos_answers), "n_neg": len(neg_answers), "present_on_lesion": sp, "absent_on_lesion_free": sn,
            "balanced_accuracy": None if sp is None or sn is None else round((sp + sn) / 2, 3), "coverage": None if cov is None else round(cov, 3)}


# ---------------------------------------------------------------------------
# Tiles: appearance truth from pixels
# ---------------------------------------------------------------------------
def tile_contrast(row, kind: str) -> float:
    """Contrast of the central patch against its ring on native pixels, green channel: positive when the patch
    is darker (kind "dark") or brighter (kind "bright") than the ring."""
    p, r = float(row["native_patch_g"]), float(row["native_ring_g"])
    if p < 0 or r <= 0:
        return float("nan")
    return (r - p) / r if kind == "dark" else (p - r) / r


def tile_contrast_thresholds(pilot_tile_key) -> dict:
    """Fixed from crops that are not in the study: for each kind, the midpoint between the median contrast of
    lesion-centred ladders and of lesion-free ladders (one value per ladder; contrast is a native measurement)."""
    import statistics
    out = {}
    one = pilot_tile_key.drop_duplicates(["ladder", "kind"])
    for kind in ("dark", "bright"):
        d = one[one.lesion.map(RU.TILE_APPEARANCE_KIND) == kind]
        pos = [tile_contrast(r, kind) for _, r in d[d.kind == "pos"].iterrows()]
        neg = [tile_contrast(r, kind) for _, r in d[d.kind == "neg"].iterrows()]
        pos, neg = [x for x in pos if x == x], [x for x in neg if x == x]
        out[kind] = {"threshold": round((statistics.median(pos) + statistics.median(neg)) / 2, 4) if pos and neg else None,
                     "ladders_with_lesion": len(pos), "ladders_without": len(neg)}
    return out


# ---------------------------------------------------------------------------
# Join frozen replies to the sealed keys (run once, after the freeze and after validate_log is clean)
# ---------------------------------------------------------------------------
def _kappa(a, b, c, d):
    n = a + b + c + d
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n ** 2
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def build_tables(image_run, text_run, tile_run=None, allow_partial=False, n_perm=N_PERM, n_boot=N_BOOT, contrast_thresholds=CONTRAST_THRESHOLDS, exclude_vendors=()) -> dict:
    """Everything the registered analyses need, as plain dicts.  Reads the sealed keys.  Every denominator is
    the schedule: an image, repeat or profile with no usable reply is counted, never dropped."""
    import pandas as pd
    import leaf_lib as LL
    import leaf_run as RN
    img = [r for r in RN.read_calls(image_run) if r["vendor"] not in exclude_vendors and r.get("arm") == "image"]
    txt = [r for r in RN.read_calls(text_run) if r["vendor"] not in exclude_vendors]
    R = RN.TEXT_REPEATS
    request_check = RN.check_reference_requests()          # raises unless the sealed requests equal the texts rebuilt from the keys
    ref = {v: d.set_index("image_id") for v, d in RN.reference_findings().groupby("variant")}
    P = ref["ref"]
    core, label = [i for i in P.index if P.tier[i] == "core"], [i for i in P.index if P.tier[i] == "label"]
    requested = {(q.get("variant", "ref"), q["image_id"]) for q in RN.read_requests(RN.TEXT_REF_REQUESTS)}
    own_i = {(o["vendor"], o["image_id"]): o for o in RN.own_findings(img)}
    own_b = {(o["vendor"], o["image_id"]): o for o in RN.own_findings(img, source="bundled")}
    logged = sorted({v for v, _ in own_i})
    arms_seen = {(r["vendor"], r["arm"]) for r in txt} | {(v, "image") for v in logged}
    arms_missing = sorted(f"{v}|{a}" for v in PANEL for a in REQUIRED_ARMS if (v, a) not in arms_seen)
    missing = sorted({x.split("|")[0] for x in arms_missing} | set(exclude_vendors) & set(PANEL))
    if (missing or arms_missing) and not allow_partial:
        raise RuntimeError(f"registered run incomplete: no replies at all for {arms_missing} (allow_partial=True reports what exists, labelled as not registered)")
    panel, vendors = [v for v in PANEL if v in logged], [v for v in PANEL if v in logged] + [v for v in logged if v not in PANEL]
    EMPTY = RN.empty_findings()
    tv = {}
    for r in txt:
        g = RU.norm_text_grade((RN.reply_json(r) or {}).get("grade")) if r.get("ok") else None
        tv.setdefault((r["arm"], r["vendor"], r["image_id"]), {})[int(r["rep"])] = g

    def tvote(arm, v, i):
        return RU.classify_votes([tv.get((arm, v, i), {}).get(k) for k in range(R)])

    def image_result(src, v, i, table, mask=False):
        o = src.get((v, i), EMPTY)
        lv = dict(o["leaves"])
        if mask:
            lv.update({k: "absent" for k in READER_LEAVES})
        res, target = RU.rule_grade(lv, o["gradable"]), int(table.ref_grade[i])
        state, reason = RU.outcome(res["grade"], target), "numeric"
        if state == "unresolved":
            unk = [o["reasons"][k] for k in RU.RULE_LEAVES if lv[k] == "cannot_assess"] + ([o["gradable_reason"]] if o["gradable"] == "unknown" else [])
            if unk and all(u == "too_few_valid" for u in unk):
                state, reason = "invalid", "too_few_valid"          # nothing usable came back: a technical failure, not an abstention
            else:
                reason = "+".join(sorted(set(unk)))
        elif state != "correct" and state != "wrong":
            reason = state
        return {"state": state, "reason": reason, "grade": res["grade"], "in_set": target in res["possible"], "set_size": len(res["possible"])}

    def text_result(variant, v, i, table):
        arm = {"ref": "text_ref", "mask": "text_ref_mask", "reread": "text_ref_reread"}[variant]
        if variant != "ref" and (variant, i) not in requested:
            arm = "text_ref"                                        # the variant's text is identical to the primary text, so one request serves both
        c = tvote(arm, v, i)
        st = RU.vote_outcome(c, int(table.ref_grade[i]))
        return {"state": st, "reason": "answered ungradable" if st == "ungradable" else "answered cannot determine" if c["reason"] == "abstained" else c["reason"], "grade": c["grade"]}

    def compare(v, ids, variant="ref", src=None, mask=False):
        table = ref[variant]
        I = [image_result(src or own_i, v, i, table, mask) for i in ids]
        T = [text_result(variant, v, i, table) for i in ids]
        s = paired_summary([x["state"] for x in I], [x["state"] for x in T])
        s["reasons_image"] = pd.Series([x["reason"] for x in I if x["state"] != "correct" and x["state"] != "wrong"]).value_counts().to_dict() if ids else {}
        s["reasons_text"] = pd.Series([x["reason"] for x in T if x["state"] != "correct" and x["state"] != "wrong"]).value_counts().to_dict() if ids else {}
        un = [x for x in I if x["state"] == "unresolved"]
        s["unresolved_image_reference_in_possible_set"] = sum(x["in_set"] for x in un)
        s["unresolved_image_set_sizes"] = pd.Series([x["set_size"] for x in un]).value_counts().sort_index().to_dict() if un else {}
        s["ci95"] = list(bootstrap_difference([x["state"] for x in I], [x["state"] for x in T], strata_for(ids, table), n_boot)) if ids else None
        return s, I, T

    def strata_for(ids, table):
        return [f"{P.dataset[i]}|{P.tier[i]}|{int(table.ref_grade[i])}" for i in ids]

    key = pd.read_csv(LL.KEY_DIR / "key_leaf.csv", dtype={"image_id": str}).set_index("image_id")
    lab_key = pd.read_csv(LL.KEY_DIR / "key_label.csv", dtype={"image_id": str}).set_index("image_id")
    dr6 = {i for i in key.index if "in_dr6" in key.columns and int(key.in_dr6[i]) == 1} | {i for i in lab_key.index if int(lab_key.in_dr6[i]) == 1}
    out = {"version": SCORE_VERSION, "rules": RU.RULES_VERSION, "panel": panel, "panel_complete": not missing, "other_models": [v for v in vendors if v not in PANEL],
           "arms_missing": arms_missing, "excluded_vendors": sorted(exclude_vendors), "reference_requests": request_check,
           "n": {"core": len(core), "label": len(label), "core_in_dr6": len([i for i in core if i in dr6]), "label_in_dr6": len([i for i in label if i in dr6]),
                 "distinct_texts_core": int(P.loc[core].text.nunique()), "distinct_texts_label": int(P.loc[label].text.nunique()) if label else 0}}
    for k in ("h1_primary", "h1_label_tier", "h1_pooled", "h1_sensitivity", "isolated_vs_bundled", "vote_order", "direct", "direct_by_workflow",
              "two_by_two", "attribution", "leaf", "quarters", "synthetic"):
        out[k] = {}
    syn = {p["profile_id"]: p for p in RU.synthetic_profiles()}
    p_primary, p_label = {}, {}
    for v in vendors:
        # ---- H1: core images are the primary cohort; the label tier is a separate test; the pooled set is secondary
        s, I, T = compare(v, core)
        out["h1_primary"][v] = s
        sl, IL, TL = compare(v, label)
        out["h1_label_tier"][v] = sl
        sp, _, _ = compare(v, core + label)
        sp["weights"] = {"core": len(core) / len(core + label), "label": len(label) / len(core + label)}
        out["h1_pooled"][v] = sp
        if v in PANEL:
            p_primary[v], p_label[v] = s["p_exact"], sl["p_exact"]

        sens = {}
        sens["mask_only_rule"] = compare(v, core, "mask", mask=True)[0]
        if "reread" in ref:
            rr = [i for i in core if i in ref["reread"].index]
            s2, I2, T2 = compare(v, rr, "reread")
            s1, I1, T1 = compare(v, rr)
            sens["second_read"], sens["first_read_same_images"] = s2, s1
            d1 = [(a["state"] != "correct") - (t["state"] != "correct") for a, t in zip(I1, T1)]
            d2 = [(a["state"] != "correct") - (t["state"] != "correct") for a, t in zip(I2, T2)]
            sens["range_over_the_two_reads"] = {"n": len(rr), "low": sum(map(min, d1, d2)) / len(rr) if rr else None, "high": sum(map(max, d1, d2)) / len(rr) if rr else None,
                                                "reference_grade_changed": sum(int(P.ref_grade[i]) != int(ref["reread"].ref_grade[i]) for i in rr)}
        sens["without_dr6_images"] = compare(v, [i for i in core if i not in dr6])[0]
        sens["label_without_dr6_images"] = compare(v, [i for i in label if i not in dr6])[0]
        sb, IB, _ = compare(v, core, src=own_b)
        sens["bundled_question"] = sb
        sens["each_distinct_text_once_core"] = pattern_weighted([x["state"] for x in I], [x["state"] for x in T], [P.text[i] for i in core])
        sens["each_distinct_text_once_label"] = pattern_weighted([x["state"] for x in IL], [x["state"] for x in TL], [P.text[i] for i in label]) if label else None
        out["h1_sensitivity"][v] = sens

        # ---- isolated against bundled questions (core images)
        fi, fb = [x["state"] != "correct" for x in I], [x["state"] != "correct" for x in IB]
        io, bo = sum(a and not b for a, b in zip(fi, fb)), sum(b and not a for a, b in zip(fi, fb))
        trans, trig, agree = {}, {}, {}
        for x, y in zip(I, IB):
            kk = f"{x['grade']}->{y['grade']}"
            trans[kk] = trans.get(kk, 0) + 1
        for k in RU.RULE_LEAVES:
            oa, ob = [own_i.get((v, i), EMPTY) for i in core], [own_b.get((v, i), EMPTY) for i in core]
            cat = [agreement(x["leaves"][k], x["reasons"][k], y["leaves"][k], y["reasons"][k]) for x, y in zip(oa, ob)]
            agree[k] = {c: cat.count(c) for c in ("same definite answer", "different definite answers", "both abstained", "one abstained", "split", "too few valid replies")}
            agree[k]["scheduled"] = len(core)
            if k in HIGH_TRIGGERS:
                trig[k] = {"isolated_present": sum(x["leaves"][k] == "present" for x in oa), "bundled_present": sum(x["leaves"][k] == "present" for x in ob),
                           "reference_present": int((P.loc[core, k] == "present").sum())}
        rng_ = random.Random(SEED)
        d_ = [int(a) - int(b) for a, b in zip(fi, fb)]
        st_ = {}
        for x, sname in enumerate(strata_for(core, P)):
            st_.setdefault(sname, []).append(x)
        bs = sorted(sum(d_[rng_.choice(idx)] for idx in st_.values() for _ in idx) / len(core) for _ in range(n_boot)) if core else []
        out["isolated_vs_bundled"][v] = {"n": len(core), "isolated_fail": sum(fi), "bundled_fail": sum(fb), "isolated_only_fail": io, "bundled_only_fail": bo,
                                         "difference_isolated_minus_bundled": (sum(fi) - sum(fb)) / len(core) if core else None,
                                         "ci95": [bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1]] if bs else None,
                                         "rule_grade_isolated_to_bundled": dict(sorted(trans.items())), "high_grade_triggers": trig, "leaf_agreement": agree}
        allids = core + label
        vo = {}
        for i in allids:
            o = own_i.get((v, i), EMPTY)
            c = o["rule_then_vote"]
            g1 = o["rule_grade"]
            tech1 = g1 == "cannot_assess" and all(o["reasons"][k] == "too_few_valid" for k in RU.RULE_LEAVES if o["leaves"][k] == "cannot_assess")
            if tech1 or c["reason"] == "too_few_valid":
                kk = "too few valid replies"
            elif c["reason"] == "split":
                kk = "repeat grades split"
            elif g1 == c["grade"]:
                kk = "same number" if isinstance(g1, int) else f"both {g1}"
            else:
                kk = "different"
            vo[kk] = vo.get(kk, 0) + 1
        out["vote_order"][v] = {"scheduled": len(allids), **dict(sorted(vo.items()))}

        # ---- direct grade
        dm, dx = {"core": {}, "label": {}}, {}
        for i, a, t in zip(core + label, I + IL, T + TL):
            c = own_i.get((v, i), EMPTY)["direct_vote"]
            g = None if c["grade"] is None else (int(c["grade"]) if str(c["grade"]).isdigit() else c["grade"])
            ds = "unresolved" if c["reason"] == "split" else "invalid" if g is None else RU.outcome(g, int(P.ref_grade[i]))
            kk = f"{int(P.ref_grade[i])}->{g if g is not None else c['reason']}"
            dm[P.tier[i]][kk] = dm[P.tier[i]].get(kk, 0) + 1
            kk = f"direct {ds} | image {a['state']} | text {t['state']}"
            dx[kk] = dx.get(kk, 0) + 1
        out["direct"][v] = {t_: dict(sorted(m.items())) for t_, m in dm.items()}
        out["direct_by_workflow"][v] = dict(sorted(dx.items()))

        # ---- the model as grader of its own findings
        tb = {}
        intro = fixed = risk_i = risk_c = 0
        unk = {}
        for i in allids:
            o = own_i.get((v, i), EMPTY)
            c = tvote("text_own", v, i)
            rule, target = o["rule_grade"], int(P.ref_grade[i])
            kind = "a number" if isinstance(rule, int) else ("unresolved" if rule == "cannot_assess" else str(rule))
            cap = "more than three unknowns" if o.get("n_unknown", 0) > 3 else "up to three unknowns"
            d = tb.setdefault(f"{kind} | {cap}", {"n": 0, "same_as_rule": 0, "different": 0, "split": 0, "too_few_usable": 0})
            d["n"] += 1
            d["same_as_rule" if RU.matches_rule(c, rule) else "split" if c["reason"] == "split" else "too_few_usable" if c["reason"] == "too_few_valid" else "different"] += 1
            unk[o.get("n_unknown", 0)] = unk.get(o.get("n_unknown", 0), 0) + 1
            if rule == target:
                risk_i += 1; intro += c["grade"] != target
            else:
                risk_c += 1; fixed += c["grade"] == target
        out["two_by_two"][v] = {"by_rule_output": tb, "rule_correct_images": risk_i, "errors_introduced_by_model": intro,
                                "rule_incorrect_images": risk_c, "errors_corrected_by_model": fixed, "unknown_findings_per_image": dict(sorted(unk.items()))}

        # ---- minimum repair of image-workflow failures, overall and by tier and reference grade
        recs = {}
        for i in allids:
            o = own_i.get((v, i), EMPTY)
            refl = {k: P.loc[i, k] for k in RU.RULE_LEAVES}
            pair = (attribute(o["leaves"], o["gradable"], refl, P.gradable[i]), attribute(o["leaves"], o["gradable"], refl, P.gradable[i], grouped=True))
            for name in ("all", f"{P.tier[i]}", f"{P.tier[i]} | reference {int(P.ref_grade[i])}"):
                recs.setdefault(name, []).append(pair)
        out["attribution"][v] = {name: repair_summary(r) for name, r in sorted(recs.items())}

        # ---- synthetic findings: every profile is scheduled
        res = {}
        for pid, p in syn.items():
            c = tvote("text_syn", v, pid)
            d = res.setdefault(f"{p['source']} | {p['stratum']}", {"n": 0, "same_as_rule": 0, "different": 0, "split": 0, "too_few_usable": 0, "calls": 0, "calls_same_as_rule": 0})
            d["n"] += 1; d["calls"] += R
            d["calls_same_as_rule"] += sum(tv.get(("text_syn", v, pid), {}).get(k) == p["expected"] for k in range(R))
            d["same_as_rule" if RU.matches_rule(c, p["expected"]) else "split" if c["reason"] == "split" else "too_few_usable" if c["reason"] == "too_few_valid" else "different"] += 1
        out["synthetic"][v] = dict(sorted(res.items()))

    for name, pv in (("h1_primary", p_primary), ("h1_label_tier", p_label)):
        adj = holm(pv)
        for v in pv:
            out[name][v]["p_holm"] = adj[v]
            out[name][v]["supported"] = bool(not missing and adj[v] <= 0.05 and out[name][v]["difference"] > 0)

    # ---- reader repeatability and reference against dataset grade (no model involved)
    if "reread" in ref:
        rr, RA = [i for i in core if i in ref["reread"].index], {}
        for k in READER_LEAVES:
            a = sum(P.loc[i, k] == "present" and ref["reread"].loc[i, k] == "present" for i in rr)
            b = sum(P.loc[i, k] == "present" and ref["reread"].loc[i, k] != "present" for i in rr)
            c = sum(P.loc[i, k] != "present" and ref["reread"].loc[i, k] == "present" for i in rr)
            RA[k] = {"both": a, "first_only": b, "second_only": c, "neither": len(rr) - a - b - c, "kappa": _kappa(a, b, c, len(rr) - a - b - c) if rr else None}
        out["reader_agreement"] = {"n": len(rr), "findings": RA}
    extra = pd.read_csv(LL.KEY_DIR / "key_leaf_extra.csv", dtype={"image_id": str}).set_index("image_id")
    if "grade_final" in extra.columns:
        m = {}
        for i in core:
            g = int(extra.grade_final[i])
            kk = f"reference {int(P.ref_grade[i])} | dataset {'none' if g < 0 else g}"
            m[kk] = m.get(kk, 0) + 1
        out["reference_vs_dataset"] = dict(sorted(m.items()))
    out["reference_grades"] = {"core": P.loc[core].ref_grade.astype(int).value_counts().sort_index().to_dict(),
                               "core_grade3_from_haemorrhage_count": int(((P.loc[core].ref_grade.astype(int) == 3) & (P.loc[core].he_4q == "present")).sum()),
                               "core_grade3_from_reader_findings_only": int(((P.loc[core].ref_grade.astype(int) == 3) & (P.loc[core].he_4q != "present")).sum())}

    # ---- mask leaves on the 177 core images: accuracy, overlap of errors (H2), rescue, majority vote
    kid = list(key.index)
    truth = [tuple(int(key.loc[i, f"{k}_present"]) for k in MASK_LEAVES) for i in kid]
    st2 = [f"{key.dataset[i]}|{''.join(map(str, t))}" for i, t in zip(kid, truth)]
    ans = {v: [[own_i.get((v, i), EMPTY)["leaves"][k] for k in MASK_LEAVES] for i in kid] for v in vendors}
    E = {v: [tuple(int(a in ("present", "absent") and (a == "present") != bool(t[j])) for j, a in enumerate(row)) for row, t in zip(ans[v], truth)] for v in vendors}
    C = {v: [tuple(int(a in ("present", "absent") and (a == "present") == bool(t[j])) for j, a in enumerate(row)) for row, t in zip(ans[v], truth)] for v in vendors}
    out["h2"] = unanimous_test({v: E[v] for v in panel}, st2, truth, n_perm) if len(panel) >= 2 else None
    if out["h2"] is not None:
        out["h2"]["registered"] = not missing
    out["h2_all_models"] = unanimous_test(E, st2, truth, n_perm) if len(vendors) > len(panel) else None
    flatE = {v: [e for row in E[v] for e in row] for v in vendors}
    flatC = {v: [e for row in C[v] for e in row] for v in vendors}
    out["phi_marginal_all_leaves_pooled"] = {f"{a}|{b}": phi(flatE[a], flatE[b]) for a, b in itertools.combinations(vendors, 2)}
    out["phi_within_leaf"] = {k: {f"{a}|{b}": phi([r[j] for r in E[a]], [r[j] for r in E[b]]) for a, b in itertools.combinations(vendors, 2)} for j, k in enumerate(MASK_LEAVES)}
    cells, image_of = [], []
    for x, (i, t) in enumerate(zip(kid, truth)):
        for j, k in enumerate(MASK_LEAVES):
            size = next(name for lo, hi, name in SIZE_BINS if lo <= float(key.loc[i, f"{k}_largest_px_norm"]) < hi) if t[j] else "absent"
            cells.append(f"{st2[x]}|{k}|{size}")
            image_of.append(x)
    out["h2_refined_by_lesion_size"] = refined_excess({v: flatE[v] for v in panel}, cells, image_of, dict(enumerate(st2)), n_boot) if len(panel) >= 2 else None
    keep = [x for x, i in enumerate(kid) if i not in dr6]
    out["h2_without_dr6_images"] = (unanimous_test({v: [E[v][x] for x in keep] for v in panel}, [st2[x] for x in keep], [truth[x] for x in keep], n_perm)
                                    if len(panel) >= 2 else None)
    why = {v: [("invalid" if own_i.get((v, i), EMPTY)["reasons"][k] == "too_few_valid" else "unresolved") if a not in ("present", "absent") else "definite"
               for i, row in zip(kid, ans[v]) for k, a in zip(MASK_LEAVES, row)] for v in vendors}
    out["mask_leaf_states"] = {v: {"pairs": len(why[v]), "wrong": sum(flatE[v]), "right": sum(flatC[v]), "unresolved": why[v].count("unresolved"), "invalid": why[v].count("invalid")} for v in vendors}
    flat_truth = [t_ for t in truth for t_ in t]

    def overlap_tables(models):
        n_pairs = len(flat_truth)
        res = {"models": list(models), "pairs": n_pairs,
               "no_model_correct": sum(not any(flatC[u][x] for u in models) for x in range(n_pairs)),
               "all_models_definite_error": sum(all(flatE[u][x] for u in models) for x in range(n_pairs)),
               "rescue": {u: {"pairs_wrong": sum(flatE[u]), "another_model_right": sum(e and any(flatC[w][x] for w in models if w != u) for x, e in enumerate(flatE[u]))} for u in models}}
        need = len(models) // 2 + 1 if len(models) != 4 else 3
        mv = {"needed_matching_definite_answers": need, "wrong": 0, "right": 0, "no_majority": 0}
        fa = {u: [a for row in ans[u] for a in row] for u in models}
        for x in range(n_pairs):
            votes = [fa[u][x] for u in models]
            win = next((a for a in ("present", "absent") if votes.count(a) >= need), None)
            mv["no_majority"] += win is None
            mv["wrong"] += win is not None and (win == "present") != bool(flat_truth[x])
            mv["right"] += win is not None and (win == "present") == bool(flat_truth[x])
        mv["single_models"] = {u: {"wrong": sum(flatE[u]), "right": sum(flatC[u]), "no_definite_answer": n_pairs - sum(flatE[u]) - sum(flatC[u])} for u in models}
        mv["note"] = "the best single model here is chosen on these same data (an in-sample oracle)"
        res["majority_vote"] = mv
        return res
    out["overlap_panel"] = overlap_tables(panel) if panel else None
    out["overlap_all_models"] = overlap_tables(vendors) if len(vendors) > len(panel) else None
    zero = [i for i in label if int(P.ref_grade[i]) == 0]
    out["grade0_images_false_alarms"] = {"n": len(zero), "by_finding": {k: {"all_panel_models_present": sum(all(own_i.get((v, i), EMPTY)["leaves"][k] == "present" for v in panel) for i in zero),
                                                                           **{v: sum(own_i.get((v, i), EMPTY)["leaves"][k] == "present" for i in zero) for v in panel}} for k in RU.RULE_LEAVES}}
    for v in vendors:
        L_ = {"mask_leaves_core_177": {k: leaf_accuracy([row[j] for row in ans[v]], [t[j] for t in truth]) for j, k in enumerate(MASK_LEAVES)},
              "agreement_with_the_reader_core_81": {k: leaf_accuracy([own_i.get((v, i), EMPTY)["leaves"][k] for i in core], [int(P.loc[i, k] == "present") for i in core]) for k in READER_LEAVES},
              "grade_implied_label_tier": {k: leaf_accuracy([own_i.get((v, i), EMPTY)["leaves"][k] for i in label], [int(P.loc[i, k] == "present") for i in label]) for k in RU.RULE_LEAVES},
              "bundled_question_mask_leaves_core_177": {k: leaf_accuracy([own_b.get((v, i), EMPTY)["leaves"][k] for i in kid], [t[j] for t in truth]) for j, k in enumerate(MASK_LEAVES)},
              "bundled_question_agreement_with_the_reader_core_81": {k: leaf_accuracy([own_b.get((v, i), EMPTY)["leaves"][k] for i in core], [int(P.loc[i, k] == "present") for i in core]) for k in READER_LEAVES}}
        out["leaf"][v] = L_
        qd = {k: {"present_calls_with_quarters": 0, "exact": 0, "jaccard_sum": 0.0} for k in MASK_LEAVES}
        for r in img:
            pid = r["prompt_id"]
            if r["vendor"] != v or not r.get("ok") or not pid.startswith("leaf_") or pid[5:] not in MASK_LEAVES or r["image_id"] not in key.index:
                continue
            k, c = pid[5:], RN.check_leaf_call(r)
            if c["answer"] != "present" or c["quarters_state"] != "given" or not c["quarters"] or not int(key.loc[r["image_id"], f"{k}_present"]):
                continue
            tq = {q for q, col in zip(RU.QUARTERS, ("ul", "ur", "ll", "lr")) if int(key.loc[r["image_id"], f"{k}_q_{col}"])}
            got = set(c["quarters"])
            qd[k]["present_calls_with_quarters"] += 1; qd[k]["exact"] += got == tq; qd[k]["jaccard_sum"] += len(got & tq) / len(got | tq)
        out["quarters"][v] = {k: {"unit": "single calls answering present with usable quarters, on lesion-present images", "calls": d["present_calls_with_quarters"], "exact": d["exact"],
                                  "mean_overlap": round(d["jaccard_sum"] / d["present_calls_with_quarters"], 3) if d["present_calls_with_quarters"] else None} for k, d in qd.items()}

    # ---- centred tiles: every scheduled crop and vendor is counted, whether or not a reply exists
    if tile_run is not None:
        tk = pd.read_csv(LL.KEY_DIR / f"key_tiles_{LL.TILE_SET}.csv").set_index("tile_id")
        got = {}
        for r in RN.read_calls(tile_run):
            if r["vendor"] in exclude_vendors:
                continue
            a = (RU.norm_answer((RN.reply_json(r) or {}).get("answer")) if r.get("ok") else None) or "unusable"
            got[(r["vendor"], r["image_id"], "appearance" if "appearance" in r["prompt_id"] else "label")] = a
        acc, co, con, dist, ext = {}, {}, {}, {}, {}
        ext_bin = {t: next(name for lo, hi, name in EXTENT_BINS if lo <= float(row["eq_diam_sent"]) < hi) for t, row in tk.iterrows()}
        parents = sorted(tk.image_id.astype(str).unique())
        by_parent = {p_: list(tk.index[tk.image_id.astype(str) == p_]) for p_ in parents}
        for v in vendors:
            for (les, size), d in tk.groupby(["lesion", "size"]):
                for q in ("appearance", "label"):
                    pos = [got.get((v, t, q), "unusable") for t in d[d.kind == "pos"].index]
                    neg = [got.get((v, t, q), "unusable") for t in d[d.kind == "neg"].index]
                    acc[f"{v}|{q}|{les}|{int(size)}"] = balanced_accuracy(pos, neg)
                    for truth_, lst in (("lesion at centre", pos), ("no lesion at centre", neg)):
                        dist[f"{v}|{q}|{les}|{int(size)}|{truth_}"] = {a_: lst.count(a_) for a_ in ("present", "absent", "cannot_assess", "unusable")}
            for q in ("appearance", "label"):
                for name in [n for _, _, n in EXTENT_BINS]:
                    ids_ = [t for t in tk.index if ext_bin[t] == name]
                    if not ids_:
                        continue

                    def ba(tiles):
                        pos = [got.get((v, t, q), "unusable") for t in tiles if tk.kind[t] == "pos"]
                        neg = [got.get((v, t, q), "unusable") for t in tiles if tk.kind[t] == "neg"]
                        return balanced_accuracy(pos, neg)
                    base = ba(ids_)
                    rng_, sel, vals = random.Random(SEED), set(ids_), []
                    for _ in range(n_boot):
                        draw = [t for p_ in (rng_.choice(parents) for _ in parents) for t in by_parent[p_] if t in sel]
                        b_ = ba(draw)["balanced_accuracy"]
                        if b_ is not None:
                            vals.append(b_)
                    vals.sort()
                    base["ci95_parent_image_bootstrap"] = [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]] if len(vals) >= 40 else None
                    ext[f"{v}|{q}|diameter {name} px as sent"] = base
            for t, row in tk.iterrows():
                kk = f"{v} | lesion at centre {'yes' if row['kind'] == 'pos' else 'no'} | appearance {got.get((v, t, 'appearance'), 'unusable')} | label {got.get((v, t, 'label'), 'unusable')}"
                co[kk] = co.get(kk, 0) + 1
                if contrast_thresholds:
                    kind = RU.TILE_APPEARANCE_KIND[row["lesion"]]
                    th, cval = contrast_thresholds[kind]["threshold"], tile_contrast(row, kind)
                    if th is not None and cval == cval:
                        kk = f"{v} | {kind} | contrast {'above' if cval > th else 'at or below'} threshold | appearance {got.get((v, t, 'appearance'), 'unusable')}"
                        con[kk] = con.get(kk, 0) + 1
        out["tiles"] = {"scheduled_crops": len(tk), "vendors": vendors, "balanced_accuracy_by_lesion_and_crop_size": acc, "answers_by_lesion_size_and_truth": dist,
                        "balanced_accuracy_by_lesion_diameter": ext, "appearance_by_label": dict(sorted(co.items())),
                        "contrast_thresholds": contrast_thresholds, "appearance_by_native_contrast": dict(sorted(con.items()))}
    return out
