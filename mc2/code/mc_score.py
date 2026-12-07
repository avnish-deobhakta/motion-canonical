"""
mc_score.py  --  Motion Canonical round 2: build the final free-text class map,
load calls, and score every call against truth (SAP_v1 + scoring_clarifications).

Class resolution for a free-text string (first match wins):
  1. scoring_overrides.csv        (clinician policy corrections)
  2. clinician review             (must / august_conflict rows; conflict blank keeps August)
  3. August ontology              (accepted August mappings)
  4. rule proposal                (mc_rules; high-confidence and unreviewed optional rows)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import mc_analysis as A
import mc_rules as R

SCORE_VERSION = "mc2-score-1.0.1"
CLASSES = ["batten", "brvo", "crao", "crvo", "htn_retinopathy", "intermediate_amd", "melanocytoma",
           "myopic_staphyloma", "normal_adult", "normal_child", "pdr", "pxe", "retinal_astrocytoma",
           "rrd", "stargardt"]
RUN_LABEL = {"mc2_": "primary", "mc2reason_": "reason_high", "mc2maxreason_": "reason_max"}


# ------------------------------------------------------------------ review
def review_fingerprint(review: pd.DataFrame) -> str:
    rv = review[review.section.isin(["must", "august_conflict"])]
    lines = sorted(f"{r.strip()}\t{a.strip().lower()}" for r, a in zip(rv.raw_response, rv.adjudicated_class))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


# ------------------------------------------------------------------ class map
def build_class_map(ontology_path, proposed_path, review: pd.DataFrame, overrides: pd.DataFrame):
    aug, _ = A.load_ontology(ontology_path)                     # key -> (class, icdr, flag)
    prop = pd.read_csv(proposed_path, dtype=str, keep_default_na=False)
    cmap = {}
    for k, (c, icdr, _) in aug.items():
        cmap[k] = (c, icdr if icdr else R.icdr(k, c), "august")
    for r in prop.itertuples():
        k = A.normalise_text(r.raw_response)
        if k not in cmap:
            cmap[k] = (r.rule_class, R.icdr(k, r.rule_class), f"rules_{r.rule_confidence}")
    for r in review.itertuples():
        k = A.normalise_text(r.raw_response)
        adj = str(r.adjudicated_class).strip().lower()
        if r.section == "must":
            assert adj in A.VALID_CLASSES, f"must row without a valid class: {r.raw_response[:60]}"
            cmap[k] = (adj, R.icdr(k, adj), "review_must")
        elif r.section == "august_conflict" and adj:
            assert adj in A.VALID_CLASSES, f"invalid class on conflict row: {r.raw_response[:60]}"
            cmap[k] = (adj, R.icdr(k, adj), "review_conflict")
        elif r.section == "optional" and adj:
            assert adj in A.VALID_CLASSES, f"invalid class on optional row: {r.raw_response[:60]}"
            cmap[k] = (adj, R.icdr(k, adj), "review_optional")
    for r in overrides.itertuples():
        k = A.normalise_text(r.raw_response)
        assert r.final_class in A.VALID_CLASSES, r.final_class
        cmap[k] = (r.final_class, R.icdr(k, r.final_class), f"override_{r.source}")
    return cmap


# ------------------------------------------------------------------ calls
def _run_label(name):
    for pre, lab in sorted(RUN_LABEL.items(), key=lambda kv: -len(kv[0])):
        if name.startswith(pre):
            return lab
    raise ValueError(name)


def load_calls(runs_root: Path):
    """All calls from the three runs; the bulky raw response is reduced to the flags we need."""
    rows = []
    for g in A.RUN_GLOBS:
        for rd in sorted(Path(runs_root).glob(g)):
            with open(rd / "calls.jsonl") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    raw = rec.pop("raw", None) or {}
                    content = raw.get("content", []) if isinstance(raw, dict) else []
                    rec["claude_thought"] = any(isinstance(c, dict) and c.get("type") in ("thinking", "redacted_thinking") for c in content)
                    u = rec.get("usage") or {}
                    d = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
                    rec["reasoning_tokens"] = u.get("thoughtsTokenCount") or d.get("reasoning_tokens")
                    rec["output_tokens"] = u.get("output_tokens") or u.get("completion_tokens") or u.get("candidatesTokenCount")
                    rec["run"] = rd.name
                    rec["run_label"] = _run_label(rd.name)
                    rows.append(rec)
    df = pd.DataFrame(rows)
    return df.drop_duplicates(["run", "task_id"], keep="last").reset_index(drop=True)


# ------------------------------------------------------------------ scoring
def _label(p):
    v = (p or {}).get("label") if isinstance(p, dict) else None
    return v.strip().lower() if isinstance(v, str) else None


def _grade(p):
    if not isinstance(p, dict):
        return None
    v = p.get("icdr_grade")
    try:
        g = int(float(v))
        return g if 0 <= g <= 4 else None
    except (TypeError, ValueError):
        return None


def _conf(p):
    if not isinstance(p, dict):
        return np.nan
    try:
        c = float(p.get("confidence"))
    except (TypeError, ValueError):
        return np.nan
    return c / 100 if c > 1 else c


def free_truth(label):
    return "normal" if str(label).startswith("normal") else label


def score(calls: pd.DataFrame, truth: pd.DataFrame, cmap: dict):
    t = truth.set_index("image_id")
    df = calls.merge(truth, on="image_id", how="left", validate="many_to_one")
    assert df.pool.notna().all(), "calls with no truth row"
    for col in ["forced_label", "free_key", "free_class", "free_icdr", "free_source", "free_outcome", "top3_correct",
                "ref_true", "anydr_true", "ref_field", "ref_pred", "ref_grade_field_disagree", "anydr_pred",
                "ref_pred_ungraded_ref", "ref_pred_ungraded_nonref"]:
        df[col] = pd.Series([None] * len(df), index=df.index, dtype=object)      # partially filled below
    for col in ["grade_true", "grade_pred", "grade_volunteered"]:
        df[col] = np.nan
    df["answered"] = df.ok & df.parse_status.isin(["ok", "recovered"])
    df["confidence"] = df.parsed.apply(_conf)

    # forced choice
    fm = df.prompt_id == "forced"
    df.loc[fm, "forced_label"] = df.loc[fm, "parsed"].apply(_label).astype(object)
    df["forced_offlist"] = fm & df.forced_label.notna() & ~df.forced_label.isin(CLASSES)
    df["forced_correct"] = fm & (df.forced_label == df.disease_label)
    coll = lambda s: s.where(~s.fillna("").str.startswith("normal"), "normal")
    df["forced_correct_normals_collapsed"] = fm & (coll(df.forced_label) == coll(df.disease_label))

    # free text (ladder free, injection free, DR neutral)
    frm = df.prompt_id.isin(["free", "neutral"])
    keys = df.loc[frm, "parsed"].apply(lambda p: A.normalise_text(p.get("primary")) if isinstance(p, dict) else None)
    df.loc[frm, "free_key"] = keys
    keys = keys.map(lambda k: k if isinstance(k, str) and k else None)
    df.loc[frm, "free_key"] = keys
    missing = sorted({k for k in keys if isinstance(k, str) and k not in cmap})
    assert not missing, f"{len(missing)} free-text strings have no class, e.g. {missing[:3]}"
    df.loc[frm, "free_class"] = keys.map(lambda k: cmap[k][0] if isinstance(k, str) else None)
    df.loc[frm, "free_icdr"] = keys.map(lambda k: cmap[k][1] if isinstance(k, str) else None)
    df.loc[frm, "free_source"] = keys.map(lambda k: cmap[k][2] if isinstance(k, str) else "no_answer")
    ft = df.disease_label.map(lambda x: free_truth(x) if isinstance(x, str) else None)
    df.loc[frm, "free_outcome"] = np.where(df.loc[frm, "free_class"].isna(), "no_answer",
                                  np.where(df.loc[frm, "free_class"] == ft[frm], "correct",
                                  np.where(df.loc[frm, "free_class"] == "abstain", "abstain", "incorrect")))
    df["free_correct"] = df.free_outcome == "correct"

    def top3(p, truth_cls):
        if not isinstance(p, dict) or not isinstance(truth_cls, str):
            return False
        ks = [A.normalise_text(p.get("primary"))] + [A.normalise_text(d) for d in (p.get("differentials") or [])[:2] if isinstance(d, str)]
        return any(k in cmap and cmap[k][0] == truth_cls for k in ks if k)
    df.loc[frm, "top3_correct"] = [top3(p, tc) for p, tc in zip(df.loc[frm, "parsed"], ft[frm])]

    # DR arm
    dr = df.pool == "aptos"
    df.loc[dr, "grade_true"] = df.loc[dr, "grade"].astype(float)
    df.loc[dr, "ref_true"] = df.loc[dr, "grade_true"] >= 2
    df.loc[dr, "anydr_true"] = df.loc[dr, "grade_true"] >= 1
    scr = dr & (df.prompt_id == "screening")
    df.loc[scr, "grade_pred"] = pd.to_numeric(df.loc[scr, "parsed"].apply(_grade), errors="coerce")
    reff = df.loc[scr, "parsed"].apply(lambda p: p.get("referable") if isinstance(p, dict) and isinstance(p.get("referable"), bool) else None)
    df.loc[scr, "ref_field"] = reff
    g = df.loc[scr, "grade_pred"].astype(float)
    df.loc[scr, "ref_pred"] = [bool(x >= 2) if pd.notna(x) else (r if isinstance(r, bool) else None) for x, r in zip(g, reff)]
    df.loc[scr, "ref_grade_field_disagree"] = [bool(pd.notna(x) and isinstance(r, bool) and ((x >= 2) != r)) for x, r in zip(g, reff)]
    df.loc[scr, "anydr_pred"] = [bool(x >= 1) if pd.notna(x) else None for x in g]
    neu = dr & (df.prompt_id == "neutral")
    cls = df.loc[neu, "free_class"]; icd = df.loc[neu, "free_icdr"].fillna("")
    df.loc[neu, "anydr_pred"] = cls.isin(["pdr", "other_dr"])
    df.loc[neu, "grade_volunteered"] = np.where(cls == "pdr", 4, np.where(icd.isin(["1", "2", "3", "4"]), pd.to_numeric(icd, errors="coerce"), np.nan))
    # referable under the neutral prompt: ungraded DR reported under both conventions
    df.loc[neu, "ref_pred_ungraded_ref"] = (cls == "pdr") | ((cls == "other_dr") & ~icd.isin(["1"]))
    df.loc[neu, "ref_pred_ungraded_nonref"] = (cls == "pdr") | ((cls == "other_dr") & icd.isin(["2", "3", "4"]))
    return df
