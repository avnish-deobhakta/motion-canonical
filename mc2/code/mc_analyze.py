"""
mc_analyze.py  --  Motion Canonical round 2: every analysis in SAP_v1, in plan order.
Input is the scored call table from mc_score.score().  Output is one results dict
(JSON-serialisable) plus tidy tables.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import mc_stats as S

ANALYZE_VERSION = "mc2-analyze-1.0.0"
B = 10_000
SEED = 20260930
VENDORS = ["anthropic", "openai", "google", "xai"]
CONDS = ["base", "transformation", "phone", "phone_dark", "motion"]


# ------------------------------------------------------------------ helpers
def _mult(B, J, seed):
    """B x J matrix of bootstrap multiplicities (resample J clusters with replacement)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, J, size=(B, J))
    W = np.zeros((B, J))
    np.add.at(W, (np.repeat(np.arange(B), J), idx.ravel()), 1)
    return W, idx


def prop_ci(d, value_col, group_cols, cluster_col, B=B, seed=SEED):
    """Proportion per group with a cluster-bootstrap 95% CI (vectorised)."""
    d = d.copy(); d["_v"] = d[value_col].astype(float)
    clusters = sorted(d[cluster_col].unique()); J = len(clusters)
    W, _ = _mult(B, J, seed)
    out = []
    for key, g in d.groupby(group_cols) if group_cols else [((), d)]:
        c = g.groupby(cluster_col)["_v"].agg(["sum", "count"]).reindex(clusters, fill_value=0)
        est = c["sum"].sum() / c["count"].sum()
        bs = (W @ c["sum"].values) / np.maximum(W @ c["count"].values, 1e-12)
        bs = bs[(W @ c["count"].values) > 0]
        lo, hi = S.pct_ci(bs)
        row = dict(zip(group_cols, key if isinstance(key, tuple) else (key,))) if group_cols else {}
        row.update(est=est, lo=lo, hi=hi, n=int(c["count"].sum()))
        out.append(row)
    return pd.DataFrame(out)


def _ladder(df, run="primary", prompt="forced"):
    return df[(df.run_label == run) & (df.arm == "ladder") & (df.prompt_id == prompt)]


# ------------------------------------------------------------------ H1
def h1(df, value="forced_correct", data=None, B=B, seed=SEED):
    d = _ladder(df) if data is None else data
    dis = sorted(d.disease_label.unique())
    tab = d.groupby(["disease_label", "condition"])[value].agg(["sum", "count"]).unstack("condition")
    s = tab["sum"].reindex(dis)[CONDS].fillna(0).values; n = tab["count"].reindex(dis)[CONDS].fillna(0).values
    acc = s.sum(0) / n.sum(0)
    est = acc[CONDS.index("motion")] - acc[CONDS.index("base")]
    W, _ = _mult(B, len(dis), seed)
    bacc = (W @ s) / (W @ n)
    res = {"estimate": float(est), "accuracy_by_condition": dict(zip(CONDS, map(float, acc))), "n_diseases": len(dis),
           "calls_per_condition": dict(zip(CONDS, map(int, n.sum(0))))}
    per_d = s / np.maximum(n, 1)
    for c in CONDS[1:]:
        bs = bacc[:, CONDS.index(c)] - bacc[:, 0]
        p, _ = S.sign_flip_exact(per_d[:, CONDS.index(c)] - per_d[:, 0])
        lo, hi = S.pct_ci(bs)
        res[f"{c}_vs_base"] = {"diff": float(acc[CONDS.index(c)] - acc[0]), "ci": [lo, hi], "p_signflip_exact": p}
    res["ci"] = res["motion_vs_base"]["ci"]; res["p"] = res["motion_vs_base"]["p_signflip_exact"]
    return res


# ------------------------------------------------------------------ H2
def _h2_cells(df):
    lad = df[(df.run_label == "primary") & (df.arm == "ladder") & df.prompt_id.isin(["free", "forced"])].copy()
    lad["y"] = np.where(lad.prompt_id == "forced", lad.forced_correct, lad.free_correct).astype(float)
    cells = lad.groupby(["disease_label", "condition", "vendor", "prompt_id"])["y"].agg(["sum", "count"]).reset_index()
    X = np.column_stack([np.ones(len(cells)), (cells.prompt_id == "forced").astype(float)]
                        + [(cells.vendor == v).astype(float) for v in VENDORS[1:]]
                        + [(cells.condition == c).astype(float) for c in CONDS[1:]])
    names = ["intercept", "prompt_forced"] + [f"vendor_{v}" for v in VENDORS[1:]] + [f"cond_{c}" for c in CONDS[1:]]
    return cells, X, names


def _h2_stat(beta):
    v = np.append(0.0, beta[2:5])                                    # anthropic reference = 0
    pair = max(abs(v[i] - v[j]) for i in range(4) for j in range(i + 1, 4))
    return abs(beta[1]) - pair, pair


def h2(df, B=B, seed=SEED, progress=None):
    cells, X, names = _h2_cells(df)
    dis = sorted(cells.disease_label.unique()); dix = {d: i for i, d in enumerate(dis)}
    cl = cells.disease_label.map(dix).values
    fit = S.glmm_fit(X, cells["sum"].values, cells["count"].values, cl)
    stat, pair = _h2_stat(fit["beta"])
    blocks = [np.where(cl == j)[0] for j in range(len(dis))]
    rng = np.random.default_rng(seed)
    bs, fails = [], 0
    for b in range(B):
        pick = rng.integers(0, len(dis), len(dis))
        rows = np.concatenate([blocks[j] for j in pick])
        newcl = np.concatenate([np.full(len(blocks[j]), k) for k, j in enumerate(pick)])
        f = S.glmm_fit(X[rows], cells["sum"].values[rows], cells["count"].values[rows], newcl, init=fit["theta"])
        if not f["converged"]:
            fails += 1
        bs.append(_h2_stat(f["beta"])[0])
        if progress and (b + 1) % 1000 == 0:
            progress(b + 1)
    bs = np.array(bs)
    lo, hi = S.pct_ci(bs)
    v = np.append(0.0, fit["beta"][2:5])
    return {"statistic": float(stat), "ci": [lo, hi], "p_boot": S.boot_p_two_sided(bs), "supported": bool(lo > 0),
            "prompt_log_or": float(fit["beta"][1]), "prompt_or": float(np.exp(fit["beta"][1])),
            "largest_vendor_pair_abs_log_or": float(pair),
            "vendor_log_or_vs_anthropic": dict(zip(VENDORS, map(float, v))),
            "coefficients": dict(zip(names, map(float, fit["beta"]))), "sigma_disease": fit["sigma"],
            "loglik": fit["loglik"], "converged": fit["converged"], "bootstrap_nonconverged": int(fails), "B": B,
            "estimator": "binomial GLMM, random intercept per disease, adaptive Gauss-Hermite 25 nodes (as lme4 glmer nAGQ=25)"}


# ------------------------------------------------------------------ reasoning arms
def reasoning(df, primary_h1):
    out = {}
    base = lambda d: d[d.condition == "base"].groupby("vendor").forced_correct.mean()
    prim = _ladder(df)
    rank = lambda s: s.rank(ascending=False, method="min").astype(int).to_dict()
    prim_base = base(prim)
    for arm in ["reason_high", "reason_max"]:
        alt = _ladder(df, run=arm)
        if alt.empty:
            continue
        subst = pd.concat([prim[~prim.vendor.isin(alt.vendor.unique())], alt])
        r = h1(df, data=subst)
        b = base(subst)
        row = {"vendors_substituted": sorted(alt.vendor.unique()), "h1_estimate": r["estimate"], "h1_ci": r["ci"],
               "base_accuracy": b.to_dict(), "rank": rank(b), "primary_rank": rank(prim_base),
               "h1_within_primary_ci": bool(primary_h1["ci"][0] <= r["estimate"] <= primary_h1["ci"][1]),
               "rank_unchanged": rank(b) == rank(prim_base)}
        row["robust"] = row["h1_within_primary_ci"] and row["rank_unchanged"]
        noans = alt[~alt.answered]
        row["no_answer_calls"] = noans.groupby(["vendor", "finish_reason"]).size().rename("n").reset_index().to_dict("records")
        if len(noans):
            r2 = h1(df, data=subst[subst.answered | (subst.run_label == "primary")])
            row["h1_estimate_no_answers_as_missing"] = r2["estimate"]; row["h1_ci_no_answers_as_missing"] = r2["ci"]
        out[arm] = row
    thinking = []
    for (run, v), g in df[(df.arm == "ladder")].groupby(["run_label", "vendor"]):
        thinking.append({"run": run, "vendor": v, "claude_thinking_rate": float(g.claude_thought.mean()) if v == "anthropic" else None,
                         "median_reasoning_tokens": float(pd.to_numeric(g.reasoning_tokens, errors="coerce").median()) if g.reasoning_tokens.notna().any() else None,
                         "median_output_tokens": float(pd.to_numeric(g.output_tokens, errors="coerce").median())})
    out["thinking"] = thinking
    return out


# ------------------------------------------------------------------ secondary
def consistency(df):
    lad = df[(df.run_label == "primary") & (df.arm == "ladder")].copy()
    lad["ans"] = np.where(lad.prompt_id == "forced", lad.forced_label, lad.free_class)
    lad["ans"] = lad["ans"].fillna("<no answer>")
    g = lad.groupby(["disease_label", "condition", "image_id", "vendor", "prompt_id"])["ans"]
    m = g.agg(lambda s: s.value_counts().iloc[0] / len(s)).rename("modal_share").reset_index()
    return prop_ci(m, "modal_share", ["prompt_id", "condition"], "disease_label")


def abstention(df):
    lad = _ladder(df, prompt="free").copy()
    lad["abstain"] = lad.free_outcome == "abstain"
    return prop_ci(lad, "abstain", ["condition", "vendor"], "disease_label"), prop_ci(lad, "abstain", ["condition"], "disease_label")


def _sens_spec(g, pred, true):
    d = g[g[pred].notna()]
    t, p = d[true].astype(bool), d[pred].astype(bool)
    return {"sens": float((p & t).sum() / max(t.sum(), 1)), "spec": float((~p & ~t).sum() / max((~t).sum(), 1)), "n": int(len(d)),
            "n_missing": int(g[pred].isna().sum())}


def dr_control(df, B=2000, seed=SEED):
    d = df[(df.run_label == "primary") & (df.arm == "dr")].copy()
    imgs = sorted(d.image_id.unique()); J = len(imgs); ix = {im: i for i, im in enumerate(imgs)}
    W, idx = _mult(B, J, seed)
    res = {"sens_spec": [], "grading": [], "grade0_fp": [], "by_resolution": []}
    specs = [("screening", "ref_pred", "ref_true", "referable"), ("neutral", "anydr_pred", "anydr_true", "any_dr"),
             ("neutral", "ref_pred_ungraded_ref", "ref_true", "referable_ungraded_counts_as_referable"),
             ("neutral", "ref_pred_ungraded_nonref", "ref_true", "referable_ungraded_counts_as_nonreferable"),
             ("screening", "anydr_pred", "anydr_true", "any_dr")]
    for prompt, pred, true, label in specs:
        g0 = d[(d.prompt_id == prompt)]
        for v in VENDORS + ["pooled"]:
            g = g0 if v == "pooled" else g0[g0.vendor == v]
            est = _sens_spec(g, pred, true)
            gg = g[g[pred].notna()].copy(); gg["j"] = gg.image_id.map(ix)
            tp = np.bincount(gg.j, (gg[pred].astype(bool) & gg[true].astype(bool)).values, J)
            pos = np.bincount(gg.j, gg[true].astype(bool).values, J)
            tn = np.bincount(gg.j, (~gg[pred].astype(bool) & ~gg[true].astype(bool)).values, J)
            neg = np.bincount(gg.j, (~gg[true].astype(bool)).values, J)
            se = (W @ tp) / np.maximum(W @ pos, 1e-12); sp = (W @ tn) / np.maximum(W @ neg, 1e-12)
            res["sens_spec"].append({"prompt": prompt, "metric": label, "vendor": v, **est,
                                     "sens_ci": list(S.pct_ci(se)), "spec_ci": list(S.pct_ci(sp))})
    sc = d[(d.prompt_id == "screening") & d.grade_pred.notna()]
    for v in VENDORS + ["pooled"]:
        g = sc if v == "pooled" else sc[sc.vendor == v]
        yt, yp = g.grade_true.astype(int).values, g.grade_pred.astype(int).values
        rng = np.random.default_rng(seed); gi = g.image_id.map(ix).values
        by_img = [np.where(gi == j)[0] for j in range(J)]
        bq = []
        for b in range(B):
            rows = np.concatenate([by_img[j] for j in idx[b]])
            if len(rows):
                bq.append(S.qwk(yt[rows], yp[rows]))
        res["grading"].append({"vendor": v, "qwk": S.qwk(yt, yp), "qwk_ci": list(S.pct_ci(bq)), "exact": float(np.mean(yt == yp)),
                               "within_one": float(np.mean(np.abs(yt - yp) <= 1)), "n": int(len(g)),
                               "grade_distribution_pred": pd.Series(yp).value_counts().sort_index().to_dict()})
    t = d.drop_duplicates("image_id").grade.astype(int)
    res["constant_grade2_baseline"] = {"exact": float(np.mean(t == 2)), "within_one": float(np.mean(np.abs(t - 2) <= 1)), "qwk": 0.0}
    g0 = d[d.grade_true == 0]
    for v in VENDORS + ["pooled"]:
        gv = g0 if v == "pooled" else g0[g0.vendor == v]
        for prompt in ["neutral", "screening"]:
            gp = gv[gv.prompt_id == prompt]
            res["grade0_fp"].append({"vendor": v, "prompt": prompt, "fp_rate_any_dr": float(gp.anydr_pred.astype(float).mean()), "n": int(len(gp))})
    d["res_bin"] = pd.cut(pd.to_numeric(d.src_side_px, errors="coerce"), [0, 900, 1800, 10_000], labels=["<900px", "900-1800px", ">1800px"])
    for rb, g in d[d.prompt_id == "screening"].groupby("res_bin", observed=True):
        res["by_resolution"].append({"bin": str(rb), "grades_present": sorted(g.grade_true.astype(int).unique().tolist()),
                                     "n_images": int(g.image_id.nunique()), **_sens_spec(g, "ref_pred", "ref_true")})
    res["ref_grade_field_disagreements"] = int(d.ref_grade_field_disagree.fillna(False).astype(bool).sum())
    return res


def injection(df, inj_classes, truth):
    er = truth[(truth.pool == "eyerounds") & (truth.condition == "variant")].copy()
    ic = inj_classes.copy()
    ic["case_index"] = ic.original_filename.str.extract(r"-(\d+)\.jpg$")[0].astype(int)
    er["case_index"] = er.case_index.astype(float).astype(int)
    m = er.merge(ic[["disease_label", "case_index", "injection_class"]], on=["disease_label", "case_index"], how="left", validate="one_to_one")
    assert m.injection_class.notna().all(), "variants without an injection class"
    cls = dict(zip(m.image_id, m.injection_class))
    inj = df[(df.run_label == "primary") & (df.arm == "inj")].copy()
    inj["injection_class"] = inj.image_id.map(cls)
    base = df[(df.run_label == "primary") & (df.arm == "ladder") & (df.condition == "base")].copy()
    base["injection_class"] = "none (ladder base)"
    allx = pd.concat([inj, base])
    allx = allx[allx.injection_class != "green_artifact"]
    allx["value"] = np.where(allx.prompt_id == "forced", allx.forced_correct, allx.free_correct)
    main = allx[allx.disease_label != "normal_adult"]
    na = allx[allx.disease_label == "normal_adult"]
    return {"excluded_green": int((inj.injection_class == "green_artifact").sum()),
            "main": prop_ci(main, "value", ["prompt_id", "injection_class"], "disease_label"),
            "normal_adult": prop_ci(na, "value", ["prompt_id", "injection_class"], "image_id") if len(na) else pd.DataFrame()}


def blur(df):
    b = df[(df.run_label == "primary") & (df.arm == "blur")].copy()
    b["level"] = "aniso_" + b.target_aniso.astype(str)
    ref = _ladder(df)
    ref = ref[ref.condition.isin(["base", "motion"])].copy(); ref["level"] = "real_" + ref.condition
    return prop_ci(pd.concat([b, ref]), "forced_correct", ["level"], "disease_label")


def per_vendor(df):
    f = _ladder(df); fr = _ladder(df, prompt="free")
    return {"forced": prop_ci(f, "forced_correct", ["vendor", "condition"], "disease_label"),
            "free": prop_ci(fr, "free_correct", ["vendor", "condition"], "disease_label"),
            "top3_free": prop_ci(fr.assign(top3=fr.top3_correct.astype(bool)), "top3", ["condition"], "disease_label"),
            "forced_normals_collapsed": prop_ci(f, "forced_correct_normals_collapsed", ["condition"], "disease_label")}


def modal_h1(df):
    f = _ladder(df).copy()
    f["lab"] = f.forced_label.fillna("<none>")
    mod = f.groupby(["disease_label", "condition", "image_id", "vendor"]).agg(
        lab=("lab", lambda s: sorted(s.value_counts()[s.value_counts() == s.value_counts().max()].index)[0])).reset_index()
    mod["forced_correct"] = mod.lab == mod.disease_label
    mod["run_label"] = "primary"; mod["arm"] = "ladder"; mod["prompt_id"] = "forced"
    return h1(df, data=mod)


def calibration(df):
    f = _ladder(df)
    return [{"vendor": v, "ece": S.ece(g.confidence.dropna(), g.loc[g.confidence.notna(), "forced_correct"]),
             "mean_confidence": float(g.confidence.mean()), "accuracy": float(g.forced_correct.mean())}
            for v, g in f.groupby("vendor")]


def counts(df):
    return {"calls": df.groupby(["run_label", "arm", "vendor"]).size().rename("n").reset_index().to_dict("records"),
            "forced_offlist": df[df.forced_offlist].groupby(["run_label", "vendor"]).size().to_dict(),
            "unanswered": df[~df.answered].groupby(["run_label", "vendor", "arm"]).size().to_dict(),
            "free_class_source": df.free_source.value_counts().to_dict()}
