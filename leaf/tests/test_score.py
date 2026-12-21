"""Tests for leaf_score on synthetic data (no study image, key or model call)."""
import json, random, sys
src = open("<TESTS_DIR>/test_leaf.py").read()
exec(src)                                   # builds the synthetic study layout (keys, registries, sealed text requests)
import leaf_score as SC
from scipy.stats import binomtest

# ---------- statistics ----------
for b, c in [(0, 0), (7, 0), (8, 0), (3, 9), (12, 12), (20, 5)]:
    want = 1.0 if b + c == 0 else min(1.0, 2 * min(binomtest(b, b + c, .5, alternative="less").pvalue, binomtest(b, b + c, .5, alternative="greater").pvalue))
    assert abs(SC.exact_mcnemar(b, c) - want) < 1e-12, (b, c)
assert abs(SC.exact_mcnemar(7, 0) - 0.015625) < 1e-12 and abs(SC.exact_mcnemar(8, 0) - 0.0078125) < 1e-12
h = SC.holm({"a": .01, "b": .04, "c": .03, "d": .5}); assert [round(h[k], 3) for k in "abcd"] == [.04, .09, .09, .5]
img = ["correct"] * 50 + ["wrong"] * 20 + ["unresolved"] * 8 + ["invalid"] * 2
txt = ["correct"] * 48 + ["wrong", "unresolved"] + ["correct"] * 20 + ["correct"] * 7 + ["wrong"] + ["correct"] * 2
s = SC.paired_summary(img, txt)
assert (s["n"], s["image_fail"], s["text_fail"], s["image_only_fail"], s["text_only_fail"]) == (80, 30, 3, 29, 2)
assert abs(s["difference"] - (s["difference_wrong_number"] + s["difference_non_answer"])) < 1e-12 and abs(s["difference"] - 27 / 80) < 1e-12
assert s["bound_unresolved_low"] <= s["difference"] <= s["bound_unresolved_high"] and sum(sum(r.values()) for r in s["table"].values()) == 80
z = SC.paired_summary(["ungradable", "invalid"], ["correct", "correct"]); assert z["bound_unresolved_low"] == z["bound_unresolved_high"] == 1.0   # only unresolved results move the bounds
pw = SC.pattern_weighted(["wrong"] * 3 + ["correct"] * 3, ["correct"] * 6, ["t1", "t1", "t1", "t2", "t2", "t3"]); assert pw["distinct_texts"] == 3 and abs(pw["difference"] - 1 / 3) < 1e-12 and pw["largest_share"] == 0.5
lo, hi = SC.bootstrap_difference(img, txt, ["x"] * 40 + ["y"] * 40, 500); assert lo < s["difference"] < hi
ok("exact paired test matches scipy and the reviewer's boundary cases; Holm; paired table, decomposition and bounds")

A, P, U = "absent", "present", "cannot_assess"
refl = {**{k: A for k in RU.RULE_LEAVES}, "ma": P, "he": P}                       # reference grade 2
a = SC.attribute({**refl, "irma": P}, "present", refl)
assert a["failed"] and a["minimal_sets"] == [["irma"]] and a["kinds"]["irma"] == "false_present"
a = SC.attribute({**refl, "irma": P, "nv": P, "ex": P}, "present", refl); assert a["size"] == 2 and a["minimal_sets"] == [["irma", "nv"]] and a["n_discordant"] == 3
a = SC.attribute({**refl, "he": A}, "present", refl); assert a["minimal_sets"] == [["he"]] and a["kinds"]["he"] == "false_absent"
a = SC.attribute({**refl, "nv": U}, "present", refl); assert a["minimal_sets"] == [["nv"]] and a["kinds"]["nv"] == "unresolved"
a = SC.attribute({**refl, "ex": P}, "present", refl); assert not a["failed"] and a["n_discordant"] == 1     # a wrong leaf that does not change the grade
a = SC.attribute(refl, "unknown", refl); assert a["minimal_sets"] == [["gradable"]]
ref3 = {**{k: A for k in RU.RULE_LEAVES}, "he": P, "he_4q": P}
a = SC.attribute({k: A for k in RU.RULE_LEAVES}, "present", ref3); assert a["size"] == 2 and a["minimal_sets"] == [["he", "he_4q"]]
g = SC.attribute({k: A for k in RU.RULE_LEAVES}, "present", ref3, grouped=True); assert g["size"] == 1 and g["minimal_sets"] == [["he_question"]]
ref2 = {**{k: A for k in RU.RULE_LEAVES}, "he": P, "ex": P, "se": P}                 # the reviewer's tie: three single repairs
a = SC.attribute({k: A for k in RU.RULE_LEAVES}, "present", ref2)
assert a["size"] == 1 and len(a["minimal_sets"]) == 3 and a["union"] == ["ex", "he", "se"] and a["intersection"] == [] and abs(sum(a["weights"].values()) - 1) < 1e-12 and abs(a["weights"]["he"] - 1 / 3) < 1e-12
ok("attribution: smallest repairs, ties with union, intersection and unit weights, haemorrhage question grouped")

rng = random.Random(3)
n = 400; strata = ["s%d" % (i % 4) for i in range(n)]; truth = [(1, 0, 1, 0)] * n
hard = [rng.random() < 0.3 for _ in range(n)]
indep = {m: [tuple(int(rng.random() < 0.2) for _ in range(4)) for _ in range(n)] for m in "abcd"}
shared = {m: [tuple(int(rng.random() < (0.6 if hd else 0.03)) for _ in range(4)) for hd in hard] for m in "abcd"}
ti, ts = SC.unanimous_test(indep, strata, truth, 400), SC.unanimous_test(shared, strata, truth, 400)
assert ti["p_upper"] > 0.05 and ts["p_upper"] < 0.01 and ts["observed"] > 5 * ts["expected"] and ts["strata_with_more_than_one_image"] == 4
assert ts["by_truth"]["miss"]["at_risk"] == 800 and ts["by_truth"]["false_alarm"]["at_risk"] == 800 and "excess" in ts["by_truth"]["miss"] and ts["null_quantiles"][0.95] < ts["observed"]
two = {m: [(1, 1), (0, 0)] for m in "abcd"}                                   # the reviewer's two-image stratum: exact expectation 0.25, upper tail 1/8
tt = SC.unanimous_test(two, ["s", "s"], [(1, 0), (1, 0)], 10000); assert tt["expected"] == 0.25 and abs(tt["p_upper"] - 0.125) < 0.02, tt
assert abs(ts["by_truth"]["miss"]["expected"] + ts["by_truth"]["false_alarm"]["expected"] - ts["expected"]) < 0.01
print("   independent errors: observed", ti["observed"], "expected", ti["expected"], "p", round(ti["p_upper"], 3), "| shared difficulty: observed", ts["observed"], "expected", ts["expected"], "p", round(ts["p_upper"], 4))
assert SC.phi([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0 and SC.phi([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0 and SC.phi([0, 0], [0, 1]) is None
la = SC.leaf_accuracy([P, P, U, A, A, P], [1, 1, 1, 0, 0, 0]); assert la["present"] == {"n": 3, "correct": 2, "definite": 2, "rate_all": 0.667, "rate_definite": 1.0, "coverage": 0.667}
ba = SC.balanced_accuracy([P, P, A, U], [A, A, A, P]); assert ba["balanced_accuracy"] == 0.625 and ba["coverage"] == 0.875
ok("permutation test: no excess when errors are independent, strong excess under shared difficulty; phi; leaf and tile accuracy")

# ---------- integration: fabricated study replies through build_tables ----------
k = pd.read_csv(LL.KEY_DIR / "key_leaf.csv", dtype={"image_id": str})
for les in LL.LESIONS: k[f"{les}_largest_px_norm"] = [5.0, 20.0, 80.0, 20.0, 5.0, 80.0]
for les in LL.LESIONS:
    for qn, col in enumerate(("ul", "ur", "ll", "lr")): k[f"{les}_q_{col}"] = [int(qn < 2)] * 6     # as in the real key: quarters that hold the lesion
k.to_csv(LL.KEY_DIR / "key_leaf.csv", index=False)
k["in_dr6"] = [1, 0, 0, 0, 0, 0]; k.to_csv(LL.KEY_DIR / "key_leaf.csv", index=False)
ex_ = pd.read_csv(LL.KEY_DIR / "key_leaf_extra.csv", dtype={"image_id": str}); ex_["grade_final"] = [2, 2, 3, -1, 3, 4]; ex_.to_csv(LL.KEY_DIR / "key_leaf_extra.csv", index=False)
ref = RN.reference_findings(); refp = ref[ref.variant == "ref"].set_index("image_id")
V = ["anthropic", "openai", "google", "xai"]
noise = {"anthropic": 0.02, "openai": 0.05, "google": 0.08, "xai": 0.3}
rng = random.Random(11); Q = list(RU.QUARTERS)
def reply(t):
    pid, v, i = t["prompt_id"], t["vendor"], t["image_id"]
    if rng.random() < 0.01: return None
    if pid == "gradable": return json.dumps({"answer": "yes"})
    if pid == "forced": return json.dumps({"icdr_grade": int(refp.ref_grade[i]) if i in refp.index and rng.random() > noise[v] else 2})
    def leaf(kk):
        r = refp.loc[i] if i in refp.index else None
        if kk == "vb": truth = r is not None and r["vb_n"] not in (None, 0) and r["vb_n"] == r["vb_n"] and r["vb_n"] >= 1
        else: truth = r is not None and r[kk] == "present"
        a = truth if rng.random() > noise[v] else not truth
        if not a: return {"answer": "absent", "quarters": []}
        nq = int(r["vb_n"]) if (kk == "vb" and truth) else rng.randint(1, 2)
        return {"answer": "present", "quarters": Q[:nq]}
    if pid.startswith("leaf_"):
        j = leaf(pid[5:])
        if pid == "leaf_he": j["more_than_20_in_every_quarter"] = "yes" if (j["answer"] == "present" and i in refp.index and refp.he_4q[i] == "present") else "no"
        return json.dumps(j)
    if pid == "bundled":
        j = {kk: leaf(kk) for kk in RU.ASKED_LEAVES}; j.update(gradable="yes", he_more_than_20_in_every_quarter="no"); return json.dumps(j)
    lv, g, n_ = RU.parse_findings_text(t["prompt"].split("Findings:\n")[1].split("\n\nGrading rule")[0])
    want = RU.rule_grade(lv, g)["grade"]
    if rng.random() < noise[v] / 3: want = 2
    return json.dumps({"grade": "cannot_determine" if want == "cannot_assess" else want})
def log(run, queue):
    (LL.ROOT / "runs" / run).mkdir(parents=True, exist_ok=True)
    with open(LL.ROOT / "runs" / run / "calls.jsonl", "a") as fh:
        for t in queue:
            text = reply(t); parsed, _ = L.parse_json_reply(text) if text else (None, "")
            rec = {kk: t.get(kk) for kk in ("task_id", "stage", "arm", "vendor", "image_id", "dataset", "prompt_id", "rep")}
            rec.update({"ok": text is not None, "text": text, "parsed": parsed}); fh.write(json.dumps(rec) + "\n")
req = RN.read_requests(RN.TEXT_REF_REQUESTS)
log("image", RN.image_queue(RN.study_registry(), V))
for arm in ("text_ref", "text_ref_mask", "text_ref_reread"): log("text", RN.text_queue(req, V, arm))
log("text", RN.text_queue(RN.synthetic_requests(), V, "text_syn"))
RN.write_text_own_requests(LL.ROOT / "runs" / "image", LL.ROOT / "runs" / "text_own_requests.jsonl")
log("text", RN.text_queue(RN.read_requests(LL.ROOT / "runs" / "text_own_requests.jsonl"), V, "text_own", stage=2))
RD = LL.ROOT / "runs"
(RD / "image_two_vendors").mkdir(exist_ok=True)
with open(RD / "image_two_vendors" / "calls.jsonl", "w") as fh:
    fh.write("\n".join(x for x in (RD / "image" / "calls.jsonl").read_text().splitlines() if json.loads(x)["vendor"] in ("anthropic", "openai")))
try:
    SC.build_tables(RD / "image_two_vendors", RD / "text"); raise SystemExit("a partial panel must be refused")
except RuntimeError as e: assert "run incomplete" in str(e)
T = SC.build_tables(RD / "image", RD / "text", n_perm=300, n_boot=300)
json.dumps(T, default=str)                                           # everything serialises
need = {"h1_primary", "h1_label_tier", "h1_pooled", "h1_sensitivity", "isolated_vs_bundled", "vote_order", "direct", "direct_by_workflow", "two_by_two", "attribution",
        "leaf", "quarters", "synthetic", "reader_agreement", "reference_grades", "h2", "h2_refined_by_lesion_size", "phi_within_leaf", "phi_marginal_all_leaves_pooled",
        "overlap_panel", "mask_leaf_states", "h2_without_dr6_images", "grade0_images_false_alarms", "n", "panel", "panel_complete"}
assert need <= set(T), need - set(T)
assert set(T["h1_sensitivity"]["xai"]) == {"mask_only_rule", "second_read", "first_read_same_images", "range_over_the_two_reads", "without_dr6_images", "label_without_dr6_images",
                                           "bundled_question", "each_distinct_text_once_core", "each_distinct_text_once_label"}
for v in V:
    h, hl = T["h1_primary"][v], T["h1_label_tier"][v]
    print("  ", v, "core: image fail", h["image_fail"], "text fail", h["text_fail"], "of", h["n"], "p_holm", round(h["p_holm"], 3), "| label tier: image fail", hl["image_fail"], "text fail", hl["text_fail"], "of", hl["n"],
          "diff", round(hl["difference"], 3), "ci", [round(x, 3) for x in hl["ci95"]], "p_holm", round(hl["p_holm"], 4), hl["supported"], "| failures", T["attribution"][v]["all"]["failures"], "tied", T["attribution"][v]["all"]["tied"])
assert T["n"]["core"] == 6 and T["n"]["label"] == 148 and T["h1_primary"]["xai"]["n"] == 6 and T["h1_pooled"]["xai"]["n"] == 154 and T["h1_label_tier"]["xai"]["supported"]
assert T["h1_label_tier"]["xai"]["image_fail"] > T["h1_label_tier"]["anthropic"]["image_fail"]
assert all(T["attribution"][v]["all"]["failures"] + T["attribution"][v]["all"]["grade_correct_images"] == 154 for v in V)
assert all(sum(x["failures"] for k_, x in T["attribution"][v].items() if "reference" in k_) == T["attribution"][v]["all"]["failures"] for v in V)       # strata add up
assert all(abs(sum(T["attribution"][v]["all"]["weighted_share"].values()) - 1) < 0.01 for v in V if T["attribution"][v]["all"]["failures"])           # shares, not units
assert all(T["h1_pooled"][v]["ci95"] is not None and T["h1_sensitivity"][v]["mask_only_rule"]["ci95"] is not None and T["isolated_vs_bundled"][v]["ci95"] is not None for v in V)
assert all(sum(n_ for k_, n_ in T["vote_order"][v].items() if k_ != "scheduled") == 154 for v in V)
assert all(sum(n_ for k_, n_ in T["isolated_vs_bundled"][v]["leaf_agreement"]["ma"].items() if k_ != "scheduled") == 6 for v in V)
assert T["overlap_panel"]["majority_vote"]["needed_matching_definite_answers"] == 3 and T["arms_missing"] == [] and T["reference_requests"]["requests"]["ref"] == 154
assert all(sum(x["n"] for x in T["synthetic"][v].values()) == 187 for v in V) and all(sum(x["n"] for x in T["two_by_two"][v]["by_rule_output"].values()) == 154 for v in V)
assert T["reader_agreement"]["n"] == 2 and T["h2"]["n_images"] == 6 and T["h2"]["registered"] and T["grade0_images_false_alarms"]["n"] > 0
print("   xai isolated vs bundled", {k: T["isolated_vs_bundled"]["xai"][k] for k in ("isolated_fail", "bundled_fail", "high_grade_triggers")})
print("   xai two-by-two", T["two_by_two"]["xai"])
print("   xai attribution", {k: T["attribution"]["xai"]["all"][k] for k in ("smallest_fix_size", "grade_correct_with_a_discordant_finding")}, list(T["attribution"]["xai"]["all"]["weighted_share"].items())[:4], sorted(T["attribution"]["xai"])[:4])
ok("build_tables: primary on core images, label tier and pooled apart, every promised output present, partial panel refused")

# ---------- the reviewer's scoring fixtures, through build_tables ----------
import shutil
def rewrite(src, dst, fn):
    (RD / dst).mkdir(parents=True, exist_ok=True)
    with open(RD / dst / "calls.jsonl", "w") as fh:
        for line in (RD / src / "calls.jsonl").read_text().splitlines():
            r = fn(json.loads(line))
            if r is not None: fh.write(json.dumps(r) + "\n")
core_ids = [i for i in refp.index if refp.tier[i] == "core"]; lab0 = [i for i in refp.index if refp.tier[i] == "label"][0]
i4 = next(i for i in core_ids if int(refp.ref_grade[i]) == 4)
def text_fix(r):
    if r["vendor"] != "anthropic": return r
    if r["arm"] == "text_ref" and r["image_id"] == i4:                       # one logged correct grade of three scheduled: must not win
        return {**r, "ok": True, "text": '{"grade": 4}', "parsed": {"grade": 4}} if r["rep"] == 0 else None
    if r["arm"] == "text_ref" and r["image_id"] == lab0:                     # three different grades: a split, never a success
        return {**r, "ok": True, "text": "x", "parsed": {"grade": [0, 1, 2][r["rep"]]}}
    if r["arm"] == "text_syn" and syn_by[r["image_id"]]["expected"] == "cannot_assess":
        return {**r, "ok": True, "text": "x", "parsed": {"grade": [0, 1, 2][r["rep"]]}}      # split replies where the rule is unresolved: no credit
    if r["arm"] == "text_ref_mask": return None                               # every changed mask-only request missing
    return r
syn_by = {p["profile_id"]: p for p in RU.synthetic_profiles()}
rewrite("text", "text_fix", text_fix)
def image_fix(r):
    if r["vendor"] == "anthropic" and r["image_id"] == core_ids[0]: return {**r, "ok": False, "text": None, "parsed": None}     # every image call failed, but was logged
    if r["vendor"] == "anthropic" and r["image_id"] == core_ids[1]: return None                                               # no record at all
    return r
rewrite("image", "image_fix", image_fix)
F = SC.build_tables(RD / "image_fix", RD / "text_fix", n_perm=50, n_boot=50)
hp = F["h1_primary"]["anthropic"]
assert hp["states_text"]["invalid"] == 1 and hp["reasons_text"] == {"too_few_valid": 1}, hp["states_text"]          # the single logged 4 is not a success
assert hp["states_image"]["invalid"] == 2 and hp["reasons_image"]["too_few_valid"] == 2 and T["h1_primary"]["anthropic"]["states_image"]["invalid"] == 0, (hp["states_image"], hp["reasons_image"])   # failed-but-logged and never-logged are both technical failures
assert F["h1_label_tier"]["anthropic"]["states_text"]["unresolved"] >= 1 and "split" in F["h1_label_tier"]["anthropic"]["reasons_text"]
un = [x for k, x in F["synthetic"]["anthropic"].items() if k.endswith("| open")]
assert sum(x["same_as_rule"] for x in un) == 0 and sum(x["split"] for x in un) == sum(x["n"] for x in un) > 0                   # splits earn no credit for an unresolved rule
mk_ = F["h1_sensitivity"]["anthropic"]["mask_only_rule"]; base = T["h1_sensitivity"]["anthropic"]["mask_only_rule"]
assert mk_["states_text"]["invalid"] == 4 and base["states_text"]["invalid"] == 0, mk_["states_text"]               # a missing changed request is invalid, never replaced by the primary reply
rewrite("image", "image_two_vendors", lambda r: r if r["vendor"] in ("anthropic", "openai") else None)
Pp = SC.build_tables(RD / "image_two_vendors", RD / "text", allow_partial=True, n_perm=50, n_boot=50)
assert not Pp["panel_complete"] and not Pp["h1_primary"]["anthropic"]["supported"] and not Pp["h2"]["registered"]
ok("review 2 fixtures: one reply of three is invalid, splits earn nothing, failed and missing images are technical failures, missing mask requests are not substituted, partial panels are labelled")

# ---------- review 3 fixtures ----------
(RD / "text_empty").mkdir(exist_ok=True); (RD / "text_empty" / "calls.jsonl").write_text("")
try:
    SC.build_tables(RD / "image", RD / "text_empty"); raise SystemExit("an unrun text arm must not produce a registered comparison")
except RuntimeError as e: assert "text_ref" in str(e)
Em = SC.build_tables(RD / "image", RD / "text_empty", allow_partial=True, n_perm=20, n_boot=20)
assert not Em["panel_complete"] and Em["arms_missing"] and not Em["h1_primary"]["anthropic"]["supported"] and not Em["h2"]["registered"]
rewrite("image", "image_all_failed", lambda r: {**r, "ok": False, "text": None, "parsed": None})
Af = SC.build_tables(RD / "image_all_failed", RD / "text", allow_partial=True, n_perm=20, n_boot=20)
ag = Af["isolated_vs_bundled"]["anthropic"]["leaf_agreement"]["ma"]
assert ag["same definite answer"] == 0 and ag["too few valid replies"] == ag["scheduled"] == 6, ag                      # missingness is never agreement
assert set(Af["vote_order"]["anthropic"]) == {"scheduled", "too few valid replies"} and Af["h1_primary"]["anthropic"]["states_image"]["invalid"] == 6
# a changed variant missing from the sealed request file must stop scoring, not fall back to the primary reply
reqs = RN.read_requests(RN.TEXT_REF_REQUESTS); keep_text = RN.TEXT_REF_REQUESTS.read_text()
RN.TEXT_REF_REQUESTS.write_text("\n".join(json.dumps(q) for q in reqs if q.get("variant") != "mask") + "\n")
try:
    SC.build_tables(RD / "image", RD / "text"); raise SystemExit("a request file missing a changed variant must be refused")
except RuntimeError as e: assert "do not match the keys" in str(e)
RN.TEXT_REF_REQUESTS.write_text(keep_text); assert RN.check_reference_requests()["requests"] == {"ref": 154, "mask": 4, "reread": 1}
# schedule checks: an empty log is clean but not complete; a record without its prompt hash is not clean
iq = RN.image_queue(RN.study_registry(), V)
v0 = RN.validate_log(iq, RD / "text_empty"); assert v0["clean"] and not v0["complete"] and len(v0["arms_not_run"]) == 4
lines = [json.loads(x) for x in (RD / "image" / "calls.jsonl").read_text().splitlines()]
(RD / "image_nohash").mkdir(exist_ok=True); (RD / "image_nohash" / "calls.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
vn = RN.validate_log(iq, RD / "image_nohash"); assert not vn["clean"] and vn["mismatched"] > 0 and "prompt_sha_missing" in vn["examples"]["mismatched"][0][1]
(RD / "image_hash").mkdir(exist_ok=True); byid = {t_["task_id"]: t_ for t_ in iq}
(RD / "image_hash" / "calls.jsonl").write_text("\n".join(json.dumps({**x, "prompt_sha": L.sha256_bytes(byid[x["task_id"]]["prompt"].encode())[:16]}) for x in lines))
vh = RN.validate_log(iq, RD / "image_hash"); assert vh["clean"] and not vh["complete"], {k_: vh[k_] for k_ in ("clean", "complete", "mismatched")}    # about 1% of calls were dropped on purpose
assert RN.validate_log(iq + iq[:1], RD / "image_hash")["repeated_ids_in_schedule"] == 1
# own-findings stage: one request per vendor and registry image, nothing from outside the registry
(RD / "image_plus").mkdir(exist_ok=True)
extra_ = [{**lines[0], "task_id": f"x{n_}", "image_id": "outside_registry", "arm": "exudate_check"} for n_ in range(3)] + [{**lines[0], "task_id": "y", "image_id": "outside_as_image"}]
drop = RN.study_registry().image_id.iloc[0]
(RD / "image_plus" / "calls.jsonl").write_text("\n".join(json.dumps(x) for x in lines + extra_ if x["image_id"] != drop))
info = RN.write_text_own_requests(RD / "image_plus", RD / "own_plus.jsonl", registry_ids=list(RN.study_registry().image_id), vendors=V)
own_r = RN.read_requests(RD / "own_plus.jsonl")
assert info["n"] == len(own_r) == 4 * 154 and info["images_with_no_reply"] == 4 and info["outside_registry_ignored"] == 1 and not {"outside_registry", "outside_as_image"} & {q["image_id"] for q in own_r}
assert sum(q["image_id"] == drop for q in own_r) == 4                                                                  # an image with no reply still gets its request
x = RU.check_leaf("he", {"answer": "absent"}); assert not x["schema_complete"]
assert not RN.call_check({"ok": True, "prompt_id": "leaf_he", "arm": "image", "parsed": {"answer": "absent"}})["complete"]
ok("review 3 fixtures: unrun arms and bad request files stop scoring, missing hashes fail validation, failures are never agreement, own-findings grid is exact")

# ---------- tiles through build_tables ----------
tq = RN.tile_queue(treg, V); tkk = pd.read_csv(LL.KEY_DIR / f"key_tiles_{LL.TILE_SET}.csv").set_index("tile_id")
(RD / "tile").mkdir(exist_ok=True)
with open(RD / "tile" / "calls.jsonl", "w") as fh:
    for t_ in tq:
        if t_["vendor"] == "xai": continue                                  # an entirely unrun vendor must still appear, with zeros
        a_ = "present" if (tkk.loc[t_["image_id"], "kind"] == "pos") == (rng.random() > 0.2) else "absent"
        fh.write(json.dumps({**{k_: t_[k_] for k_ in ("task_id", "arm", "vendor", "image_id", "prompt_id", "rep")}, "ok": True, "parsed": {"answer": a_}}) + "\n")
Tt = SC.build_tables(RD / "image", RD / "text", tile_run=RD / "tile", n_perm=20, n_boot=60)["tiles"]
assert Tt["scheduled_crops"] == len(tkk) and Tt["vendors"] == ["anthropic", "google", "openai", "xai"] and Tt["contrast_thresholds"]["dark"]["threshold"] == 0.0414
xa = [v_ for k_, v_ in Tt["balanced_accuracy_by_lesion_and_crop_size"].items() if k_.startswith("xai|")]
assert xa and all(v_["present_on_lesion"] == 0 and v_["coverage"] == 0 for v_ in xa)
an = [v_ for k_, v_ in Tt["balanced_accuracy_by_lesion_diameter"].items() if k_.startswith("anthropic|label")]
assert an and sum(v_["n_pos"] for v_ in an) == int((tkk.kind == "pos").sum()) and all(v_["balanced_accuracy"] > 0.5 for v_ in an if v_["n_pos"] >= 8)
assert sum(sum(d_.values()) for k_, d_ in Tt["answers_by_lesion_size_and_truth"].items() if k_.startswith("anthropic|label")) == len(tkk)
assert sum(n_ for k_, n_ in Tt["appearance_by_label"].items() if k_.startswith("anthropic")) == len(tkk) and Tt["appearance_by_native_contrast"]
ok("tiles: every scheduled crop and vendor counted, accuracy by crop size and by lesion diameter with parent-image intervals, co-responses, native contrast")

# ---------- the study driver on the study world (fabricated logs): freeze, then score only from frozen logs ----------
import leaf_study as ST
RN.RUNS = RD
w = ST.world("study"); w["exudate"] = False; w["dirs"].pop("exudate")
for p_ in (w["own"], w["freeze"]):
    if p_.exists(): p_.unlink()
try:
    ST.score(w); raise SystemExit("scoring must refuse logs that are not frozen")
except Exception as e: assert not isinstance(e, SystemExit)
w["dirs"]["image"] = RD / "image_hash"                                  # the fabricated logs carry no prompt hash; hashed copies stand in
print("   prepare:", ST.prepare_stage2(w, accept_incomplete=True))
qs = ST.stage1_queues(w); qs["text"] = qs["text"] + ST.stage2_queue(w)
for a_ in ("text", "tile"):
    byid = {t_["task_id"]: t_ for t_ in qs[a_]}
    (RD / f"{a_}_hash").mkdir(exist_ok=True)
    (RD / f"{a_}_hash" / "calls.jsonl").write_text("\n".join(json.dumps({**x, "prompt_sha": L.sha256_bytes(byid[x["task_id"]]["prompt"].encode())[:16]} if x["task_id"] in byid else x)
                                                   for x in map(json.loads, (RD / a_ / "calls.jsonl").read_text().splitlines())))
    w["dirs"][a_] = RD / f"{a_}_hash"
c = ST.check(w); print("   check:", {a: (x["scheduled"], x["answered_tasks"], x["clean"]) for a, x in c["arms"].items()})
assert c["clean"], c
fz = ST.freeze(w, accept_incomplete=True)
S = ST.score(w, n_perm=20, n_boot=20)
assert S["tables"]["panel_complete"] and S["freeze"] == fz and S["exudate_check"] is None and S["open_weight_freeze"] is None
ok("study driver: the fabricated study run freezes and is scored only from the frozen copies")
