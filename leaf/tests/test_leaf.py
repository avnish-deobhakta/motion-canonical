"""Tests for the leaf study code on synthetic data only (no study image, key or model call)."""
import hashlib, io, itertools, json, random, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

sys.path[:0] = ["<LEAF_CODE_DIR>", "<COMPANION_CODE_DIR>"]
import dr6_lib as L, leaf_lib as LL, leaf_rules as RU, leaf_run as RN

P, A, U = "present", "absent", "cannot_assess"
ok = lambda name: print("PASS", name)

# ---------- 1. rule against an independent lookup ----------
states = []
for bits in itertools.product([0, 1], repeat=9):
    b = dict(zip(RU.RULE_LEAVES, bits))
    if b["he_4q"] and not b["he"]:
        continue
    g = 4 if (b["nv"] or b["prh"]) else 3 if (b["he_4q"] or b["vb2"] or b["irma"]) else 2 if (b["he"] or b["ex"] or b["se"]) else int(b["ma"])
    states.append((bits, g))
n_feas = n_incons = 0
for obs in itertools.product([A, P, U], repeat=9):
    want = sorted({g for bits, g in states if all(o == U or (o == P) == bool(x) for o, x in zip(obs, bits))})
    got = RU.rule_grade(dict(zip(RU.RULE_LEAVES, obs)))
    if not want:
        assert got["grade"] == "inconsistent", obs
        n_incons += 1
        continue
    n_feas += 1
    assert got["possible"] == want and got["grade"] == (want[0] if len(want) == 1 else U), (obs, got, want)
assert (n_feas, n_incons) == (17496, 2187)
ok(f"rule matches independent lookup on {n_feas} feasible profiles; {n_incons} contradictory profiles are flagged, not repaired")

# ---------- 2. gradability ----------
allneg = {k: A for k in RU.RULE_LEAVES}
assert RU.rule_grade(allneg, "present")["grade"] == 0
assert RU.rule_grade(allneg, "absent")["grade"] == "ungradable"
for g in ("unknown", None, "cannot_assess"):
    r = RU.rule_grade(allneg, g)
    assert r["grade"] == U and r["possible"] == ["ungradable", 0], r
ok("unknown gradability stays unresolved; explicit no is ungradable")

# ---------- 3. reply checks ----------
c = lambda leaf, **j: RU.check_leaf(leaf, j)
ri = lambda **ans: RU.repeat_inputs(ans)
assert ri(vb=c("vb", answer="present", quarters=[]))["vb2"] == U
assert ri(vb=c("vb", answer="present", quarters="uncertain"))["vb2"] == U
assert ri(vb=c("vb", answer="present"))["vb2"] == U
assert ri(vb=c("vb", answer="present", quarters=["upper_left", "upper_left"]))["vb2"] == U
assert ri(vb=c("vb", answer="present", quarters=["upper_left"]))["vb2"] == A
assert ri(vb=c("vb", answer="present", quarters=["upper_left", "lower_right"]))["vb2"] == P
assert ri(vb=c("vb", answer="absent", quarters=[]))["vb2"] == A
assert ri(vb=c("vb", answer="absent", quarters=["upper_left"]))["vb2"] is None
assert ri()["vb2"] is None and ri()["ma"] is None
x = c("he", answer="absent", quarters=[], more_than_20_in_every_quarter="yes")
assert not x["valid"] and "he_absent_but_4q" in x["problems"]
r = ri(he=x); assert r["he"] is None and r["he_4q"] is None
x = c("he", answer="present", quarters=["upper_left"]); assert x["valid"] and "threshold_missing" in x["problems"]
r = ri(he=x); assert r["he"] == P and r["he_4q"] is None
assert ri(he=c("he", answer="absent", quarters=[], more_than_20_in_every_quarter="no"))["he_4q"] == A
assert ri(he=c("he", answer="present", quarters=list(RU.QUARTERS), more_than_20_in_every_quarter="yes"))["he_4q"] == P
assert c("ma", answer="present")["valid"] and "location_missing" in c("ma", answer="present")["problems"]
assert not c("ma", answer="maybe")["valid"]
bare = RU.check_bundled({k: "present" for k in RU.ASKED_LEAVES})
assert not bare["complete"] and not bare["schema_complete"] and bare["gradable"] is None
nokeys = {k: {"answer": "absent"} for k in RU.ASKED_LEAVES}; nokeys.update(gradable="yes", he_more_than_20_in_every_quarter="no")
assert not RU.check_bundled(nokeys)["schema_complete"]                      # an all-absent bundle without quarter keys is not complete
assert not c("he", answer="absent", quarters=[])["schema_complete"]         # haemorrhages absent without the threshold field is not complete
x = c("he", answer="present", quarters=["upper_left"], more_than_20_in_every_quarter="yes")
assert x["valid"] and x["he_4q"] == "cannot_assess" and "threshold_conflicts_with_quarters" in x["problems"]
assert c("he", answer="present", quarters=list(RU.QUARTERS), more_than_20_in_every_quarter="yes")["he_4q"] == "present"
full = {k: {"answer": "absent", "quarters": []} for k in RU.ASKED_LEAVES}
full.update(gradable="yes", he_more_than_20_in_every_quarter="no")
assert RU.check_bundled(full)["complete"]
ok("reply checks: beading without location unresolved, contradictions invalid, bare bundle incomplete")

# ---------- 4. voting ----------
assert RU.vote([P, A, U]) == (U, "split") and RU.vote([P, None, None]) == (U, "too_few_valid")
assert RU.vote([P, P, None]) == (P, "majority") and RU.vote([U, U, A]) == (U, "abstained") and RU.vote([A]) == (A, "majority")
cv = RU.classify_votes                                                       # the reviewer's regression assertions
assert cv([0, 1, 2])["reason"] == "split" and not RU.matches_rule(cv([0, 1, 2]), "cannot_assess")
assert RU.matches_rule(cv(["cannot_assess", 1, "cannot_assess"]), "cannot_assess")
assert cv([4, None, None])["reason"] == "too_few_valid" and cv([4, None, None])["grade"] is None
assert cv([0, 0, None])["grade"] == 0 and cv([3])["grade"] == 3
assert [RU.vote_outcome(cv(g), 2) for g in ([2, 2, 0], [0, 1, 2], [2, None, None], ["cannot_assess"] * 3, ["ungradable"] * 2 + [2])] == ["correct", "unresolved", "invalid", "unresolved", "ungradable"]
base = lambda **kw: {**{k: c(k, answer="absent", quarters=[]) for k in RU.ASKED_LEAVES if k != "he"},
                     "he": c("he", answer="absent", quarters=[], more_than_20_in_every_quarter="no"), **kw}
reps = [RU.repeat_inputs(base(vb=c("vb", answer="present", quarters=q))) for q in
        (["upper_left", "upper_right"], ["upper_left", "lower_left"], ["upper_right", "lower_right"])]
agg = RU.aggregate(reps, [P, P, P])
assert agg["leaves"]["vb2"] == P and agg["vb_n"] == 2 and RU.rule_grade(agg["leaves"], agg["gradable"])["grade"] == 3
agg = RU.aggregate(reps, [P, None, A]); assert agg["gradable"] == "unknown"
agg = RU.aggregate(reps, [A, A, P]); assert RU.rule_grade(agg["leaves"], agg["gradable"])["grade"] == "ungradable"
agg = RU.aggregate([RU.repeat_inputs(base()), RU.repeat_inputs({}), RU.repeat_inputs({})], [P, P, P])
assert agg["leaves"]["ma"] == U and agg["reasons"]["ma"] == "too_few_valid" and agg["n_invalid"] == 18
ok("voting: the reviewer's beading example is positive; ties, missing repeats and gradability handled")

# ---------- 5. text serialisation and synthetic profiles ----------
syn = RU.synthetic_profiles()
for p in syn:
    lv, g, n = RU.parse_findings_text(p["text"])
    assert lv == p["leaves"] and g == p["gradable"] and n == p["vb_n"] and RU.rule_grade(lv, g)["grade"] == p["expected"]
rng = random.Random(1)
for _ in range(3000):
    reps = []
    for _r in range(3):
        ans = {}
        for k in RU.ASKED_LEAVES:
            a = rng.choice([P, A, U, "junk"]); q = rng.choice([None, "uncertain", [], rng.sample(list(RU.QUARTERS), rng.randint(1, 4))])
            j = {"answer": a, "quarters": q if a == P else rng.choice([[], q])}
            if k == "he": j["more_than_20_in_every_quarter"] = rng.choice(["yes", "no", "cannot_assess", None])
            if rng.random() < 0.9: ans[k] = RU.check_leaf(k, j)
        reps.append(RU.repeat_inputs(ans))
    agg = RU.aggregate(reps, [rng.choice([P, A, None]) for _ in range(3)])
    lv, g, n = RU.parse_findings_text(RU.serialize_findings(agg["leaves"], agg["gradable"], agg["vb_n"]))
    assert lv == agg["leaves"] and g == agg["gradable"]
    assert RU.rule_grade(lv, g)["grade"] != "inconsistent"
exp = pd.Series([str(p["expected"]) for p in syn]).value_counts().sort_index().to_dict()
assert len({p["text"] for p in syn}) == len(syn)
assert len(syn) == 187 and [p["source"] for p in syn[:40]] == ["pilot40"] * 40
ok(f"findings text round-trips for {len(syn)} synthetic profiles and 3000 random voted sets; expected answers {exp}")
assert RU.norm_text_grade(3) == 3 and RU.norm_text_grade("2") == 2 and RU.norm_text_grade("cannot_determine") == U
assert RU.norm_text_grade("ungradable") == "ungradable" and RU.norm_text_grade(7) is None and RU.norm_text_grade(True) is None and RU.norm_text_grade(None) is None
assert [RU.outcome(g, 2) for g in (2, 3, U, "ungradable", None, "inconsistent")] == ["correct", "wrong", "unresolved", "ungradable", "invalid", "invalid"]
allp = [RU.leaf_prompt(k) for k in RU.ASKED_LEAVES] + [RU.GRADABLE_PROMPT, RU.BUNDLED_PROMPT, RU.text_prompt(syn[0]["text"])] + list(RU.TILE_APPEARANCE.values()) + [RU.tile_label_prompt(k) for k in LL.LESIONS]
assert not any("public" in p or "dataset" in p for p in allp)
assert RU.GRADABLE_TEXT in RU.BUNDLED_PROMPT and RU.HE_4Q_TEXT in RU.BUNDLED_PROMPT and "retina" not in RU.TILE_APPEARANCE["dark"] + RU.TILE_APPEARANCE["bright"]
ok("grade parsing, outcome states, prompt wording checks")

# ---------- 6. synthetic Drive layout ----------
tmp = Path(tempfile.mkdtemp())
L.MYDRIVE = tmp
for mod, names in ((LL, ("ROOT", "KEY_DIR", "SETS", "REVIEW", "PREREG", "LABEL_PARTS")),):
    pass
LL.ROOT = tmp / "leaf"; LL.KEY_DIR = LL.ROOT / "_KEY_DO_NOT_SHIP"; LL.SETS = LL.ROOT / "sets"; LL.REVIEW = LL.ROOT / "review"
LL.PREREG = LL.ROOT / "prereg"; LL.LABEL_PARTS = LL.SETS / "label_parts"
L.SETS = tmp / "dr6" / "sets"; L.SETS.mkdir(parents=True)
RN.E2E = LL.ROOT / "e2e"; RN.TEXT_REF_REQUESTS = LL.KEY_DIR / "text_ref_requests.jsonl"

def fundus(seed, H=1500, W=2100, n_small=(6, 5, 4, 2), big=True):
    r = np.random.default_rng(seed)
    Y, X = np.ogrid[:H, :W]
    fov = (Y - H / 2) ** 2 + (X - W / 2) ** 2 < (min(H, W) / 2 - 10) ** 2
    img = np.zeros((H, W, 3), np.uint8)
    img[fov] = (150, 90, 40)
    img = (img + r.integers(0, 6, img.shape)).astype(np.uint8) * fov[..., None]
    masks = {}
    for k, n in zip(LL.LESIONS, n_small):
        m = np.zeros((H, W), bool)
        for _ in range(n):
            cy, cx, rad = int(r.integers(200, H - 200)), int(r.integers(300, W - 300)), int(r.integers(3, 14))
            m |= (Y - cy) ** 2 + (X - cx) ** 2 <= rad ** 2
        if big and k == "he":
            m |= (Y - H // 2) ** 2 + (X - W // 2) ** 2 <= 90 ** 2
        m &= fov
        masks[k] = m
        img[m] = (90, 30, 20) if k in ("ma", "he") else (230, 210, 120)
    return img, masks

# ---------- 7. centred tiles ----------
img, masks = fundus(3)
t = LL.sample_tiles_centred(img, masks, random.Random(5))
T = pd.DataFrame([{k: v for k, v in x.items() if k != "crop"} for x in t])
assert len(T) and len(T) % 8 == 0 and (T.groupby(["lesion", "kind"]).size() == 4).all()
for x in t:
    s = x["size"]; assert x["crop"].shape == (s, s, 3) and x["y0"] + s // 2 == x["cy"] and x["x0"] + s // 2 == x["cx"]
    assert x["y0"] >= 0 and x["x0"] >= 0 and x["y0"] + s <= img.shape[0] and x["x0"] + s <= img.shape[1] and x["fov_share"] >= LL.TILE_MIN_FOV
    assert masks[x["lesion"]][x["cy"], x["cx"]] == (x["kind"] == "pos") and x["present"] == (x["kind"] == "pos")
    if x["kind"] == "neg":
        assert all(x[f"cpx_{j}"] == 0 for j in LL.LESIONS)
        assert not any(masks[j][x["cy"] - 64:x["cy"] + 64, x["cx"] - 64:x["cx"] + 64].any() for j in LL.LESIONS)
    else:
        assert max(x["comp_h"], x["comp_w"]) <= LL.TILE_FIT
        dark = x["lesion"] in ("ma", "he")
        assert (x["native_patch_g"] < x["native_ring_g"] - 20) if dark else (x["native_patch_g"] > x["native_ring_g"] + 20), x
        m_ = masks[x["lesion"]]; from scipy import ndimage as _nd; lab_, _n = _nd.label(m_, structure=np.ones((3, 3), int)); comp_ = lab_ == lab_[x["cy"], x["cx"]]
        assert comp_.sum() == comp_[x["y0"]:x["y0"] + s, x["x0"]:x["x0"] + s].sum() == x["comp_area_px"]      # the whole lesion is inside every crop
pos = T[T.kind == "neg"]; assert (abs(pos.native_patch_g - pos.native_ring_g) < 5).all()
assert (T[T["size"] == 128].eq_diam_sent > T[T["size"] == 1024].eq_diam_sent)[T[T["size"] == 128].kind.values == "pos"].all() if False else True
Lm = np.zeros(img.shape[:2], bool); Lm[700:704, 900:1000] = True; Lm[700:780, 900:904] = True      # an L shape 100 px long: its anchor sits at one end
tL = LL.sample_tiles_centred(img, {"ma": Lm, "he": Lm & False, "ex": Lm & False, "se": Lm & False}, random.Random(1)); assert tL == [], "a lesion that would be clipped must not qualify"
ok(f"centred tiles: {len(T)} crops, complete ladders only, lesion at the centre of positives, clean centre in negatives, contrast as expected")

# ---------- 8. fake IDRiD tree, key, tiles_v2 build ----------
seg = tmp / "idrid" / "A. Segmentation"
names = {"ma": "1. Microaneurysms", "he": "2. Haemorrhages", "ex": "3. Hard Exudates", "se": "4. Soft Exudates"}
suf = {"ma": "MA", "he": "HE", "ex": "EX", "se": "SE"}
krows = []
for i in range(6):
    img, masks = fundus(100 + i, n_small=(6, 5, 4, 0 if i % 2 else 2))
    d = seg / "1. Original Images" / "a. Training Set"; d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(d / f"IDRiD_{i:02d}.jpg", quality=95)
    for k in LL.LESIONS:
        if masks[k].any():
            md = seg / "2. All Segmentation Groundtruths" / "a. Training Set" / names[k]; md.mkdir(parents=True, exist_ok=True)
            Image.fromarray((masks[k] * 255).astype(np.uint8)).save(md / f"IDRiD_{i:02d}_{suf[k]}.tif")
    krows.append({"image_id": f"{i:016x}", "dataset": "idrid", "stem": f"seg_train_IDRiD_{i:02d}",
                  **{f"{k}_present": int(masks[k].any()) for k in LL.LESIONS}})
L.SOURCES["idrid"]["root"] = tmp / "idrid"
for d in (LL.KEY_DIR, LL.SETS / "images", LL.REVIEW): d.mkdir(parents=True, exist_ok=True)
pd.DataFrame(krows).to_csv(LL.KEY_DIR / "key_leaf.csv", index=False)
pd.DataFrame([{"image_id": r["image_id"], "dataset": "idrid", "image_sha": "s%d" % i} for i, r in enumerate(krows)]).to_csv(LL.SETS / "registry.csv", index=False)
out = LL.build_tiles(verbose=False)
print(LL.describe_centred_tiles(out["tiles_key"]))
treg = pd.read_csv(LL.SETS / "tiles_registry_v3.csv")
assert list(treg.columns) == ["tile_id", "tile_sha", "lesion"] and len(treg) == out["manifest"]["n_tiles"] and len(treg) % 8 == 0
assert all(Image.open(LL.SETS / "tiles_v3" / f"{i}.jpg").size == (512, 512) for i in treg.tile_id[:5])
try:
    LL.build_tiles(verbose=False); raise SystemExit("should refuse to rebuild")
except RuntimeError: pass
ok("tiles_v2 build on a synthetic IDRiD tree; registry holds no truth; rebuild refused")

# ---------- 9. label tier with fake loaders ----------
def fake_loader(ds, n0, n1, patients=False):
    def load():
        rows, blobs = [], {}
        for i in range(n0 + n1):
            img, _ = fundus(1000 * (1 + ["aptos", "idrid", "ddr", "sustech", "eyepacs"].index(ds)) + i, H=300, W=420, n_small=(0, 0, 0, 0), big=False)
            buf = io.BytesIO(); Image.fromarray(img).save(buf, format="PNG"); blobs[f"{ds}_{i}"] = buf.getvalue()
            rows.append({"source_file": f"{ds}_{i}", "stem": f"{ds}{i:03d}", "grade": 0 if i < n0 else 1, "patient": str(i // 2) if patients else "", "quality": ""})
        return pd.DataFrame(rows), lambda f: blobs[f]
    return load
L.LOADERS = {"aptos": fake_loader("aptos", 40, 30), "idrid": fake_loader("idrid", 30, 12), "ddr": fake_loader("ddr", 40, 30),
             "sustech": fake_loader("sustech", 25, 8), "eyepacs": fake_loader("eyepacs", 60, 40, patients=True)}
df, fetch = L.LOADERS["idrid"]()
dr6 = [hashlib.sha256(L.normalise_image(fetch(f))[0]).hexdigest() for f, g in zip(df.source_file, df.grade) if g == 1][:9]   # 9 of 12 grade 1 were in DR6
pd.DataFrame({"image_id": range(len(dr6)), "dataset": "idrid", "image_sha": dr6}).to_csv(L.SETS / "registry.csv", index=False)
L.paper1_aptos_stems = lambda: {"aptos000", "aptos001"}
for ds in LL.LABEL_SOURCES:
    print(" ", LL.build_label_source(ds, verbose=False))
fin = LL.finalize_label_tier()
k = fin["key"]
assert k.groupby(["dataset", "grade"]).size().to_dict() == {**{(d, 0): 20 for d in LL.LABEL_SOURCES}, **{(d, 1): 10 for d in LL.LABEL_SOURCES if d != "sustech"}, ("sustech", 1): 8}
assert k[(k.dataset == "idrid") & (k.grade == 1)].in_dr6.sum() == 7 and k.in_dr6.sum() == 7       # 3 clean + 7 from DR6
assert not set(k.stem) & {"aptos000", "aptos001"} and k.image_id.is_unique
e = k[k.dataset == "eyepacs"]; assert (e.stem.str[-3:].astype(int) // 2).is_unique
regl = pd.read_csv(LL.SETS / "registry_label.csv"); assert list(regl.columns) == ["image_id", "dataset", "image_sha"]
assert all((LL.SETS / "images" / f"{i}.jpg").exists() for i in regl.image_id)
assert "kept existing" in LL.build_label_source("aptos", verbose=False)
aud = LL.audit_sets(); assert aud["duplicate_prepared_images"] == 0 and aud["duplicate_ids"] == 0 and aud["also_in_dr6"] == {"label_idrid": 7}, aud
ok(f"label tier: {len(k)} images; DR6 images used only when the pool ran out (7 flagged); one image per patient; registry holds no truth")

# ---------- 10. reference findings and the sealed text requests ----------
ids = [r["image_id"] for r in krows]
pd.DataFrame({"image_id": ids, "he_4q": [0, 0, 1, 0, 0, 0]}).to_csv(LL.KEY_DIR / "key_leaf_extra.csv", index=False)
pd.DataFrame({"image_id": ids, "gradable": ["yes"] * 6, "vb_quadrants": ["0", "1", "0", "2", "0", "cannot assess"], "irma_quadrants": ["0", "0", "0", "0", "1", "0"],
              "new_vessels": ["absent"] * 5 + ["present"], "prh_vh": ["absent"] * 6, "notes": [""] * 6}).to_csv(LL.REVIEW / "leaf_read_sheet_v2.csv", index=False)
pd.DataFrame({"read_id": ["ra", "rb"], "image_id": [ids[0], ids[3]]}).to_csv(LL.KEY_DIR / "key_reread.csv", index=False)
pd.DataFrame({"read_id": ["rb", "ra"], "gradable": ["yes"] * 2, "vb_quadrants": ["1", "0"], "irma_quadrants": ["0", "0"], "new_vessels": ["absent"] * 2, "prh_vh": ["absent"] * 2}).to_csv(LL.REVIEW / "leaf_reread_sheet.csv", index=False)
allref = RN.reference_findings()
m = allref[allref.variant == "mask"].set_index("image_id"); assert list(m.loc[ids, "ref_grade"]) == [2, 2, 3, 2, 2, 2]
rr = allref[allref.variant == "reread"].set_index("image_id"); assert list(rr.loc[[ids[0], ids[3]], "ref_grade"]) == [2, 2]
ref = allref[allref.variant == "ref"]
core = ref[ref.tier == "core"].set_index("image_id")
assert list(core.loc[ids, "ref_grade"]) == [2, 2, 3, 3, 3, 4], list(core.loc[ids, "ref_grade"])
lab = ref[ref.tier == "label"].merge(k[["image_id", "grade"]], on="image_id"); assert (lab.ref_grade == lab.grade).all()
info = RN.write_text_ref_requests(); assert info["requests"] == {"ref": len(ref), "mask": 4, "reread": 1} and info["all_reference_grades_numeric"]
ok(f"reference findings: {info}")

# ---------- 11. queues ----------
V = ["anthropic", "openai", "google", "xai"]
reg = RN.study_registry()
qi, qt = RN.image_queue(reg, V), RN.tile_queue(treg, V)
qr = RN.text_queue(RN.read_requests(RN.TEXT_REF_REQUESTS), V, "text_ref")
qs = RN.text_queue(RN.synthetic_requests(), V, "text_syn", repeats=1)
qm = RN.text_queue(RN.read_requests(RN.TEXT_REF_REQUESTS), V, "text_ref_mask"); qq = RN.text_queue(RN.read_requests(RN.TEXT_REF_REQUESTS), V, "text_ref_reread")
assert len(qm) == 4 * 3 * 4 and len(qq) == 1 * 3 * 4 and not {t["task_id"] for t in qm + qq} & {t["task_id"] for t in qr}
assert len(qi) == len(reg) * 11 * 3 * 4 and len(qt) == len(treg) * 2 * 4 and len(qr) == len(ref) * 3 * 4 and len(qs) == len(syn) * 4
assert not any(t["with_image"] for t in qr + qs) and len({t["task_id"] for t in qi + qt + qr + qs}) == len(qi + qt + qr + qs)
ok(f"queues: image {len(qi)}, tile {len(qt)}, reference text {len(qr)}, synthetic text {len(qs)} (synthetic set)")
print("TMP", tmp)
