"""End-to-end test with a synthetic DDR tree and fabricated model replies (no model call)."""
import json, random, sys
exec(open("<TESTS_DIR>/test_leaf.py").read().split("# ---------- 7. centred tiles")[0].split("# ---------- 1. rule against")[0])
exec("\n".join(l for l in open("<TESTS_DIR>/test_leaf.py").read().split("# ---------- 6. synthetic Drive layout ----------")[1].split("# ---------- 7. centred tiles")[0].splitlines()))
ddr = tmp / "ddr_dataset"; L.SOURCES["ddr"]["root"] = ddr
gl = []
for i in range(16):
    img, masks = fundus(500 + i, H=1400, W=1900, n_small=(5, 4, 3, 1), big=False)
    d = ddr / "lesion_segmentation" / "images" / "train"; d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(d / f"d{i:03d}.jpg", quality=95)
    g = ddr / "DR_grading" / "train"; g.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(g / f"d{i:03d}.jpg", quality=95)
    gl.append(f"d{i:03d}.jpg {i % 5}")
    for k, nm in LL._DDR_FOLDER.items():
        md = ddr / "lesion_segmentation" / "annotations" / "train" / nm; md.mkdir(parents=True, exist_ok=True)
        Image.fromarray((masks[k] * 255).astype(np.uint8)).save(md / f"d{i:03d}.tif")
(ddr / "DR_grading" / "train.txt").write_text("\n".join(gl))
LL.KEY_DIR.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"dataset": ["ddr"] * 3, "stem": ["seg_d000", "seg_d001", "seg_d002"]}).to_csv(LL.KEY_DIR / "key_leaf.csv", index=False)
print(RN.e2e_build(verbose=False)); print(RN.e2e_tiles(verbose=False)); print(RN.e2e_tiles(verbose=False))
V = ["anthropic", "openai", "google", "xai"]
import pandas as pd
img_q = RN.image_queue(pd.read_csv(RN.E2E / "registry.csv", dtype=str), V)
key = pd.read_csv(RN.E2E / "key_e2e.csv").set_index("image_id")
rng = random.Random(7)

def fake_reply(t):
    pid, v = t["prompt_id"], t["vendor"]
    noise = {"anthropic": 0.05, "openai": 0.1, "google": 0.15, "xai": 0.35}[v]
    if rng.random() < 0.02: return None                                    # transport failure
    if rng.random() < 0.02: return "I am not able to help with that."      # refusal
    if rng.random() < 0.02: return '{"answer": "present", "quarters": ["upper_left"'   # malformed JSON
    Q = list(RU.QUARTERS)
    if pid == "gradable": return json.dumps({"answer": "no" if rng.random() < 0.03 else "yes"})
    if pid == "forced": return json.dumps({"icdr_grade": rng.choice([1, 2, 2, 2, 3, "ungradable"]), "referable": True, "confidence": 0.7})
    def leaf(k):
        truth = bool(key.loc[t["image_id"], f"{k}_present"]) if k in LL.LESIONS else rng.random() < 0.15
        a = truth if rng.random() > noise else not truth
        if rng.random() < noise / 2: return {"answer": "cannot_assess", "quarters": []}
        if not a: return {"answer": "absent", "quarters": rng.choice([[], [], [], ["upper_left"]]) if v == "xai" else []}
        return {"answer": "present", "quarters": rng.choice([rng.sample(Q, rng.randint(1, 4)), rng.sample(Q, rng.randint(1, 4)), "uncertain", []])}
    if pid.startswith("leaf_"):
        j = leaf(pid[5:])
        if pid == "leaf_he" and rng.random() > 0.05:
            j["more_than_20_in_every_quarter"] = "no" if j["answer"] != "present" and rng.random() > 0.1 else rng.choice(["yes", "no", "no", "cannot_assess"])
        return "Here is my answer:\n```json\n" + json.dumps(j) + "\n```"
    if pid == "bundled":
        j = {k: leaf(k) for k in RU.ASKED_LEAVES}
        if v == "xai" and rng.random() < 0.3: j = {k: x["answer"] for k, x in j.items()}       # bare strings
        j.update(gradable="yes", he_more_than_20_in_every_quarter="no")
        return json.dumps(j)
    if pid.startswith("tile_"): return json.dumps({"answer": rng.choice(["present", "absent", "absent", "cannot_assess"])})
    if pid == "text":
        lv, g, n = RU.parse_findings_text(t["prompt"].split("Findings:\n")[1].split("\n\nGrading rule")[0])
        want = RU.rule_grade(lv, g)["grade"]
        if rng.random() < noise: want = rng.choice([0, 1, 2, 3, 4, "cannot_determine"])
        return json.dumps({"grade": "cannot_determine" if want == "cannot_assess" else want})

def log(run, queue):
    (RN.E2E / run).mkdir(parents=True, exist_ok=True)
    with open(RN.E2E / run / "calls.jsonl", "a") as fh:
        for t in queue:
            if t["vendor"] == "xai" and rng.random() < 0.01: continue     # a call that was never logged
            text = fake_reply(t)
            parsed, pstat = L.parse_json_reply(text) if text else (None, "no_response")
            rec = {k: t.get(k) for k in ("task_id", "stage", "arm", "vendor", "image_id", "dataset", "prompt_id", "rep", "queue_pos")}
            rec.update({"ok": text is not None, "text": text, "parsed": parsed, "served_model": "fake-" + t["vendor"], "finish_reason": "stop",
                        "prompt_sha": L.sha256_bytes(t["prompt"].encode())[:16]})
            fh.write(json.dumps(rec) + "\n")
log("run2_image", img_q)
q = RN.pilot3_queues(V)
print({k: len(v) for k, v in q.items()})
assert len(q["text_syn"]) == 187 * 3 * 4 and len(q["text_own"]) == 10 * 3 * 4 and len(q["text_ref"]) == 12 * 3 * 4 and len(q["text_ref_mask"]) == 3 * 3 * 4 and len(q["text_ref_reread"]) == 2 * 3 * 4
log("run3_tile", q["tile"])
log("run3_text", [x for k, v in q.items() if k != "tile" for x in v])
val = RN.validate_log(q["tile"], RN.E2E / "run3_tile"); assert val["clean"], val
# a duplicate, a record that was never scheduled and a record with the wrong prompt must all be caught
import json as _j
lines = (RN.E2E / "run3_tile" / "calls.jsonl").read_text().splitlines()
good = next(_j.loads(x) for x in lines if _j.loads(x)["ok"])
bad1 = dict(good); bad2 = {**good, "task_id": "not-in-schedule"}
other = next(_j.loads(x) for x in lines if _j.loads(x)["ok"] and _j.loads(x)["task_id"] != good["task_id"]); bad3 = {**other, "prompt_sha": "0" * 16}
(RN.E2E / "run3_tile_bad").mkdir(exist_ok=True)
(RN.E2E / "run3_tile_bad" / "calls.jsonl").write_text("\n".join(lines + [_j.dumps(bad1), _j.dumps(bad2), _j.dumps(bad3)]))
val = RN.validate_log(q["tile"], RN.E2E / "run3_tile_bad"); assert (val["duplicates"], val["not_scheduled"], val["mismatched"], val["clean"]) == (2, 1, 1, False), val
d, _ = RN.reconcile([{"task_id": str(i), "vendor": "x", "prompt_id": "forced", "arm": "image"} for i in range(981)],
                    [{"task_id": str(i), "vendor": "x", "prompt_id": "forced", "arm": "image", "ok": True, "parsed": {"icdr_grade": 2}} for i in range(961)])
assert not d.meets_floor.iloc[0] and d.usable.iloc[0] == 961                 # 961 of 981 is below 98% although it rounds to 0.980
print("PASS log validation catches duplicates, unscheduled and altered records; the 98% floor is compared before rounding")
print(RN.pilot3_report())

# ---------- open-weight model: reasoning first, answer after the closing tag ----------
assert RN.reply_json({"vendor": "qwen", "text": 'An example is {"answer": "present"}.</think>\n{"answer": "absent", "quarters": []}', "parsed": {"answer": "present"}}) == {"answer": "absent", "quarters": []}
assert RN.reply_json({"vendor": "qwen", "text": 'still thinking {"answer": "present"}', "parsed": {"answer": "present"}}) is None
assert RN.reply_json({"vendor": "openai", "text": '{"answer": "present"}', "parsed": {"answer": "present"}}) == {"answer": "present"}
def qlog(run_dir, queue, cut=()):
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "calls.jsonl", "w") as fh:
        for n, t in enumerate(queue):
            text = fake_reply({**t, "vendor": "anthropic"})
            wrong = '{"answer": "present", "quarters": ["superior_temporal"], "icdr_grade": 4, "grade": 4}'
            full = (f"Let me think. For example {wrong}" + ("" if n in cut else f"</think>\n\n{text}")) if text is not None else "thinking"
            rec = {k: t.get(k) for k in ("task_id", "stage", "arm", "vendor", "image_id", "dataset", "prompt_id", "rep", "queue_pos")}
            rec.update({"ok": True, "text": full, "parsed": json.loads(wrong), "served_model": "Qwen/fake@rev", "finish_reason": "length" if n in cut else "stop",
                        "prompt_sha": L.sha256_bytes(t["prompt"].encode())[:16], "usage": {"completion_tokens": 900}})
            fh.write(json.dumps(rec) + "\n")
q1 = RN.qwen_pilot_queue(1)
import shutil
for d_ in (RN.QWEN_STAGE1, RN.QWEN_STAGE2): shutil.rmtree(d_, ignore_errors=True)
RN.QWEN_OWN.write_text("")                                              # what a failed first attempt leaves behind
try:
    RN.qwen_pilot_queue(2); raise SystemExit("stage 2 must refuse before stage 1 has finished")
except RuntimeError as e: assert "stage 1 is not finished" in str(e)
assert RN.qwen_pilot_report() == "no calls logged yet"
assert len(q1) == 10 * 11 * 3 + len(q["tile"]) // 4 + 187 * 3 + 17 * 3 and {t["vendor"] for t in q1} == {"qwen"}
assert {t["dataset"] for t in q1 if t["arm"] == "tile"} == {"tiles"} and all((RN.E2E / f"tiles_{LL.TILE_SET}" / f"{t['image_id']}.jpg").exists() for t in q1 if t["arm"] == "tile")
qlog(RN.QWEN_STAGE1, q1, cut={3, 4})
print(RN.qwen_pilot_report()[:600])
q2 = RN.qwen_pilot_queue(2); assert len(q2) == 30
qlog(RN.QWEN_STAGE2, q2)
rp = RN.qwen_pilot_report(); print(rp)
assert '"clean": true' in rp and "stage 2 not run" not in rp
print("PASS open-weight pilot: answer read after the reasoning tag, cut-off replies unusable, two stages scheduled and reported")

# ---------- the study driver, rehearsed on the pilot world (no study material) ----------
import leaf_study as ST
w = ST.world("rehearsal")
for p_ in (w["own"], w["freeze"], w["qwen_own"], w["qwen_freeze"]):
    if p_.exists(): p_.unlink()
shutil.rmtree(w["qwen_dirs"][1], ignore_errors=True); shutil.rmtree(w["qwen_dirs"][2], ignore_errors=True)
q1 = ST.stage1_queues(w)
assert {a: len(x) for a, x in q1.items()} == {"image": 10 * 11 * 3 * 4, "tile": len(q["tile"]), "text": (187 + 17) * 3 * 4}
try:
    ST.stage2_queue(w); raise SystemExit("stage 2 must not exist before it is prepared")
except RuntimeError as e: assert "not been prepared" in str(e)
try:
    ST.prepare_stage2(w); raise SystemExit("unanswered image calls must stop stage 2 unless accepted")
except RuntimeError as e: assert "unanswered calls remain" in str(e) and not w["own"].exists()
info = ST.prepare_stage2(w, accept_incomplete=True)
assert info["n"] == 40 and info["file"] == "written" and info["image_calls_unanswered"] > 0
assert ST.prepare_stage2(w, accept_incomplete=True)["file"] == "kept"
c = ST.check(w); assert c["clean"] and not c["complete"] and c["stage2_prepared"], c
assert sorted(t["task_id"] for t in ST.stage2_queue(w)) == sorted(t["task_id"] for t in q["text_own"])     # the same calls the third pilot made
try:
    ST.freeze(w); raise SystemExit("an unfinished run must not freeze unless accepted")
except RuntimeError as e: assert "unanswered" in str(e)
fz = ST.freeze(w, accept_incomplete=True); assert fz["unanswered"]["image"] > 0 and ST.freeze(w, accept_incomplete=True) == fz and ST.frozen_ok(w) == fz
keep_log = (w["dirs"]["tile"] / "calls.jsonl").read_text()
(w["dirs"]["tile"] / "calls.jsonl").write_text(keep_log + keep_log.splitlines()[0].replace('"ok": true', '"ok": false') + "\n")
for f_ in (lambda: ST.frozen_ok(w), lambda: ST.freeze(w, accept_incomplete=True)):
    try:
        f_(); raise SystemExit("a log changed after the freeze must be refused")
    except RuntimeError as e: assert "frozen" in str(e)
(w["dirs"]["tile"] / "calls.jsonl").write_text(keep_log); ST.frozen_ok(w)
(w["dirs"]["image"] / "served_model_lock.json").write_text('{"openai": "a"}'); (w["dirs"]["text"] / "served_model_lock.json").write_text('{"openai": "b"}')
assert not ST.check(w)["clean"] and not ST.served_models(w["dirs"])["agree"]                             # one vendor, two served models
(w["dirs"]["text"] / "served_model_lock.json").write_text('{"openai": "a"}'); assert ST.check(w)["clean"]
for d_ in ("image", "text"): (w["dirs"][d_] / "served_model_lock.json").unlink()
try:
    ST.score(w); raise SystemExit("only the study world is scored")
except RuntimeError as e: assert "only the study world" in str(e)
# open-weight model in two shards
qq = ST.qwen_queue(w, 1); assert len(qq) == len(RN.qwen_pilot_queue(1)) and sorted(t["task_id"] for t in qq) == sorted(t["task_id"] for t in RN.qwen_pilot_queue(1))
assert sorted(qq[0::2] + qq[1::2], key=lambda t: t["task_id"]) == qq
qlog(ST.qwen_shard_dir(w, 1, 0, 2), qq[0::2])
try:
    ST.qwen_prepare_stage2(w); raise SystemExit("half a stage must not start stage 2")
except RuntimeError as e: assert "unanswered" in str(e)
qlog(ST.qwen_shard_dir(w, 1, 1, 2), qq[1::2])
m1 = ST.qwen_merge(w, 1); assert m1["clean"] and m1["complete"], m1
assert ST.qwen_prepare_stage2(w)["n"] == 10 and len(ST.qwen_queue(w, 2)) == 30
qlog(ST.qwen_shard_dir(w, 2, 0, 1), ST.qwen_queue(w, 2))
qf = ST.qwen_freeze(w); assert qf["unanswered"] == {"stage1": 0, "stage2": 0} and ST.qwen_freeze(w) == qf and ST.frozen_ok(w, "qwen_freeze") == qf
sd = ST.scoring_logs(w)
assert {r["vendor"] for r in RN.read_calls(sd["image"])} == {"anthropic", "google", "openai", "xai", "qwen"} and len(RN.read_calls(sd["text"])) == len(RN.read_calls(w["dirs"]["text"])) + (204 + 10) * 3
print("PASS study driver on the pilot world: stage 2 and the freeze refuse unfinished or altered logs, one served model per vendor, open-weight shards merge and freeze, scoring reads only frozen logs")
