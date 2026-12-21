import sys, tempfile, random, json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path[:0] = ["<LEAF_CODE_DIR>", "<COMPANION_CODE_DIR>"]
import dr6_lib as L, leaf_lib as LL, leaf_rules as RU, leaf_run as RN, leaf_sustech as SU
tmp = Path(tempfile.mkdtemp()); raw = tmp / "sustech_raw"
(raw / "originalImages").mkdir(parents=True); (raw / "exudatesLabels").mkdir()
L.SOURCES["sustech"]["local"] = raw
LL.ROOT = tmp / "leaf"; LL.KEY_DIR = LL.ROOT / "_KEY"; LL.SETS = LL.ROOT / "sets"; L.SETS = tmp / "dr6sets"
for d in (LL.KEY_DIR, LL.SETS, L.SETS): d.mkdir(parents=True)
rows = []
for n in range(1, 91):
    g = 0 if n <= 20 else 1 if n <= 25 else 2 + (n % 3)
    r = np.random.default_rng(n); a = np.zeros((300, 400, 3), np.uint8); a[40:260, 60:340] = (150, 90, 40); a = (a + r.integers(0, 9, a.shape)).astype(np.uint8)
    Image.fromarray(a).save(raw / "originalImages" / f"{n:04d}.jpg", quality=95)
    rows.append({"Fundus_images": f"{n:04d}.jpg", "eye": 0, "grade": g})
    if g >= 2:
        names = ["ex"] * 3 if n % 4 == 0 else ["se"] if n % 4 == 1 and n < 50 else ["ex", "se", "ex"]
        (raw / "exudatesLabels" / f"{n:04d}.xml").write_text("<annotation><filename>left_1.jpg</filename>" + "".join(f"<object>\n\t<name>{x}</name><bndbox/></object>" for x in names) + "</annotation>")
pd.DataFrame(rows).to_csv(raw / "originalImages" / "drLabels.csv", index=False)
df, fetch = SU.listing(); print(SU.describe(df))
assert set(df[df.grade < 2].pattern) == {"none"} and SU.box_counts(raw / "exudatesLabels" / "0028.xml") == {"ex": 3, "se": 0, "other": 0}
dr6 = [__import__("hashlib").sha256(L.normalise_image(fetch(f))[0]).hexdigest() for f in df[df.pattern == "se_only"].source_file]
pd.DataFrame({"image_id": range(len(dr6)), "dataset": "sustech", "image_sha": dr6}).to_csv(L.SETS / "registry.csv", index=False)
man = SU.build(verbose=False); print(man["by_pattern"], man["in_dr6"])
key = pd.read_csv(LL.KEY_DIR / "key_sustech.csv", dtype={"image_id": str})
assert man["by_pattern"]["ex_only"]["taken"] == 16 and man["by_pattern"]["both"]["taken"] == 16 and key[key.pattern == "se_only"].in_dr6.all() and key.in_dr6.sum() == len(key[key.pattern == "se_only"])
assert list(pd.read_csv(LL.SETS / "registry_sustech.csv").columns) == ["image_id", "dataset", "image_sha"]
V = ["anthropic", "openai", "google", "xai"]; q = SU.queue(V); assert len(q) == len(key) * 2 * 3 * 4 and len({t["task_id"] for t in q}) == len(q)
rng = random.Random(1); k = key.set_index("image_id"); (tmp / "run").mkdir()
with open(tmp / "run" / "calls.jsonl", "w") as fh:
    for t in q:
        truth = bool(k.loc[t["image_id"], t["prompt_id"][5:] + "_present"]); a = truth if rng.random() > (0.4 if t["vendor"] == "xai" else 0.05) else not truth
        j = {"answer": "present", "quarters": ["upper_left"]} if a else {"answer": "absent", "quarters": []}
        fh.write(json.dumps({**{x: t[x] for x in ("task_id", "arm", "vendor", "image_id", "prompt_id", "rep")}, "ok": True, "text": json.dumps(j), "parsed": j}) + "\n")
s = SU.score(tmp / "run", V); print({v: {kk: (x["present"]["rate_all"], x["absent"]["rate_all"]) for kk, x in d["all"].items()} for v, d in s.items()})
assert s["anthropic"]["all"]["se"]["absent"]["n"] == 16 and s["anthropic"]["all"]["ex"]["present"]["rate_all"] > s["xai"]["all"]["ex"]["present"]["rate_all"]
assert s["anthropic"]["without_dr6_images"]["ex"]["absent"]["n"] == 0 and all(t["arm"] == "exudate_check" for t in q)
assert RN.own_findings([{**t, "ok": True, "parsed": {"answer": "absent", "quarters": []}} for t in q]) == []      # these calls never enter the own-findings stage
print("PASS SUSTech exudate check: box truth with annotated negatives, DR6 images only when a pattern runs out, registry holds no truth")
