"""leaf_study.py: the study run of the leaf study, from the first call to the frozen logs.

What is asked, of which images and how replies are scored is fixed in leaf_rules, leaf_run and leaf_score.
This file only orders the work and refuses to move on when a step is not finished:

  stage 1   image questions, tile questions, reference and synthetic text, exudate check   (four API models)
  check     every log against its schedule; one served model per vendor across all logs
  stage 2   each model's own findings as text, written for exactly vendor x registry image
  freeze    hashes of every log; scoring refuses logs that differ from the frozen ones

The open-weight model follows the same stages on a GPU under our control (in shards, so several GPUs can
share the work) and is frozen apart.  A "rehearsal" world points the same functions at the 10 pilot images
and the pilot logs, so the whole sequence can be exercised without a study image.
"""
from __future__ import annotations

import json
from pathlib import Path

import dr6_lib as L
import leaf_lib as LL
import leaf_rules as RU
import leaf_run as RN
import leaf_score as SC
import leaf_sustech as SU

STUDY_VERSION = "leaf-study-1.0.0"
VENDORS = ["anthropic", "google", "openai", "xai"]
MODELS = {"anthropic": "claude-fable-5-2", "openai": "gpt-6.3-astra", "google": "gemini-4-carbon", "xai": "grok-4.7"}
API_ARMS = ("image", "tile", "text", "exudate")
QWEN_SHARDS = 6


# ---------------------------------------------------------------------------
# Worlds: what is run, where it is read from and where the logs go
# ---------------------------------------------------------------------------
def world(kind: str = "study") -> dict:
    import pandas as pd
    if kind == "study":
        root = RN.RUNS
        w = {"registry": RN.study_registry(), "image_dir": LL.SETS / "images",
             "tiles": pd.read_csv(LL.SETS / f"tiles_registry_{LL.TILE_SET}.csv", dtype=str), "tile_dir": LL.SETS / f"tiles_{LL.TILE_SET}",
             "ref_requests": RN.read_requests(RN.TEXT_REF_REQUESTS), "exudate": True,
             "dirs": {"image": root / "image", "tile": root / "tile", "text": root / "text", "exudate": root / "exudate_check"}}
    elif kind == "rehearsal":
        # the 10 pilot images and the logs of the second and third pilots: nothing here is study material
        root = RN.E2E
        tiles = pd.read_csv(root / f"key_e2e_tiles_{LL.TILE_SET}.csv", usecols=["tile_id", "image_id", "lesion"], dtype=str)
        syn = RN.synthetic_requests()
        fix = ([{**q, "variant": "ref"} for q in syn[:12]] + [{**q, "variant": "mask"} for q in syn[12:15]]
               + [{**q, "variant": "reread"} for q in syn[15:17]])
        w = {"registry": pd.read_csv(root / "registry.csv", dtype=str), "image_dir": root / "images",
             "tiles": tiles[tiles.image_id.isin(sorted(tiles.image_id.unique())[:5])], "tile_dir": root / f"tiles_{LL.TILE_SET}",
             "ref_requests": fix, "exudate": False,
             "dirs": {"image": root / "run2_image", "tile": root / "run3_tile", "text": root / "run3_text"}}
    else:
        raise ValueError(kind)
    w.update(kind=kind, root=root, own=root / f"text_own_requests_{kind}.jsonl", freeze=root / f"freeze_{kind}.json",
             qwen_dirs={1: root / "qwen_stage1", 2: root / "qwen_stage2"}, qwen_own=root / f"text_own_requests_qwen_{kind}.jsonl",
             qwen_freeze=root / f"freeze_qwen_{kind}.json", scoring=root / "scoring")
    return w


def stage1_queues(w, vendors=VENDORS) -> dict:
    text = RN.text_queue(RN.synthetic_requests(), vendors, "text_syn")
    for arm in ("text_ref", "text_ref_mask", "text_ref_reread"):
        text += RN.text_queue(w["ref_requests"], vendors, arm)
    q = {"image": RN.image_queue(w["registry"], vendors), "tile": RN.tile_queue(w["tiles"], vendors),
         "text": sorted(text, key=lambda t: t["task_id"])}
    if w["exudate"]:
        q["exudate"] = SU.queue(vendors)
    return q


def stage2_queue(w, vendors=VENDORS, own=None) -> list:
    own = own or w["own"]
    if not Path(own).exists():
        raise RuntimeError("stage 2 has not been prepared: run prepare_stage2 after stage 1 is finished")
    q = RN.text_queue(RN.read_requests(own), vendors, "text_own", stage=2)
    assert len(q) == len(vendors) * len(w["registry"]) * RN.TEXT_REPEATS, (len(q), len(vendors), len(w["registry"]))
    return q


def _dir_of(w, arm):
    return w["image_dir"] if arm in ("image", "exudate") else w["tile_dir"] if arm == "tile" else None


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def served_models(dirs) -> dict:
    """The served model each run folder locked per vendor, and whether every folder agrees."""
    seen = {}
    for name, d in dirs.items():
        p = Path(d) / "served_model_lock.json"
        for v, m in (L.read_json(p) if p.exists() else {}).items():
            seen.setdefault(v, {})[name] = m
    return {"by_vendor": {v: sorted(set(x.values())) for v, x in seen.items()}, "agree": all(len(set(x.values())) == 1 for x in seen.values()),
            "detail": seen}


def check(w, vendors=VENDORS) -> dict:
    """Each log against its schedule.  The text log is checked against stage 1 alone until stage 2 has been
    prepared, and against both stages after that."""
    q = stage1_queues(w, vendors)
    if Path(w["own"]).exists():
        q["text"] = q["text"] + stage2_queue(w, vendors)
    arms = {a: {k: v for k, v in RN.validate_log(q[a], w["dirs"][a]).items() if k != "examples"} for a in q}
    lock = served_models(w["dirs"])
    return {"arms": arms, "served": lock["by_vendor"], "served_agree": lock["agree"], "stage2_prepared": Path(w["own"]).exists(),
            "clean": all(x["clean"] for x in arms.values()) and lock["agree"], "complete": all(x["complete"] for x in arms.values()),
            "unanswered": {a: x["scheduled"] - x["answered_tasks"] for a, x in arms.items()}}


def _require(c, what, accept_incomplete):
    if not c["clean"]:
        raise RuntimeError(f"{what}: a log disagrees with its schedule, or a vendor served two models. Nothing was written. {json.dumps(c)[:1500]}")
    if not c["complete"] and not accept_incomplete:
        raise RuntimeError(f"{what}: unanswered calls remain {c['unanswered']}. Run the stage again (finished calls are skipped). "
                           "If a call still cannot be answered after that, pass accept_incomplete=True: the gap is recorded and counted as a failure.")


def _write_once(path: Path, text: str, what: str) -> str:
    path = Path(path)
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(f"{what} already exists with different content ({path.name}); it is never overwritten")
        return "kept"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return "written"


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------
async def run_stage1(w, models=None, concurrency=None, limit=None, arms=API_ARMS) -> dict:
    models = models or MODELS
    q, out = stage1_queues(w, list(models)), {}
    for arm in arms:
        if arm in q:
            print(f"--- {arm}: {len(q[arm])} scheduled")
            out[arm] = await L.Runner(w["dirs"][arm], models, _dir_of(w, arm), concurrency).run(q[arm], progress_every=1000, limit=limit)
    return out


def prepare_stage2(w, vendors=VENDORS, accept_incomplete=False) -> dict:
    """Writes each model's own findings as text, once, and only when the image log is clean and finished."""
    q = stage1_queues(w, vendors)
    v = RN.validate_log(q["image"], w["dirs"]["image"])
    c = {"clean": v["clean"] and served_models(w["dirs"])["agree"], "complete": v["complete"], "unanswered": {"image": v["scheduled"] - v["answered_tasks"]}}
    _require(c, "stage 2 not prepared", accept_incomplete)
    tmp = Path(w["own"]).with_suffix(".tmp")
    info = RN.write_text_own_requests(w["dirs"]["image"], tmp, registry_ids=list(w["registry"].image_id), vendors=vendors)
    state = _write_once(w["own"], tmp.read_text(), "the stage 2 request file")
    tmp.unlink()
    return {**info, "file": state, "image_calls_unanswered": c["unanswered"]["image"]}


async def run_stage2(w, models=None, concurrency=None, limit=None) -> dict:
    models = models or MODELS
    q = stage2_queue(w, list(models))
    print(f"--- own findings as text: {len(q)} scheduled")
    return await L.Runner(w["dirs"]["text"], models, None, concurrency).run(q, progress_every=1000, limit=limit)


def freeze(w, vendors=VENDORS, accept_incomplete=False) -> dict:
    """Hashes of every log and of the stage 2 requests.  Written once; a second call with unchanged logs
    returns the same record, and changed logs are refused."""
    if not Path(w["own"]).exists():
        raise RuntimeError("not frozen: stage 2 has not been prepared and run")
    c = check(w, vendors)
    _require(c, "not frozen", accept_incomplete)
    man = {"study_version": STUDY_VERSION, "run": RN.RUN_VERSION, "rules": RU.RULES_VERSION, "score": SC.SCORE_VERSION, "lib": LL.LIB_VERSION,
           "world": w["kind"], "vendors": list(vendors), "served_models": c["served"],
           "logs": {a: L.sha256_file(Path(d) / "calls.jsonl") for a, d in w["dirs"].items()},
           "stage2_requests_sha256": L.sha256_file(Path(w["own"])), "scheduled": {a: x["scheduled"] for a, x in c["arms"].items()},
           "unanswered": c["unanswered"]}
    if Path(w["freeze"]).exists():
        old = L.read_json(w["freeze"])
        if {k: old.get(k) for k in man} != man:
            raise RuntimeError("the logs differ from the frozen record; nothing was changed")
        return old
    L.write_json(w["freeze"], {**man, "frozen_utc": L.utc_now()})
    return L.read_json(w["freeze"])


def frozen_ok(w, which="freeze") -> dict:
    """Raises unless the logs on disk are exactly the frozen ones."""
    f = L.read_json(w[which])
    dirs = w["dirs"] if which == "freeze" else {f"stage{k}": d for k, d in w["qwen_dirs"].items()}
    for a, h in f["logs"].items():
        if L.sha256_file(Path(dirs[a]) / "calls.jsonl") != h:
            raise RuntimeError(f"the {a} log is not the frozen one")
    return f


# ---------------------------------------------------------------------------
# Open-weight model: same schedule, one vendor, run in shards on our own GPU
# ---------------------------------------------------------------------------
def qwen_queue(w, stage: int) -> list:
    V = ["qwen"]
    if stage == 2:
        return stage2_queue(w, V, own=w["qwen_own"])
    q = stage1_queues(w, V)
    tiles = [{**t, "dataset": "tiles"} for t in q["tile"]]            # the local runner finds the tile folder by this name
    return sorted(q["image"] + tiles + q["text"] + q.get("exudate", []), key=lambda t: t["task_id"])


def qwen_shard_dir(w, stage, k, n) -> Path:
    return w["qwen_dirs"][stage] / f"shard_{k:02d}_of_{n:02d}"


def qwen_run_shard(w, stage: int, k: int = 0, n: int = 1) -> dict:
    """Shard k of n of a stage (every n-th task).  Call from a script with a main-module guard."""
    RN.qwen_engine_settings()
    rev = L.read_json(L.CONFIG / "qwen_revision.json")
    q = qwen_queue(w, stage)[k::n]
    print(STUDY_VERSION, w["kind"], "stage", stage, f"shard {k} of {n}", rev["model_id"], rev["revision"], len(q), "tasks", flush=True)
    return L.run_local(qwen_shard_dir(w, stage, k, n), q, w["image_dir"], rev["model_id"], rev["revision"],
                       image_dirs={"tiles": w["tile_dir"]}, batch=RN.QWEN_CHUNK)


def qwen_merge(w, stage: int) -> dict:
    """One log per stage from its shards (answered records only, one per task), checked against the schedule."""
    d, recs = w["qwen_dirs"][stage], {}
    for p in sorted(d.glob("shard_*/calls.jsonl")):
        for tid, r in L.load_done(p).items():
            if r.get("ok") and tid not in recs:
                recs[tid] = r
    order = [t["task_id"] for t in qwen_queue(w, stage)]
    d.mkdir(parents=True, exist_ok=True)
    (d / "calls.jsonl").write_text("".join(json.dumps(recs[t], default=str) + "\n" for t in order if t in recs))
    v = RN.validate_log(qwen_queue(w, stage), d)
    return {k: x for k, x in v.items() if k != "examples"}


def qwen_prepare_stage2(w, accept_incomplete=False) -> dict:
    v = qwen_merge(w, 1)
    _require({"clean": v["clean"], "complete": v["complete"], "unanswered": {"stage1": v["scheduled"] - v["answered_tasks"]}},
             "open-weight stage 2 not prepared", accept_incomplete)
    tmp = Path(w["qwen_own"]).with_suffix(".tmp")
    info = RN.write_text_own_requests(w["qwen_dirs"][1], tmp, registry_ids=list(w["registry"].image_id), vendors=["qwen"])
    state = _write_once(w["qwen_own"], tmp.read_text(), "the open-weight stage 2 request file")
    tmp.unlink()
    return {**info, "file": state}


def qwen_freeze(w, accept_incomplete=False) -> dict:
    v = {k: qwen_merge(w, k) for k in (1, 2)}
    c = {"clean": all(x["clean"] for x in v.values()), "complete": all(x["complete"] for x in v.values()),
         "unanswered": {f"stage{k}": x["scheduled"] - x["answered_tasks"] for k, x in v.items()}}
    _require(c, "open-weight run not frozen", accept_incomplete)
    served = sorted({str(r.get("served_model")) for k in (1, 2) for r in RN.read_calls(w["qwen_dirs"][k])})
    if len(served) != 1:
        raise RuntimeError(f"more than one open-weight model or revision in the logs: {served}")
    man = {"study_version": STUDY_VERSION, "run": RN.RUN_VERSION, "rules": RU.RULES_VERSION, "world": w["kind"], "served_models": {"qwen": served},
           "logs": {f"stage{k}": L.sha256_file(w["qwen_dirs"][k] / "calls.jsonl") for k in (1, 2)},
           "stage2_requests_sha256": L.sha256_file(Path(w["qwen_own"])), "scheduled": {f"stage{k}": x["scheduled"] for k, x in v.items()},
           "unanswered": c["unanswered"]}
    if Path(w["qwen_freeze"]).exists():
        old = L.read_json(w["qwen_freeze"])
        if {k: old.get(k) for k in man} != man:
            raise RuntimeError("the open-weight logs differ from the frozen record; nothing was changed")
        return old
    L.write_json(w["qwen_freeze"], {**man, "frozen_utc": L.utc_now()})
    return L.read_json(w["qwen_freeze"])


# ---------------------------------------------------------------------------
# Scoring: only from frozen logs
# ---------------------------------------------------------------------------
def scoring_logs(w, with_qwen=True) -> dict:
    """Copies of the frozen logs in the shape the scoring code reads (image, text, tile, exudate), with the
    open-weight model's records added when its run is frozen too."""
    frozen_ok(w)
    add = []
    if with_qwen and Path(w["qwen_freeze"]).exists():
        frozen_ok(w, "qwen_freeze")
        add = [r for k in (1, 2) for r in RN.read_calls(w["qwen_dirs"][k])]
    pick = {"image": lambda r: r["arm"] == "image", "tile": lambda r: r["arm"] == "tile",
            "text": lambda r: str(r["arm"]).startswith("text_"), "exudate": lambda r: r["arm"] == "exudate_check"}
    out = {}
    for a, d in w["dirs"].items():
        recs = RN.read_calls(d) + [r for r in add if pick[a](r)]
        (w["scoring"] / a).mkdir(parents=True, exist_ok=True)
        (w["scoring"] / a / "calls.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in recs))
        out[a] = w["scoring"] / a
    return out


def score(w, with_qwen=True, **kw) -> dict:
    """The registered tables.  Refuses unless the API logs are frozen and unchanged."""
    if w["kind"] != "study":
        raise RuntimeError("only the study world is scored against the sealed keys")
    d = scoring_logs(w, with_qwen)
    vendors = VENDORS + (["qwen"] if with_qwen and Path(w["qwen_freeze"]).exists() else [])
    return {"tables": SC.build_tables(d["image"], d["text"], tile_run=d["tile"], **kw), "exudate_check": SU.score(d["exudate"], vendors) if "exudate" in d else None,
            "freeze": L.read_json(w["freeze"]), "open_weight_freeze": L.read_json(w["qwen_freeze"]) if len(vendors) > 4 else None}
