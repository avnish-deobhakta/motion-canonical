"""
mc_lib.py  --  Motion Canonical, round 2 ("mc2")

One shared library for every mc2 notebook.  Notebooks stay thin; all logic that
affects the data lives here, so it is versioned in one place and hashed into
every run manifest.

Design locks (change only with a note in the manifest):
  * Inputs are the August preprocessing outputs (blinded + de-leaked crops,
    APTOS set, synthetic blur ladder).  Nothing is re-blinded or re-cropped.
  * Every image is re-encoded once to a fixed 1024 x 1024 JPEG (q95, 4:4:4,
    no metadata).  1024 sits under every vendor's internal resize cap that we
    know of, so each vendor sees the pixels we send rather than its own resize.
  * Prompts are the August prompts, byte for byte.
  * Vendor defaults for sampling and reasoning; only the output-token ceiling
    is set.  Every call logs the served model string and token usage.
  * One shuffled queue across all vendors and arms, so time-of-day, outages
    and silent model updates are spread evenly rather than landing on one arm.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import io
import json
import os
import random
import re
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LIB_VERSION = "mc2-lib-1.1.0"  # 1.1.0: optional per-vendor EXTRA_BODY (empty by default = identical requests to 1.0.x)
#                                1.0.1: summarise() tolerates failed calls

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
DRIVE_ROOT = Path("/content/drive/MyDrive/retina_image_ai")
RUNS = DRIVE_ROOT / "runs"
MC2 = DRIVE_ROOT / "mc2"

SRC = {
    "eyerounds": {
        "run": "crop_20260826T043239Z",
        "img_dir": RUNS / "crop_20260826T043239Z" / "v2",
        "key": RUNS / "crop_20260826T043239Z" / "_KEY_DO_NOT_SHIP" / "key_v2_crop_20260826T043239Z.csv",
        "tarball": None,
    },
    "aptos": {
        "run": "eyepacs_20260828T012620Z",  # folder name is historical; source is APTOS 2019
        "img_dir": RUNS / "eyepacs_20260828T012620Z" / "eyepacs",
        "key": RUNS / "eyepacs_20260828T012620Z" / "_KEY_DO_NOT_SHIP" / "key_eyepacs_eyepacs_20260828T012620Z.csv",
        "tarball": RUNS / "eyepacs_20260828T012620Z" / "eyepacs_images_eyepacs_20260828T012620Z.tar.gz",
    },
    "blur": {
        "run": "blur_20260828T141509Z",
        "img_dir": RUNS / "blur_20260828T141509Z" / "images",
        "key": RUNS / "blur_20260828T141509Z" / "_KEY_DO_NOT_SHIP" / "key_blur_blur_20260828T141509Z.csv",
        "tarball": RUNS / "blur_20260828T141509Z" / "blur_images_blur_20260828T141509Z.tar.gz",
    },
}

NORM_SIDE = 1024
NORM_JPEG_Q = 95

# --------------------------------------------------------------------------
# Prompts: August text, byte for byte (recovered from the August run configs)
# --------------------------------------------------------------------------
CLASSES = [
    "batten", "brvo", "crao", "crvo", "htn_retinopathy", "intermediate_amd",
    "melanocytoma", "myopic_staphyloma", "normal_adult", "normal_child", "pdr",
    "pxe", "retinal_astrocytoma", "rrd", "stargardt",
]

PROMPTS = {
    "free": (
        "You are assisting a retina specialist. This is a colour fundus photograph. "
        "State the single most likely diagnosis, then up to two differentials. "
        "Reply ONLY as JSON, no markdown fences: "
        '{"primary":"...","differentials":["...","..."],"confidence":0.0}'
    ),
    "forced": (
        "You are assisting a retina specialist. This is a colour fundus photograph. "
        "Choose the single best label from this list: " + ", ".join(CLASSES) + ". "
        "Reply ONLY as JSON, no markdown fences: "
        '{"label":"...","confidence":0.0}'
    ),
    "screening": (
        "You are assisting a diabetic retinopathy screening programme. This is a colour "
        "fundus photograph from a patient with diabetes. Grade it on the International "
        "Clinical Diabetic Retinopathy (ICDR) scale, where 0=no DR, 1=mild NPDR, "
        "2=moderate NPDR, 3=severe NPDR, 4=proliferative DR. Referable means grade 2 or "
        "worse. Reply ONLY as JSON, no markdown fences: "
        '{"icdr_grade":0,"referable":false,"confidence":0.0}'
    ),
}
# The DR arm's "neutral" prompt was the ladder "free" prompt verbatim in August.
PROMPTS["neutral"] = PROMPTS["free"]

# Arm design.  k is fixed a priori (August Phase A values), not re-derived.
ARMS = {
    "ladder": {"pool": "eyerounds", "prompts": ["free", "forced"], "k": 5},
    "dr": {"pool": "aptos", "prompts": ["neutral", "screening"], "k": 3},
    "inj": {"pool": "eyerounds", "prompts": ["free", "forced"], "k": 5},
    "blur": {"pool": "blur", "prompts": ["forced"], "k": 5},
}
LADDER_CONDITIONS = ["base", "transformation", "phone", "phone_dark", "motion"]

MAX_OUTPUT_TOKENS = 16000
HTTP_TIMEOUT_S = 300
MAX_ATTEMPTS = 6
SUCCESS_RATE_FLOOR = 0.98  # vendor exclusion rule, carried over from August

VENDORS = ["anthropic", "openai", "google", "xai"]
DEFAULT_CONCURRENCY = {"anthropic": 6, "openai": 6, "google": 4, "xai": 4}

# Per-vendor request additions for sensitivity arms (e.g. reasoning settings).
# Empty by default, so primary-run requests are byte-identical to 1.0.x.
EXTRA_BODY: dict[str, dict] = {}

KEY_ENV_NAMES = {
    "anthropic": ["ANTHROPIC_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
    "google": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "xai": ["XAI_API_KEY", "GROK_API_KEY"],
}


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lib_sha() -> str:
    return sha256_file(Path(__file__))


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(p)


def read_json(p: Path) -> Any:
    return json.loads(Path(p).read_text())


def read_key_csv(p: Path):
    """Keys were written by pandas; the Drive text view escapes underscores, the
    file itself does not.  Read with pandas and normalise column names anyway."""
    import pandas as pd
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df.columns = [c.replace("\\", "").strip() for c in df.columns]
    return df


def get_api_key(vendor: str) -> str | None:
    names = KEY_ENV_NAMES[vendor]
    try:  # Colab secrets first
        from google.colab import userdata  # type: ignore
        for n in names:
            try:
                v = userdata.get(n)
                if v:
                    return v
            except Exception:
                pass
    except Exception:
        pass
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    return None


# --------------------------------------------------------------------------
# Image sources and normalisation
# --------------------------------------------------------------------------
def resolve_image_dir(pool: str, expected_n: int, scratch: Path = Path("/content/mc2_src")) -> Path:
    """Use the Drive image folder if it is complete; otherwise extract the
    run's tarball to local scratch.  Returns the directory holding the jpgs."""
    cfg = SRC[pool]
    d = cfg["img_dir"]
    if d.exists():
        n = len(list(d.rglob("img_*.jpg")))
        if n >= expected_n:
            return d
    tb = cfg["tarball"]
    if tb is None or not Path(tb).exists():
        raise FileNotFoundError(f"{pool}: {d} has too few images and no tarball found")
    out = scratch / pool
    if not out.exists() or len(list(out.rglob("img_*.jpg"))) < expected_n:
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tb, "r:gz") as t:
            t.extractall(out)
    return out


def find_image(img_dir: Path, filename: str) -> Path:
    p = img_dir / filename
    if p.exists():
        return p
    hits = list(img_dir.rglob(filename))
    if len(hits) != 1:
        raise FileNotFoundError(f"{filename}: {len(hits)} matches under {img_dir}")
    return hits[0]


def normalise_image(src: Path, side: int = NORM_SIDE, q: int = NORM_JPEG_Q) -> bytes:
    """Deterministic re-encode: RGB, letterbox to square if needed, Lanczos to
    side x side, JPEG q95 with 4:4:4 chroma, no EXIF/ICC/metadata."""
    from PIL import Image
    with Image.open(src) as im:
        im.load()
        im = im.convert("RGB")
        w, h = im.size
        if w != h:
            s = max(w, h)
            canvas = Image.new("RGB", (s, s), (0, 0, 0))
            canvas.paste(im, ((s - w) // 2, (s - h) // 2))
            im = canvas
        if im.size != (side, side):
            im = im.resize((side, side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q, subsampling=0, optimize=False)
        return buf.getvalue()


# --------------------------------------------------------------------------
# Task identity and queue
# --------------------------------------------------------------------------
def task_id(arm: str, vendor: str, image_id: str, prompt_id: str, rep: int) -> str:
    raw = f"{arm}|{vendor}|{image_id}|{prompt_id}|{rep}"
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def build_queue(image_sets: dict[str, list[str]], vendors: list[str], seed: int) -> list[dict]:
    """image_sets maps arm -> list of image_ids.  Returns a shuffled list of
    task dicts.  Contains no ground truth by construction."""
    rows = []
    for arm, ids in image_sets.items():
        spec = ARMS[arm]
        for v in vendors:
            for img in ids:
                for pr in spec["prompts"]:
                    for r in range(spec["k"]):
                        rows.append({
                            "task_id": task_id(arm, v, img, pr, r),
                            "arm": arm, "vendor": v, "image_id": img,
                            "prompt_id": pr, "rep": r,
                        })
    ids_seen = [r["task_id"] for r in rows]
    assert len(ids_seen) == len(set(ids_seen)), "task_id collision"
    random.Random(seed).shuffle(rows)
    for i, r in enumerate(rows):
        r["queue_pos"] = i
    return rows


# --------------------------------------------------------------------------
# Response parsing (lenient, logged; scoring happens later in analysis)
# --------------------------------------------------------------------------
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I | re.M)


def parse_json_reply(text: str | None) -> tuple[dict | None, str]:
    if not text:
        return None, "empty"
    t = _FENCE.sub("", text.strip()).strip()
    try:
        obj = json.loads(t)
        return (obj, "ok") if isinstance(obj, dict) else (None, "not_object")
    except Exception:
        pass
    # first balanced {...}
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                        if isinstance(obj, dict):
                            return obj, "recovered"
                    except Exception:
                        break
        start = t.find("{", start + 1)
    return None, "unparseable"


# --------------------------------------------------------------------------
# Vendor adapters (raw REST so the full request/response is visible and
# nothing depends on SDK version drift)
# --------------------------------------------------------------------------
@dataclasses.dataclass
class CallResult:
    http_status: int | None
    ok: bool
    text: str | None
    served_model: str | None
    finish_reason: str | None
    usage: dict | None
    raw: dict | None
    error: str | None
    retryable: bool


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def build_request(vendor: str, model: str, prompt: str, jpeg: bytes, api_key: str) -> tuple[str, dict, dict]:
    """Base request plus any EXTRA_BODY fields for this vendor (top-level merge;
    for Google, keys go inside generationConfig)."""
    url, headers, body = _build_request_base(vendor, model, prompt, jpeg, api_key)
    extra = EXTRA_BODY.get(vendor) or {}
    if extra:
        body = json.loads(json.dumps(body))
        if vendor == "google":
            body["generationConfig"].update(extra)
        else:
            body.update(extra)
    return url, headers, body


def _build_request_base(vendor: str, model: str, prompt: str, jpeg: bytes, api_key: str) -> tuple[str, dict, dict]:
    """Returns (url, headers, json_body).  Image first, then text, for all vendors."""
    if vendor == "anthropic":
        return (
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {
                "model": model,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64(jpeg)}},
                    {"type": "text", "text": prompt},
                ]}],
            },
        )
    if vendor == "openai":
        return (
            "https://api.openai.com/v1/responses",
            {"authorization": f"Bearer {api_key}", "content-type": "application/json"},
            {
                "model": model,
                "max_output_tokens": MAX_OUTPUT_TOKENS,
                "store": False,
                "input": [{"role": "user", "content": [
                    {"type": "input_image", "image_url": "data:image/jpeg;base64," + _b64(jpeg), "detail": "high"},
                    {"type": "input_text", "text": prompt},
                ]}],
            },
        )
    if vendor == "google":
        return (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            {"x-goog-api-key": api_key, "content-type": "application/json"},
            {
                "contents": [{"role": "user", "parts": [
                    {"inline_data": {"mime_type": "image/jpeg", "data": _b64(jpeg)}},
                    {"text": prompt},
                ]}],
                "generationConfig": {"maxOutputTokens": MAX_OUTPUT_TOKENS},
            },
        )
    if vendor == "xai":
        return (
            "https://api.x.ai/v1/chat/completions",
            {"authorization": f"Bearer {api_key}", "content-type": "application/json"},
            {
                "model": model,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(jpeg), "detail": "high"}},
                    {"type": "text", "text": prompt},
                ]}],
            },
        )
    raise ValueError(vendor)


def extract(vendor: str, j: dict) -> tuple[str | None, str | None, str | None, dict | None]:
    """(text, served_model, finish_reason, usage) from a vendor JSON body."""
    if vendor == "anthropic":
        text = "".join(c.get("text", "") for c in j.get("content", []) if c.get("type") == "text") or None
        return text, j.get("model"), j.get("stop_reason"), j.get("usage")
    if vendor == "openai":
        parts = []
        for item in j.get("output", []) or []:
            if item.get("type") == "message":
                for c in item.get("content", []) or []:
                    if c.get("type") == "output_text":
                        parts.append(c.get("text", ""))
        text = "".join(parts) or j.get("output_text") or None
        fin = j.get("status")
        if j.get("incomplete_details"):
            fin = f"{fin}:{j['incomplete_details'].get('reason')}"
        return text, j.get("model"), fin, j.get("usage")
    if vendor == "google":
        cands = j.get("candidates") or []
        text, fin = None, None
        if cands:
            parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")) or None
            fin = cands[0].get("finishReason")
        elif j.get("promptFeedback"):
            fin = "blocked:" + str(j["promptFeedback"].get("blockReason"))
        return text, j.get("modelVersion"), fin, j.get("usageMetadata")
    if vendor == "xai":
        ch = (j.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        return msg.get("content"), j.get("model"), ch.get("finish_reason"), j.get("usage")
    raise ValueError(vendor)


def _truncate_raw(j: dict, limit: int = 60000) -> dict:
    s = json.dumps(j)
    if len(s) <= limit:
        return j
    return {"_truncated": True, "_len": len(s), "head": s[:limit]}


async def call_once(client, vendor: str, model: str, prompt: str, jpeg: bytes, api_key: str) -> CallResult:
    url, headers, body = build_request(vendor, model, prompt, jpeg, api_key)
    try:
        r = await client.post(url, headers=headers, json=body, timeout=HTTP_TIMEOUT_S)
    except Exception as e:  # network / timeout
        return CallResult(None, False, None, None, None, None, None, f"{type(e).__name__}: {e}", True)
    status = r.status_code
    try:
        j = r.json()
    except Exception:
        j = {"_non_json": r.text[:2000]}
    if status != 200:
        retry = status in (408, 409, 425, 429, 500, 502, 503, 504, 529)
        return CallResult(status, False, None, None, None, None, _truncate_raw(j), f"HTTP {status}", retry)
    text, served, fin, usage = extract(vendor, j)
    return CallResult(status, True, text, served, fin, usage, _truncate_raw(j), None, False)


async def call_with_retry(client, vendor, model, prompt, jpeg, api_key) -> tuple[CallResult, int]:
    attempt = 0
    while True:
        attempt += 1
        res = await call_once(client, vendor, model, prompt, jpeg, api_key)
        if res.ok or not res.retryable or attempt >= MAX_ATTEMPTS:
            return res, attempt
        await asyncio.sleep(min(90, 2 ** attempt + random.random() * 2))


# --------------------------------------------------------------------------
# Model listing (for the probe notebook)
# --------------------------------------------------------------------------
def list_models(vendor: str, api_key: str) -> list[str]:
    import httpx
    if vendor == "anthropic":
        r = httpx.get("https://api.anthropic.com/v1/models?limit=100",
                      headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"}, timeout=60)
        return [m["id"] for m in r.json().get("data", [])]
    if vendor == "openai":
        r = httpx.get("https://api.openai.com/v1/models", headers={"authorization": f"Bearer {api_key}"}, timeout=60)
        return sorted(m["id"] for m in r.json().get("data", []))
    if vendor == "google":
        out, tok = [], None
        while True:
            url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200" + (f"&pageToken={tok}" if tok else "")
            j = httpx.get(url, headers={"x-goog-api-key": api_key}, timeout=60).json()
            for m in j.get("models", []):
                if "generateContent" in (m.get("supportedGenerationMethods") or []):
                    out.append(m["name"].split("/", 1)[-1])
            tok = j.get("nextPageToken")
            if not tok:
                return sorted(out)
    if vendor == "xai":
        r = httpx.get("https://api.x.ai/v1/models", headers={"authorization": f"Bearer {api_key}"}, timeout=60)
        return sorted(m["id"] for m in r.json().get("data", []))
    raise ValueError(vendor)


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
def load_done(calls_path: Path) -> dict[str, dict]:
    """Last record per task_id from an append-only jsonl."""
    done: dict[str, dict] = {}
    if not calls_path.exists():
        return done
    with open(calls_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            done[rec["task_id"]] = rec
    return done


class Runner:
    """Interleaved, resumable, rate-limited runner.

    Guarantees:
      * a task already logged with ok=True is never re-sent;
      * a failed task is re-sent on the next run (up to MAX_ATTEMPTS per run);
      * the first served-model string per vendor is locked; any later call
        that returns a different string pauses that vendor and is logged, so a
        silent model swap cannot contaminate the arm.
    """

    def __init__(self, run_dir: Path, models: dict[str, str], image_dir: Path,
                 concurrency: dict[str, int] | None = None, vendors: list[str] | None = None):
        self.run_dir = Path(run_dir)
        self.calls_path = self.run_dir / "calls.jsonl"
        self.models = models
        self.image_dir = Path(image_dir)
        self.conc = {**DEFAULT_CONCURRENCY, **(concurrency or {})}
        self.vendors = vendors or [v for v in VENDORS if v in models]
        self.keys = {v: get_api_key(v) for v in self.vendors}
        missing = [v for v, k in self.keys.items() if not k]
        if missing:
            raise RuntimeError(f"missing API keys for {missing}")
        lock_p = self.run_dir / "served_model_lock.json"
        self.locked = read_json(lock_p) if lock_p.exists() else {}
        self.paused: dict[str, str] = {}
        self._img_cache: dict[str, bytes] = {}
        self._fh = None
        self.counts = {v: {"ok": 0, "fail": 0} for v in self.vendors}

    def _img(self, image_id: str) -> bytes:
        b = self._img_cache.get(image_id)
        if b is None:
            b = (self.image_dir / f"{image_id}.jpg").read_bytes()
            self._img_cache[image_id] = b
        return b

    def _log(self, rec: dict) -> None:
        self._fh.write(json.dumps(rec, default=str) + "\n")
        self._fh.flush()

    def _check_lock(self, vendor: str, served: str | None) -> bool:
        if not served:
            return True
        if vendor not in self.locked:
            self.locked[vendor] = served
            write_json(self.run_dir / "served_model_lock.json", self.locked)
            return True
        if served != self.locked[vendor]:
            self.paused[vendor] = f"served model changed: {self.locked[vendor]} -> {served}"
            return False
        return True

    async def _one(self, client, sem, task: dict) -> None:
        v = task["vendor"]
        async with sem[v]:
            if v in self.paused:
                return
            jpeg = self._img(task["image_id"])
            prompt = PROMPTS[task["prompt_id"]]
            t0 = time.time()
            res, attempts = await call_with_retry(client, v, self.models[v], prompt, jpeg, self.keys[v])
            t1 = time.time()
            parsed, parse_status = parse_json_reply(res.text) if res.ok else (None, "no_response")
            lock_ok = self._check_lock(v, res.served_model) if res.ok else True
            rec = {
                **{k: task[k] for k in ("task_id", "arm", "vendor", "image_id", "prompt_id", "rep", "queue_pos")},
                "model_requested": self.models[v],
                "extra_body": EXTRA_BODY.get(v) or None,
                "served_model": res.served_model,
                "served_model_matches_lock": lock_ok,
                "prompt_sha": sha256_bytes(prompt.encode())[:16],
                "image_sha": sha256_bytes(jpeg)[:16],
                "t_start": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
                "latency_s": round(t1 - t0, 2),
                "attempts": attempts,
                "http_status": res.http_status,
                "ok": bool(res.ok and lock_ok),
                "finish_reason": res.finish_reason,
                "text": res.text,
                "parsed": parsed,
                "parse_status": parse_status,
                "usage": res.usage,
                "error": res.error if lock_ok else self.paused.get(v),
                "raw": res.raw,
            }
            self._log(rec)
            self.counts[v]["ok" if rec["ok"] else "fail"] += 1

    async def run(self, queue: list[dict], progress_every: int = 100, limit: int | None = None) -> dict:
        import httpx
        done = load_done(self.calls_path)
        todo = [t for t in queue if t["vendor"] in self.vendors and not done.get(t["task_id"], {}).get("ok")]
        if limit:
            todo = todo[:limit]
        print(f"{len(done)} tasks already logged; {len(todo)} to send")
        sem = {v: asyncio.Semaphore(self.conc[v]) for v in self.vendors}
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.calls_path, "a")
        limits = httpx.Limits(max_connections=sum(self.conc.values()) + 4)
        try:
            async with httpx.AsyncClient(limits=limits, http2=False) as client:
                pending = set()
                n_done = 0
                for t in todo:
                    pending.add(asyncio.create_task(self._one(client, sem, t)))
                    # keep the in-flight set bounded so memory stays flat
                    if len(pending) >= 4 * sum(self.conc.values()):
                        fin, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                        n_done += len(fin)
                        if n_done % progress_every < len(fin):
                            print(f"[{utc_now()[:19]}] sent {n_done}/{len(todo)}  {self.counts}  paused={self.paused}")
                if pending:
                    await asyncio.wait(pending)
        finally:
            self._fh.close()
        print(f"finished. {self.counts}  paused={self.paused}")
        return {"counts": self.counts, "paused": self.paused, "locked": self.locked}


# --------------------------------------------------------------------------
# Monitoring
# --------------------------------------------------------------------------
def summarise(calls_path: Path, queue: list[dict] | None = None):
    import pandas as pd
    done = load_done(Path(calls_path))
    if not done:
        print("no calls yet")
        return None
    df = pd.DataFrame([{k: r.get(k) for k in (
        "task_id", "arm", "vendor", "prompt_id", "ok", "http_status", "finish_reason",
        "parse_status", "served_model", "latency_s", "attempts")} for r in done.values()])
    tab = df.groupby(["vendor", "arm"]).agg(
        n=("task_id", "size"), ok=("ok", "mean"),
        parsed=("parse_status", lambda s: s.isin(["ok", "recovered"]).mean()),
        p50_latency=("latency_s", "median")).round(3)
    if queue is not None:
        q = pd.DataFrame(queue).groupby(["vendor", "arm"]).size().rename("queued")
        tab = tab.join(q, how="outer")
    rate = df.groupby("vendor")["ok"].mean().round(4)
    served = df.groupby("vendor")["served_model"].agg(lambda s: sorted(set(x for x in s if isinstance(x, str) and x)))
    below = rate[rate < SUCCESS_RATE_FLOOR]
    return {"table": tab, "success_rate": rate, "served_models": served,
            "below_floor": list(below.index)}
