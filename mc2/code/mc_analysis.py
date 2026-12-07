"""
mc_analysis.py  --  Motion Canonical round 2, analysis helpers.

Stage 1 (notebook 07): free-text collection and ontology matching.  Nothing in
this stage reads truth.csv; it works on response strings only, so adjudication
stays blind to vendor, arm, condition and correctness.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ANALYSIS_VERSION = "mc2-analysis-0.1.2"

# How the August ontology keys were formed (checked against the file: all
# lower case, no leading/trailing or doubled whitespace, max length 140).
MAX_KEY_LEN = 140

FREE_PROMPTS = ("free", "neutral")          # prompts whose replies are free text
RUN_GLOBS = ("mc2_*", "mc2reason_*", "mc2maxreason_*")


def normalise_text(s) -> str | None:
    if s is None:
        return None
    s = re.sub(r"\s+", " ", str(s)).strip().lower()
    # strip AFTER truncating: a cut that lands just after a space must not leave a trailing
    # space, or the key changes when it is written to a sheet and read back
    return s[:MAX_KEY_LEN].rstrip() if s else None


def load_ontology(path: Path):
    """Returns (mapping, vocabulary).  mapping: key -> (class, icdr, needs_review).
    August rule: a blank adjudicated column means the proposal was accepted."""
    import pandas as pd
    o = pd.read_csv(path, dtype=str, keep_default_na=False)
    mapping = {}
    for r in o.itertuples():
        cls = r.adjudicated_class or r.proposed_class
        icdr = r.adjudicated_icdr or r.proposed_icdr
        if cls:  # a blank class is not a mapping; the string goes back to adjudication
            mapping[normalise_text(r.raw_response)] = (cls, icdr, r.needs_review == "1")
    vocab = sorted({v[0] for v in mapping.values() if v[0]})
    return mapping, vocab


def collect_freetext(runs_root: Path):
    """One row per free-text string occurrence: primary and each differential,
    from every successful free/neutral call in every mc2 run.  No labels."""
    import pandas as pd
    rows = []
    for g in RUN_GLOBS:
        for rd in sorted(Path(runs_root).glob(g)):
            p = rd / "calls.jsonl"
            if not p.exists():
                continue
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if not rec.get("ok") or rec.get("prompt_id") not in FREE_PROMPTS:
                        continue
                    parsed = rec.get("parsed") or {}
                    prim = normalise_text(parsed.get("primary"))
                    rows.append({"run": rd.name, "task_id": rec["task_id"], "role": "primary", "key": prim})
                    diffs = parsed.get("differentials") or []
                    if isinstance(diffs, str):
                        diffs = [diffs]
                    for i, d in enumerate(diffs[:2]):
                        rows.append({"run": rd.name, "task_id": rec["task_id"], "role": f"differential_{i+1}",
                                     "key": normalise_text(d)})
    df = pd.DataFrame(rows)
    return df[df.key.notna()].reset_index(drop=True)


def suggest(unmapped_keys, mapping):
    """Nearest known ontology string for each unmapped key (a hint for the
    adjudicator, never used for scoring)."""
    from rapidfuzz import process, fuzz
    known = list(mapping.keys())
    out = {}
    for k in unmapped_keys:
        # plain edit-distance ratio: strict, so a new string that merely CONTAINS a known
        # string (e.g. "batten disease ... with bull's-eye maculopathy") scores low and is flagged
        m = process.extractOne(k, known, scorer=fuzz.ratio)
        if m is None:
            out[k] = (None, None, None, 0.0)
        else:
            s, score, _ = m
            cls, icdr, _ = mapping[s]
            out[k] = (cls, icdr, s, round(score / 100, 3))
    return out


# Classes an adjudicator may assign (normal adult/child collapsed for free text)
VALID_CLASSES = sorted([
    "batten", "brvo", "crao", "crvo", "htn_retinopathy", "intermediate_amd", "melanocytoma",
    "myopic_staphyloma", "pdr", "pxe", "retinal_astrocytoma", "rrd", "stargardt",
    "normal", "other_dr", "other_named", "abstain",
])
VALID_ICDR = ["", "0", "1", "2", "3", "4", "npdr_unspec"]

# A hint is trusted (blank = accept) only at or above this similarity; below it the
# row is flagged and MUST be filled explicitly (notebook 08 refuses blanks there).
FLAG_BELOW = 0.90
