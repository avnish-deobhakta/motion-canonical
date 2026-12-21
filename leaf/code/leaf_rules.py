"""leaf_rules.py: prompts, reply checks, repeat voting and the three-valued grading rule for the
leaf study.  Version 0.3.2.  No model is called from this file.

Changes from 0.1.0 (after independent review 1, 20 Dec 2026):
  * a reply is checked field by field before it is used; contradictions are flagged, never repaired silently
  * venous beading marked present without usable quarters is unresolved, not "fewer than two quarters"
  * unknown gradability stays unknown (it used to default to gradable)
  * repeats are combined by voting on the rule's own inputs (two matching valid votes needed)
  * wording is symmetric between present, absent and cannot_assess; the dataset cue is removed
  * text prompts: findings written out as text plus the rule, for the two text arms
  * tile prompts ask about the centre of the crop, the same place in both questions

Changes in 0.3.0 (after independent review 2, 20 Dec 2026):
  * the written rule is ordered (4, 3, 2, then microaneurysms) and says that beading in one quarter has no
    effect, so the text matches the executable rule on every input
  * the text context no longer says the findings came from a patient (some are constructed)
  * tile prompts name the exact central area (the middle 64 by 64 pixels of the 512 pixel image)
  * a vote reports its reason and counts; the quorum is two of the scheduled repeats, never lowered because
    replies are missing
  * haemorrhages placed in fewer than four quarters together with "more than 20 in every quarter" is a
    conflict: presence stands, the threshold is unresolved
  * schema completeness (every requested field present) is separate from a usable answer

Leaves (each present, absent or cannot_assess):
  gradable, ma, he, ex, se            image-level findings (ma, he, ex, se have mask truth)
  he_4q                               more than 20 haemorrhages in every quarter of the photograph
  vb, irma                            asked with the quarters involved; the rule uses vb in >= 2 quarters, irma in >= 1
  nv, prh                             new vessels; preretinal or vitreous haemorrhage
"Quarters" are the four quarters of the photograph, split by a horizontal and a vertical line
through the centre of the image (the definition the reference reader used).  The grade this rule
returns is a study-defined grade: it follows the ICDR wording but uses photograph quarters, one field,
and any IRMA or beading the reader marked.
"""
from __future__ import annotations

import itertools
import json
import re
import statistics

RULES_VERSION = "leaf-rules-0.3.2"      # 0.3.2: quarters given as one comma-separated string are read as that list; no prompt changed since 0.3.0
ANSWERS = ("present", "absent", "cannot_assess")
QUARTERS = ("upper_left", "upper_right", "lower_left", "lower_right")
RULE_LEAVES = ("ma", "he", "ex", "se", "he_4q", "vb2", "irma", "nv", "prh")
ASKED_LEAVES = ("ma", "he", "ex", "se", "vb", "irma", "nv", "prh")

CONTEXT = ("This is a colour photograph of the back of the eye (retina), a single field centred near the "
           "macula. This is a research evaluation, not patient care.")
QUARTER_TEXT = ("Quarters are the four quarters of the photograph, split by a horizontal and a vertical line "
                "through the centre of the image: upper_left, upper_right, lower_left, lower_right.")
ASSESS_TEXT = ('Assess only this finding. It may or may not be present. Answer "absent" when the photograph lets you '
               'assess it and you do not see it. Answer "cannot_assess" when image quality or the field of view prevents '
               'a decision. If you answer "present", list every quarter that contains it; if you cannot tell which '
               'quarters, give "quarters": "uncertain".')
GRADABLE_TEXT = ("is this photograph of sufficient quality to assess it for diabetic retinopathy "
                 "(focus, exposure and field adequate to see the retinal vessels and the macula)?")
HE_4Q_TEXT = "more than 20 separate haemorrhages in each of the four quarters"

FINDINGS = {   # leaf -> (name, one-line description)
    "ma": ("microaneurysms", "small round red dots, usually smaller than the width of a major vein at the disc margin"),
    "he": ("retinal haemorrhages", "red dot, blot or flame-shaped spots within the retina, larger or less regular than microaneurysms"),
    "ex": ("hard exudates", "small, sharply outlined yellow-white deposits, often in clusters or rings"),
    "se": ("soft exudates (cotton wool spots)", "pale, fluffy white patches with blurred edges"),
    "vb": ("venous beading", "a vein whose calibre varies along its length like a string of beads"),
    "irma": ("intraretinal microvascular abnormalities (IRMA)", "fine, irregular, tortuous vessels within the retina between arterioles and venules"),
    "nv": ("new vessels (on the disc or elsewhere)", "fine abnormal vessels growing on the retinal surface or on the optic disc"),
    "prh": ("preretinal or vitreous haemorrhage", "blood in front of the retina, boat-shaped or diffuse, hiding the retina behind it"),
}
_ANS = '"present" | "absent" | "cannot_assess"'
_QRT = '[quarters that contain it; [] if absent or cannot_assess] | "uncertain"'


def leaf_prompt(leaf: str) -> str:
    name, desc = FINDINGS[leaf]
    extra, keys = "", f'{{"answer": {_ANS}, "quarters": {_QRT}'
    if leaf == "he":
        extra = (f' Also answer "more_than_20_in_every_quarter": "yes", "no" or "cannot_assess" ({HE_4Q_TEXT}); '
                 'answer "no" if haemorrhages are absent.')
        keys += ', "more_than_20_in_every_quarter": "yes" | "no" | "cannot_assess"'
    return (f"{CONTEXT}\n\nFinding to assess: {name}. Description: {desc}.\n{ASSESS_TEXT}{extra}\n{QUARTER_TEXT}\n\n"
            f"Reply with JSON only:\n{keys}}}")


GRADABLE_PROMPT = (f"{CONTEXT}\n\nQuestion: {GRADABLE_TEXT}\n\n" 'Reply with JSON only:\n{"answer": "yes" | "no"}')

BUNDLED_PROMPT = (f"{CONTEXT}\n\nFirst answer \"gradable\": {GRADABLE_TEXT}\n\nThen assess each finding below. "
                  + ASSESS_TEXT.replace("Assess only this finding. It", "Each finding") + "\n" + QUARTER_TEXT + "\n\n"
                  + "\n".join(f"- {k}: {n}. {d}." for k, (n, d) in FINDINGS.items())
                  + f"\n- he_more_than_20_in_every_quarter: {HE_4Q_TEXT}; answer \"no\" if haemorrhages are absent."
                  + "\n\nReply with JSON only, with exactly these keys:\n"
                  '{"gradable": "yes" | "no", '
                  + ", ".join(f'"{k}": {{"answer": ..., "quarters": ...}}' for k in FINDINGS)
                  + ', "he_more_than_20_in_every_quarter": "yes" | "no" | "cannot_assess"}')

# ---------------------------------------------------------------------------
# Tiles: two separate calls per crop, both about the same place (the centre of the crop).
# The appearance question uses no medical words.
# ---------------------------------------------------------------------------
TILE_CENTRE = "the central area of the image (the middle 64 by 64 pixels of this 512 by 512 pixel image, around its exact centre)"
TILE_CONTEXT = "This image is a magnified crop from a colour photograph. This is a research evaluation."
_TILE_ASSESS = ('Answer "absent" when you can see the central area and it does not contain one. Answer "cannot_assess" '
                "when the image does not let you decide.")
_TILE_KEYS = f'Reply with JSON only:\n{{"answer": {_ANS}}}'
TILE_APPEARANCE = {
    "dark": (f"{TILE_CONTEXT}\n\nQuestion: in {TILE_CENTRE}, is there a spot or patch that is clearly darker or redder "
             f"than its immediate surroundings and is not part of a continuous line? It may or may not be there.\n{_TILE_ASSESS}\n\n{_TILE_KEYS}"),
    "bright": (f"{TILE_CONTEXT}\n\nQuestion: in {TILE_CENTRE}, is there a spot or patch that is clearly brighter (yellow or "
               f"white) than its immediate surroundings? It may or may not be there.\n{_TILE_ASSESS}\n\n{_TILE_KEYS}"),
}
TILE_APPEARANCE_KIND = {"ma": "dark", "he": "dark", "ex": "bright", "se": "bright"}
TILE_NAME = {"ma": "a microaneurysm", "he": "a retinal haemorrhage", "ex": "a hard exudate", "se": "a soft exudate (cotton wool spot)"}


def tile_label_prompt(lesion: str) -> str:
    _, desc = FINDINGS[lesion]
    return ("This image is a magnified crop from a colour photograph of the retina. This is a research evaluation, "
            f"not patient care.\n\nQuestion: in {TILE_CENTRE}, is there {TILE_NAME[lesion]}? Description: {desc}. "
            f"It may or may not be there.\n{_TILE_ASSESS}\n\n{_TILE_KEYS}")


# ---------------------------------------------------------------------------
# Text arms: the findings written out, the rule, and a request for the grade.  No image is attached.
# The same wording serves reference findings and a model's own findings; the text does not say which.
# ---------------------------------------------------------------------------
TEXT_RULE = (
    "Grading rule (apply it exactly as written):\n"
    'If image quality is not adequate, the answer is "ungradable". Otherwise check grades 4, 3 and 2 in that order '
    "and stop at the first that applies:\n"
    "- Grade 4: new vessels, or preretinal or vitreous haemorrhage.\n"
    "- Grade 3: more than 20 haemorrhages in every quarter of the photograph; or venous beading in 2 or more quarters; or IRMA.\n"
    "- Grade 2: retinal haemorrhages, hard exudates or soft exudates.\n"
    "If none applies, the answer is grade 1 when microaneurysms are present and grade 0 otherwise. Venous beading in "
    "exactly one quarter has no effect on the grade.\n"
    'For a finding marked "cannot assess", consider every possible combination of the unknown findings; more than 20 '
    "haemorrhages in every quarter is possible only if haemorrhages are present. Image quality \"not stated\" allows "
    "both adequate and not adequate. If every possible combination gives the same answer, give that answer; otherwise "
    'answer "cannot_determine".')
TEXT_CONTEXT = ("The findings below describe one colour photograph of the retina (a single field centred near the macula), "
                "written out for a grading exercise. No image is attached. This is a research evaluation, not patient care.")
_WORD = {"present": "present", "absent": "absent", "cannot_assess": "cannot assess"}
_YESNO = {"present": "yes", "absent": "no", "cannot_assess": "cannot assess"}
_GRAD = {"present": "adequate to assess", "absent": "not adequate to assess", "unknown": "not stated"}
_SERIAL = [("ma", "Microaneurysms"), ("he", "Retinal haemorrhages"), ("he_4q", "More than 20 haemorrhages in every quarter of the photograph"),
           ("ex", "Hard exudates"), ("se", "Soft exudates (cotton wool spots)"), ("vb", "Venous beading"),
           ("irma", "Intraretinal microvascular abnormalities (IRMA)"), ("nv", "New vessels"), ("prh", "Preretinal or vitreous haemorrhage")]


def serialize_findings(leaves: dict, gradable: str, vb_n) -> str:
    """Fixed text for one set of findings.  `leaves` holds the rule's inputs (RULE_LEAVES); `vb_n` is the
    number of quarters with venous beading (0 to 4), or None when it is not known.  vb_n must agree with
    leaves["vb2"]; this is asserted, so the text and the rule can never be given different findings."""
    v2 = leaves["vb2"]
    assert (v2 == "cannot_assess") == (vb_n is None) and (v2 != "present" or vb_n >= 2) and (v2 != "absent" or vb_n <= 1), (v2, vb_n)
    lines = [f"Image quality: {_GRAD[gradable]}"]
    for k, label in _SERIAL:
        if k == "vb":
            val = "cannot assess" if vb_n is None else ("absent" if vb_n == 0 else f"present in {vb_n} of the 4 quarters")
        elif k == "he_4q":
            val = _YESNO[leaves[k]]
        else:
            val = _WORD[leaves[k]]
        lines.append(f"{label}: {val}")
    return "\n".join(lines)


def parse_findings_text(text: str):
    """Inverse of serialize_findings (used by the tests to show the text carries exactly the rule's inputs)."""
    inv_w, inv_y, inv_g = ({v: k for k, v in d.items()} for d in (_WORD, _YESNO, _GRAD))
    got = dict(line.split(": ", 1) for line in text.splitlines())
    leaves, vb_n = {}, None
    for k, label in _SERIAL:
        val = got[label]
        if k == "vb":
            vb_n = None if val == "cannot assess" else (0 if val == "absent" else int(val.split()[2]))
            leaves["vb2"] = "cannot_assess" if vb_n is None else ("present" if vb_n >= 2 else "absent")
        else:
            leaves[k] = (inv_y if k == "he_4q" else inv_w)[val]
    return leaves, inv_g[got["Image quality"]], vb_n


def text_prompt(findings_text: str) -> str:
    return (f"{TEXT_CONTEXT}\n\nFindings:\n{findings_text}\n\n{TEXT_RULE}\n\n"
            'Reply with JSON only:\n{"grade": 0 | 1 | 2 | 3 | 4 | "cannot_determine" | "ungradable"}')


def norm_text_grade(x):
    """0..4, "cannot_assess", "ungradable", or None when the reply is unusable."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)) and float(x).is_integer() and 0 <= int(x) <= 4:
        return int(x)
    s = str(x).strip().lower().replace(" ", "_").replace("-", "_") if x is not None else ""
    if s in ("0", "1", "2", "3", "4"):
        return int(s)
    if s in ("cannot_determine", "cannot_assess", "undetermined"):
        return "cannot_assess"
    return "ungradable" if s == "ungradable" else None


# ---------------------------------------------------------------------------
# Parsing and reply checks
# ---------------------------------------------------------------------------
def parse_json(reply: str):
    """First JSON object in a reply (after any closing </think>), or None."""
    if reply is None:
        return None
    text = reply.split("</think>")[-1]
    for m in re.finditer(r"\{", text):
        depth = 0
        for j in range(m.start(), len(text)):
            depth += text[j] == "{"
            depth -= text[j] == "}"
            if depth == 0:
                try:
                    return json.loads(text[m.start():j + 1])
                except Exception:
                    break
    return None


def norm_answer(x):
    """present / absent / cannot_assess, or None when the reply is unusable."""
    s = str(x).strip().lower().replace(" ", "_").replace("-", "_") if x is not None and not isinstance(x, (dict, list)) else ""
    if s in ("present", "yes", "true"):
        return "present"
    if s in ("absent", "no", "false", "none"):
        return "absent"
    if s in ("cannot_assess", "cannot_tell", "unsure", "ungradable"):
        return "cannot_assess"
    return None


def norm_quarters(x):
    """(quarters, state).  state: given (a list of distinct valid names, possibly empty, or the same names in one comma-separated string), uncertain,
    missing (key absent) or invalid (anything else, including repeated or unknown names)."""
    if x is None:
        return None, "missing"
    if isinstance(x, str):
        if x.strip().lower() == "uncertain":
            return None, "uncertain"
        # the same list written as one string ("upper_left, lower_right"): read as the list it names; anything else is invalid
        parts = [p.strip().lower().replace(" ", "_") for p in re.split(r"[,;]", x)]
        if parts and all(p in QUARTERS for p in parts) and len(set(parts)) == len(parts):
            return sorted(parts), "given"
        return None, "invalid"
    if not isinstance(x, (list, tuple)):
        return None, "invalid"
    q = [str(v).strip().lower().replace(" ", "_") for v in x]
    if any(v not in QUARTERS for v in q) or len(set(q)) != len(q):
        return None, "invalid"
    return sorted(q), "given"


def check_leaf(leaf: str, j) -> dict:
    """Field-by-field check of one leaf answer (a dict with "answer", "quarters" and, for he, the threshold).
    `valid` is about presence; localisation and the haemorrhage threshold are reported separately.
    Contradictions make the answer invalid (they are counted, not repaired):
      absent_with_quarters   answer absent but quarters listed
      he_absent_but_4q       haemorrhages absent but more than 20 in every quarter
    """
    j = j if isinstance(j, dict) else {}
    a = norm_answer(j.get("answer"))
    q, qs = norm_quarters(j.get("quarters"))
    out = {"answer": a, "quarters": q, "quarters_state": qs, "he_4q": None, "problems": []}
    if a is None:
        out["problems"].append("no_answer")
    elif a == "absent" and q:
        out["problems"].append("absent_with_quarters")
    if a == "present" and (qs != "given" or not q):
        out["quarters_state"] = qs if qs != "given" else "empty"
        out["problems"].append("location_" + out["quarters_state"])          # a localisation gap, presence still valid
    if leaf == "he":
        h = norm_answer(j.get("more_than_20_in_every_quarter", j.get("he_4q")))
        out["he_4q"] = h
        if a == "absent" and h == "present":
            out["problems"].append("he_absent_but_4q")
        elif a == "present" and h is None:
            out["problems"].append("threshold_missing")                      # presence valid, threshold unusable
        elif a == "present" and h == "present" and qs == "given" and q and len(q) < len(QUARTERS):
            out["problems"].append("threshold_conflicts_with_quarters")      # presence valid, threshold unresolved
            out["he_4q"] = "cannot_assess"
    out["valid"] = not ({"no_answer", "absent_with_quarters", "he_absent_but_4q"} & set(out["problems"]))
    # schema: every requested key is there with a readable value, whatever the answer
    out["schema_complete"] = (a is not None and qs in ("given", "uncertain")
                              and (leaf != "he" or norm_answer(j.get("more_than_20_in_every_quarter", j.get("he_4q"))) is not None))
    return out


def check_bundled(j) -> dict:
    """All fields of one bundled reply: {"gradable": yes/no or None, leaf: check_leaf(...), "complete": bool}."""
    j = j if isinstance(j, dict) else {}
    out = {}
    for k in ASKED_LEAVES:
        v = dict(j[k]) if isinstance(j.get(k), dict) else {"answer": j.get(k)}
        if k == "he":
            v["he_4q"] = j.get("he_more_than_20_in_every_quarter")
        out[k] = check_leaf(k, v)
    g = norm_answer(j.get("gradable"))
    out["gradable"] = g if g in ("present", "absent") else None
    out["schema_complete"] = out["gradable"] is not None and all(out[k]["schema_complete"] for k in ASKED_LEAVES)
    out["complete"] = (out["schema_complete"] and all(out[k]["valid"] and not out[k]["problems"] for k in ASKED_LEAVES))
    return out


# ---------------------------------------------------------------------------
# From one repeat's answers to the rule's inputs, then the vote across repeats
# ---------------------------------------------------------------------------
def repeat_inputs(ans: dict) -> dict:
    """One repeat.  `ans` maps each asked leaf to its check_leaf result (or None when the call is missing).
    Returns the rule's inputs, each present / absent / cannot_assess, or None for an invalid vote, plus
    "vb_n" (quarters with beading: 0..4, or None when unknown)."""
    def val(k):
        v = ans.get(k)
        return v["answer"] if v and v["valid"] else None
    out = {k: val(k) for k in ("ma", "he", "ex", "se", "irma", "nv", "prh")}
    v, a = ans.get("vb"), val("vb")
    out["vb_n"] = None
    if a == "absent":
        out["vb2"], out["vb_n"] = "absent", 0
    elif a == "present" and v["quarters_state"] == "given" and v["quarters"]:
        out["vb_n"] = len(v["quarters"])
        out["vb2"] = "present" if out["vb_n"] >= 2 else "absent"
    else:
        out["vb2"] = "cannot_assess" if a in ("present", "cannot_assess") else None      # present without location: unresolved
    h = (ans.get("he") or {}).get("he_4q")
    out["he_4q"] = {"absent": "absent", "present": h, "cannot_assess": h or "cannot_assess"}.get(out["he"])
    return out


def quorum(n_scheduled: int) -> int:
    """Matching valid votes needed: two when two or more repeats were scheduled, one for a single-repeat pilot.
    The quorum depends on what was scheduled, never on how many replies arrived."""
    return 2 if n_scheduled >= 2 else 1


def vote(values):
    """(state, reason).  `values` has one entry per scheduled repeat (None for a missing or invalid reply).
    A quorum of matching valid votes decides; an explicit cannot_assess is a valid vote.  Otherwise the
    result is cannot_assess, with the reason kept: split, or too_few_valid."""
    need = quorum(len(values))
    valid = [v for v in values if v is not None]
    for s in ANSWERS:
        if valid.count(s) >= need:
            return s, ("majority" if s != "cannot_assess" else "abstained")
    return "cannot_assess", ("too_few_valid" if len(valid) < need else "split")


def classify_votes(grades) -> dict:
    """Vote over grades (text arms, direct grade, rule-per-repeat).  `grades` has one entry per scheduled
    repeat; None marks a missing or unusable reply.  Returns
      grade    the winning value, or None when there is no winner
      reason   majority | abstained (the winner is cannot_assess) | split | too_few_valid
      valid, winning   counts
    A split is not an abstention: only a quorum of explicit cannot_assess answers yields grade cannot_assess."""
    need = quorum(len(grades))
    valid = [g for g in grades if g is not None]
    for g in dict.fromkeys(valid):
        if valid.count(g) >= need:
            return {"grade": g, "reason": "abstained" if g == "cannot_assess" else "majority", "valid": len(valid), "winning": valid.count(g)}
    return {"grade": None, "reason": "too_few_valid" if len(valid) < need else "split", "valid": len(valid), "winning": 0}


def vote_outcome(v: dict, reference: int) -> str:
    """Outcome state of a classified vote against a numeric reference grade.  A split vote is unresolved;
    too few valid replies is invalid."""
    if v["grade"] is None:
        return "unresolved" if v["reason"] == "split" else "invalid"
    return outcome(v["grade"], reference)


def matches_rule(v: dict, rule_output) -> bool:
    """True only when a quorum of replies gave exactly the rule's output (a number, cannot_assess or ungradable)."""
    return v["grade"] is not None and v["grade"] == rule_output


def aggregate(reps: list, gradable_votes: list) -> dict:
    """Combine repeats.  `reps` is a list of repeat_inputs results; `gradable_votes` a list of
    "present" / "absent" / None.  Returns the voted leaves, the reason for each, voted gradability
    (present / absent / unknown), vb_n consistent with the voted vb2, and the number of invalid votes."""
    leaves, reasons = {}, {}
    for k in RULE_LEAVES:
        leaves[k], reasons[k] = vote([r.get(k) for r in reps])
    g, greason = vote(gradable_votes)
    gradable = g if g in ("present", "absent") else "unknown"
    # quarters written into the findings text: the lower median of the repeats on the winning side of the
    # two-quarter criterion, so the text always agrees with the voted criterion
    ns = [r["vb_n"] for r in reps if r.get("vb_n") is not None]
    pick = {"present": [n for n in ns if n >= 2], "absent": [n for n in ns if n <= 1]}.get(leaves["vb2"], [])
    vb_n = statistics.median_low(pick) if pick else None
    assert not (leaves["he"] == "absent" and leaves["he_4q"] == "present")
    return {"leaves": leaves, "reasons": reasons, "gradable": gradable, "gradable_reason": greason, "vb_n": vb_n,
            "valid_votes": {k: sum(r.get(k) is not None for r in reps) for k in RULE_LEAVES},
            "n_invalid": sum(r.get(k) is None for r in reps for k in RULE_LEAVES) + sum(v is None for v in gradable_votes)}


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------
def icdr(b: dict) -> int:
    """Study-defined grade from fully known leaves (True / False)."""
    if b["nv"] or b["prh"]:
        return 4
    if b["he_4q"] or b["vb2"] or b["irma"]:
        return 3
    if b["he"] or b["ex"] or b["se"]:
        return 2
    return 1 if b["ma"] else 0


def rule_grade(leaves: dict, gradable="present") -> dict:
    """Three-valued rule.  `leaves` maps each of RULE_LEAVES to present / absent / cannot_assess (a missing
    leaf counts as cannot_assess).  Every unknown leaf is tried both ways; if all completions give one
    grade, that is the grade, otherwise cannot_assess with the set of possible grades.
    gradable: present (or yes) -> graded; absent (or no) -> "ungradable"; anything else is unknown, and the
    result is cannot_assess with "ungradable" among the possible outcomes.
    Haemorrhages absent together with more than 20 in every quarter is a contradiction: grade "inconsistent"."""
    if gradable in ("absent", "no"):
        return {"grade": "ungradable", "possible": ["ungradable"], "n_unknown": 0}
    vals = {k: {"present": True, "absent": False}.get(leaves.get(k)) for k in RULE_LEAVES}
    if vals["he"] is False and vals["he_4q"] is True:
        return {"grade": "inconsistent", "possible": [], "n_unknown": 0}
    unknown = [k for k, v in vals.items() if v is None]
    grades = set()
    for combo in itertools.product([False, True], repeat=len(unknown)):
        b = {**vals, **dict(zip(unknown, combo))}
        if b["he_4q"] and not b["he"]:
            if vals["he"] is False:
                continue                      # he_4q cannot be true when haemorrhages are known absent
            b["he"] = True
        grades.add(icdr(b))
    poss = sorted(grades)
    if gradable not in ("present", "yes"):
        return {"grade": "cannot_assess", "possible": ["ungradable"] + poss, "n_unknown": len(unknown) + 1}
    return {"grade": poss[0] if len(poss) == 1 else "cannot_assess", "possible": poss, "n_unknown": len(unknown)}


def outcome(grade, reference: int) -> str:
    """One of five states for an arm's result against the reference grade (every study image has one):
    correct, wrong (a different number), unresolved (cannot_assess), ungradable, invalid."""
    if isinstance(grade, int) and not isinstance(grade, bool):
        return "correct" if grade == reference else "wrong"
    return {"cannot_assess": "unresolved", "ungradable": "ungradable"}.get(grade, "invalid")


# ---------------------------------------------------------------------------
# Synthetic findings for the rule-execution check (no image, no study data)
# ---------------------------------------------------------------------------
SYN_SEED = 20261220
SYN_QUOTA = {"known": 14, "unknown_settled": 14, "open": 40, "ungradable": 8, "quality_unknown": 8}


def synthetic_profiles() -> list:
    """A fixed set of findings for the rule-execution check: 40 hand-written cases (every grade, every
    trigger, precedence, the beading boundary, unknowns that do and do not settle the grade, gradability)
    plus a seeded stratified draw from all feasible findings with at most three unknowns:
      per grade 0 to 4: up to 14 with every finding known, and up to 14 where unknowns do not change the grade
      40 where an unknown leaves the grade open; 8 not gradable; 8 with image quality not stated.
    Each item: {"profile_id", "leaves", "gradable", "vb_n", "text", "expected", "stratum"}."""
    import random
    A, P, U = "absent", "present", "cannot_assess"
    base = {k: A for k in RULE_LEAVES}

    def mk(vb_n=0, gradable="present", **kw):
        d = {**base, **kw}
        d["vb2"] = U if vb_n is None else (P if vb_n >= 2 else A)
        return d, gradable, vb_n
    cases = [mk(), mk(ma=P), mk(he=P), mk(ex=P), mk(se=P), mk(ma=P, he=P), mk(ma=P, ex=P, se=P),                    # grades 0 to 2
             mk(vb_n=1), mk(vb_n=1, ma=P), mk(vb_n=1, he=P),                                                       # beading in one quarter does not raise the grade
             mk(vb_n=2), mk(vb_n=3, ma=P, he=P), mk(vb_n=4), mk(irma=P), mk(irma=P, ma=P, he=P, ex=P),             # grade 3 triggers
             mk(he=P, he_4q=P), mk(he=P, he_4q=P, ma=P, ex=P),
             mk(nv=P), mk(prh=P), mk(nv=P, prh=P), mk(nv=P, irma=P, vb_n=2, he=P, he_4q=P), mk(prh=P, ma=P),       # grade 4 and precedence
             mk(nv=P, ma=U, he=U, irma=U), mk(prh=P, vb_n=None), mk(irma=P, ma=U, ex=U), mk(he=P, ma=U),           # unknowns that do not matter
             mk(vb_n=2, he=U, he_4q=U), mk(ex=P, se=U),
             mk(ma=U), mk(he=P, irma=U), mk(nv=U), mk(ma=P, he=U, he_4q=U), mk(vb_n=None), mk(he=P, he_4q=U),      # unknowns that do matter
             mk(irma=P, nv=U), mk(ma=P, ex=U),
             mk(gradable="absent"), mk(gradable="absent", nv=P), mk(gradable="unknown"), mk(gradable="unknown", nv=P)]
    n_pilot = len(cases)                                   # these 40 were sent in the second pilot (one call each)
    # paired boundary checks: each pair differs in exactly one line of the text
    cases += [mk(vb_n=1, ex=P), mk(vb_n=2, ex=P), mk(vb_n=1, ma=P, se=P), mk(vb_n=2, ma=P, se=P),
              mk(he=P, ex=P), mk(he=P, he_4q=P, ex=P), mk(he=P, ma=P, se=P), mk(he=P, he_4q=P, ma=P, se=P),
              mk(ma=P, he=P, gradable="unknown"), mk(irma=P, gradable="unknown"), mk(ma=P, he=P, gradable="absent"),
              mk(irma=P, vb_n=3, he=P, he_4q=P, ex=P), mk(irma=P, vb_n=3, he=P, he_4q=P, ex=P, nv=P),
              mk(ma=P, ex=P), mk(ma=P, ex=P, prh=P)]
    n_hand = len(cases)
    rng = random.Random(SYN_SEED)
    pool = {}
    for obs in itertools.product([A, P, U], repeat=len(RULE_LEAVES)):
        lv = dict(zip(RULE_LEAVES, obs))
        n_unk = obs.count(U)
        if n_unk > 3 or (lv["he"] == A and lv["he_4q"] != A):       # as a model would report it: no threshold claim without haemorrhages
            continue
        g = rule_grade(lv)["grade"]
        key = ("open",) if g == U else (("known" if n_unk == 0 else "unknown_settled"), g)
        pool.setdefault(key, []).append(lv)

    def vbn(lv):
        return None if lv["vb2"] == U else (rng.choice([2, 3, 4]) if lv["vb2"] == P else rng.choice([0, 1]))
    drawn = []
    for key in sorted(pool, key=str):
        items = pool[key]
        rng.shuffle(items)
        for lv in items[:SYN_QUOTA[key[0]]]:
            drawn.append((lv, "present", vbn(lv)))
    everything = [lv for key in sorted(pool, key=str) for lv in pool[key]]
    for g, name in (("absent", "ungradable"), ("unknown", "quality_unknown")):
        for lv in rng.sample(everything, SYN_QUOTA[name]):
            drawn.append((lv, g, vbn(lv)))
    out, seen = [], set()
    for idx, (leaves, g, n) in enumerate(cases + drawn):
        text = serialize_findings(leaves, g, n)
        if text in seen:
            continue
        seen.add(text)
        res = rule_grade(leaves, g)
        stratum = ("ungradable" if g == "absent" else "quality_unknown" if g == "unknown" else "open" if res["grade"] == U
                   else ("known" if res["n_unknown"] == 0 else "unknown_settled"))
        src = "pilot40" if idx < n_pilot else ("boundary_pairs" if idx < n_hand else "drawn")
        out.append({"profile_id": f"syn{len(out):03d}", "leaves": leaves, "gradable": g, "vb_n": n, "text": text,
                    "expected": res["grade"], "stratum": stratum, "source": src,
                    "n_unknown": sum(v == U for v in leaves.values()) + (g == "unknown"),
                    "stress_unknown_he_with_threshold": bool(leaves["he"] == U and leaves["he_4q"] == P)})
    return out
