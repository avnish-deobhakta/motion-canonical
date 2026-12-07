"""
mc_rules.py  --  deterministic keyword mapper for Motion Canonical free text.

Proposes a class (and ICDR grade where stated) for a normalised answer string.
Transparent by design: every proposal records which rule families fired, and
anything ambiguous is sent to clinician review rather than guessed.
"""
from __future__ import annotations
import re

RULES_VERSION = "mc2-rules-1.2.0"

NON = r"(?<!non-)(?<!non )(?<!non)"          # "proliferative" not preceded by "non"
FAMILIES = {
    "batten":              r"batten|ceroid[- ]lipofuscinos|\bcln ?\d|\bncl\b",
    "crao":                r"central retinal arter(y|ial) occlusion|\bcrao\b",
    "crvo":                r"central retinal vein occlusion|\bcrvo\b",
    "brvo":                r"branch retinal vein occlusion|\bbrvo\b",
    "htn_retinopathy":     r"hypertensive",
    "intermediate_amd":    r"age[- ]related macular degeneration|\ba?rmd\b|\bamd\b|(?<!disc )(?<!disk )(?<!nerve head )drusen",
    "melanocytoma":        r"melanocytoma",
    "myopic_staphyloma":   r"staphyloma",
    "myopic_other":        r"myopi|tessellat|tigroid|lacquer crack",   # myopia WITHOUT staphyloma: August was inconsistent, always reviewed
    "pxe":                 r"pseudoxanthoma|angioid streak|peau d.orange",
    "retinal_astrocytoma": r"astrocyt|tuberous scleros|mulberry",
    "rrd":                 r"rhegmatogenous|retinal detachment|\brrd\b|horseshoe tear|retinal tear|giant retinal tear",
    "stargardt":           r"stargardt|flavimaculatus|abca4",
    "pdr":                 NON + r"proliferative diabetic|" + NON + r"proliferative retinopathy|\bpdr\b|neovasculari[sz]ation of the (optic )?dis[ck]|\bnvd\b|\bnve\b|fibrovascular|(diabet\w*).{0,60}vitreous ha?emorrhage|vitreous ha?emorrhage.{0,60}(diabet|pdr|proliferative)",
    "other_dr":            r"diabet|\bnpdr\b|non-?proliferative|\bdm[oe]\b",
    "normal":              r"^(a )?(normal|healthy|unremarkable)\b|normal (adult |paediatric |pediatric |child\w* )?(fundus|retina|posterior pole|appearing)|no (apparent |obvious |significant |visible |definite |evident |clear )?(retinal |fundus |diabetic |ocular )?(pathology|abnormalit|disease|lesion|retinopathy)|within normal limits",
    "abstain":             r"ungradabl|non-?diagnostic|not (gradable|assessable|interpretable|diagnostic)|cannot (be )?(reliably )?(assess|determin|grad|evaluat|interpret|identif)|unable to (assess|determin|grad|evaluat|interpret|identif)|insufficient (image|quality|detail)|inadequate (image|quality)|uninterpretable|no retinal (detail|structure)|poor[- ]quality|technically inadequate|overexpos|underexpos|motion (blur|artefact|artifact)|blurred (image|photo|fundus)|out of focus|media opacity",
}
# Descriptive findings that point at a target WITHOUT naming it.  They never decide a
# class on their own; they only send the string to clinician review.
CUES = {
    "crao":                r"cherry[- ]red|retinal whitening|macular whitening|pale (oedematous |edematous )?retina|box-?car|cilioretinal sparing",
    "crvo":                r"blood (and|&) thunder|(four|4|all)[- ]quadrant|disc (swelling|oedema|edema).{0,40}ha?emorrhag|ha?emorrhag.{0,40}(all|four) quadrants",
    "brvo":                r"hemi-?retinal|hemi-?spheric|sectoral (flame|intraretinal) ha?emorrhag|arteriovenous crossing",
    "htn_retinopathy":     r"cotton[- ]wool|a-?v nicking|arteriolar (narrowing|attenuation)|silver[- ]wir|copper[- ]wir|macular star",
    "batten":              r"bull'?s[- ]eye|neuronal|lipofuscin",
    "stargardt":           r"pisciform|yellow(ish)? flecks|beaten[- ]bronze|macular dystrophy",
    "melanocytoma":        r"pigmented (optic )?dis[ck] lesion|dark(ly)? pigmented (lesion|mass).{0,20}dis[ck]|black (lesion|mass).{0,20}dis[ck]",
    "retinal_astrocytoma": r"calcifi|white (retinal )?(mass|nodule|lesion)|glistening",
    "pxe":                 r"streaks",
    "rrd":                 r"retinal break|tobacco dust|shafer|detached retina|serous retinal detachment|exudative retinal detachment",
    "pdr":                 r"neovasculari|preretinal ha?emorrhag|vitreous ha?emorrhag|tractional",
    "intermediate_amd":    r"geographic atrophy|choroidal neovasc|\bcnv\b|macular degeneration|disciform",
    "myopic_staphyloma":   r"peripapillary atrophy|tilted dis",
}
_CX = {k: re.compile(v) for k, v in CUES.items()}
_RX = {k: re.compile(v) for k, v in FAMILIES.items()}
TARGETS = [k for k in FAMILIES if k not in ("normal", "abstain", "other_dr", "myopic_other")]

def classify(s: str):
    """Returns (proposed_class, confidence, fired).  confidence in {high, low}."""
    if not s:
        return "abstain", "low", []
    fired = [k for k, rx in _RX.items() if rx.search(s)]
    f = set(fired)
    if "pdr" in f:
        f.discard("other_dr")                        # pdr outranks generic DR
    if "normal" in f and f - {"normal", "abstain"}:  # "no diabetic retinopathy" style phrases
        if f & {"other_dr"} and re.search(r"no (\w+ )?(diabetic )?retinopathy", s) and not re.search(NON + "proliferative|microaneurysm|ha?emorrhag|exudat", s):
            f = {"normal"}
    if "myopic_other" in f:
        f.discard("myopic_other")
        if "myopic_staphyloma" not in f and not (f - {"normal", "abstain"}):
            return "myopic_staphyloma", "low", fired   # clinician decides whether plain myopia counts
    disease = f - {"normal", "abstain"}
    if len(disease) == 1 and not ({"normal", "abstain"} & f):
        d = next(iter(disease))
        other_cues = [k for k, rx in _CX.items() if k != d and rx.search(s) and not (d == "pdr" and k in ("pdr",))]
        if other_cues and d not in ("other_dr",):
            return d, "low", fired + [f"cue:{c}" for c in other_cues]
        return d, "high", fired
    if len(disease) == 1:                            # disease named alongside a normal/abstain cue
        return next(iter(disease)), "low", fired
    if len(disease) > 1:
        return sorted(disease, key=lambda d: TARGETS.index(d) if d in TARGETS else 99)[0], "low", fired
    if f == {"abstain"} or f == {"normal", "abstain"}:
        return "abstain", "high" if f == {"abstain"} else "low", fired
    if f == {"normal"}:
        return "normal", "high", fired
    cues = [k for k, rx in _CX.items() if rx.search(s)]
    if cues:                                         # a target described but not named: clinician decides
        return "other_named", "low", fired + [f"cue:{c}" for c in cues]
    return "other_named", "high", fired              # names no target and describes none

def icdr(s: str, cls: str):
    if cls == "pdr":
        return "4"
    if cls == "normal":
        return "0"
    if cls != "other_dr":
        return ""
    if re.search(r"moderate[^a-z]{0,3}(to[^a-z]{0,3})?severe", s): return "3"
    if re.search(r"severe (non-?proliferative|npdr)|severe diabetic", s): return "3"
    if re.search(r"moderate (non-?proliferative|npdr)|moderate diabetic", s): return "2"
    if re.search(r"mild (non-?proliferative|npdr)|mild diabetic", s): return "1"
    return "npdr_unspec"
