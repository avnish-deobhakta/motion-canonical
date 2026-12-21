# Response to independent review 3 (20 December 2026)

Section letters follow the review. "Plan" is `prereg/SAP_leaf_v1.md`; code is in `code/`; tests are in `tests/`.

## 2A. Schedule and scored records

- **Missing text arm.** Fixed. `validate_log` reports `clean` and `complete` separately, and an empty log is clean and not complete. `build_tables` refuses a registered comparison unless every panel model has replies in the image, reference-text, own-findings and synthetic arms.
- **Missing prompt hash.** Fixed. Every answered record must carry the prompt hash and it must match the scheduled prompt; repeated task ids in a schedule are reported.
- **Changed variant absent from the request file.** Fixed. `check_reference_requests` raises unless the sealed requests equal the texts rebuilt from the keys, with a mask-only or second-read request for exactly those images whose text differs. Scoring calls it first.
- **98% policy.** Stated in the plan: the registered tests are reported as run; the same tables without an affected vendor are descriptive; the registered family is never recalculated over fewer models. `build_tables(exclude_vendors=...)` produces the descriptive version and labels it as not registered.

## 2B. Missingness and agreement

Fixed. Isolated against bundled, and vote order, report six categories (same definite answer, different definite answers, both abstained, one abstained, split, too few valid replies). Only the first is a match, on the scheduled denominator. Quarter placement is registered as a call-level quantity and labelled so in the output.

## 2C. SUSTech calls

Fixed. The exudate-check calls use their own arm (`exudate_check`) and their own log, and `own_findings` reads only the image arm. Stage 2 requests are written for exactly every vendor and every registry image (981 calls per model), including an image with no reply. Hard-exudate specificity is reported as a count of six (four without companion-study images).

## 3. Registered analyses

- **Paired estimates.** Every paired comparison now carries the signed difference and a 95% interval.
- **Minimum repairs.** Sizes, ties, membership, sets and weights are stratified by tier and by tier and reference grade; weighted shares are units divided by failures.
- **H2 and overlap.** Added for the panel and for all models: pairs where no model was correct (non-answers included), pairs where every model gave a definite error, rescue counts, majority vote with single-model non-answers alongside, and H2 without companion-study images.
- **Size refinement.** The bootstrap uses the registered 2,000 resamples everywhere. "And contrast" was deleted from the secondary list.
- **Exclusions.** The plan gives the count removed in each analysis (1 of 81, 20 of 150, 10 of 177, 2 of 38).
- **Tiles.** Added: answers by lesion size and truth, balanced accuracy in five fixed diameter bins with intervals from resampling parent images, and the fixed contrast thresholds 0.0414 and 0.0958 with a strict greater-than.
- **Other outputs.** Bundled-question leaf accuracy added. Venous beading is scored as the two-quarter criterion. The 22 unmatched images are shown by reference grade only, and the plan says so.

## 4. Synthetic set

Relabelled in the plan: all 187 inputs were sent before registration, so in the study run they are a repeat check on fixed inputs.

## 5. Release checklist

- The companion study's library is pinned by hash; its direct-grade prompt and image preparation are also written out in `prereg/borrowed_from_companion_study.md`.
- APTOS exclusions and the hemorrhage counting rule are stated in the plan.
- A dry check on the real build passed: 231, 15, 10 and 38 written findings, 81 and 177 core images, 150 label-tier images, 2,048 tiles, 187 synthetic sets, 38 exudate-check images, 17,425 calls per model.
- The open-weight model was piloted (fourth pilot in the plan). Two changes followed, both applied to every model: only text after the end-of-reasoning tag is read, and quarters written as one comma-separated string are read as the list they name.
- The study run is driven by `code/leaf_study.py`, which refuses to write stage 2 requests, to freeze or to score when a step is unfinished or a log has changed. It was rehearsed on the pilot logs in the registration notebook before the commit.
- Simulated reports: `tests/test_score.py` runs one complete fabricated study and versions with an unrun arm, missing hashes, a request file missing a changed variant, and all image replies failed.

No further design review was requested by the reviewer once these checks passed.
