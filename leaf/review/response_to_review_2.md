# Response to independent review 2 (20 December 2026)

"Plan" is file 03. Section numbers follow the review.

## 1. Which comparison to register

- **Primary cohort.** Accepted. H1 is on the 81 IDRiD photographs, in your wording almost verbatim. The 150 grade 0 and 1 images are a separate test with their own Holm family; the pooled 231 is secondary with its weights stated. We confirmed that all 81 core images are hard-exudate positive, so the core has 11 distinct texts and no grade 0 or 1.
- **Pattern weighting.** `drop_duplicates` is gone. `pattern_weighted` averages the paired difference within each distinct text and then across texts, and reports text success as the mean of within-text rates.
- **Bootstrap strata.** Now dataset, tier and exact reference grade.
- **Power.** Your corrected figures adopted, including the 56.9% maximum at 10% discordance on 81 images.
- **Scope of inference.** Stated as you put it.

## 2. Scorer errors

All six fixtures are fixed and are now tests (`tests/test_score.py`, last block; `tests/test_leaf.py`, voting block).

| Your fixture | Now |
|---|---|
| Three grades 0, 1, 2 where the rule is unresolved | `classify_votes` returns reason "split", grade None; `matches_rule` is false. |
| One logged grade of three scheduled | Slots are built from the schedule; quorum is two of three; result is invalid, reason too_few_valid. |
| Changed mask request missing | The primary reply is reused only when no variant request exists for that image (identical text by construction). A missing reply to a changed request is invalid. |
| Two vendors only | `build_tables` raises unless `allow_partial=True`, which labels the panel incomplete, sets `supported` false and marks H2 unregistered. |
| All image calls failed but logged, or never logged | Both are invalid with reason too_few_valid: an unresolved result whose every unknown input lacked a quorum of valid replies is a technical failure. |
| Bounds | Only unresolved results vary; fields renamed `bound_unresolved_low` and `bound_unresolved_high`. |

Also done: `classify_votes` returns grade, reason, valid and winning counts; `gradable_reason` is kept; `validate_log` checks task id, vendor, arm, image, repeat, prompt id and prompt hash and rejects duplicates and extras; the 98% floor is compared before rounding (961 of 981 fails; test included); every table keeps scheduled denominators.

**Missing outputs.** Now emitted by `build_tables`: DR6 exclusion (core and label), feasible-set inclusion and size, non-answer reasons, direct by workflow, direct matrices by tier, reader agreement tables for all four reader leaves, isolated against bundled (paired difference, grade transition table, high-grade triggers, per-leaf agreement), vote order, grade 0 false alarms per finding, reference against dataset, rescue, majority vote, quarter placement, tile co-responses and the native-contrast tabulation. The test asserts the full set of output keys.

## 3. Text rule

- Reworded close to your suggestion: ordered check of grades 4, 3, 2; then microaneurysms; beading in exactly one quarter has no effect; unknowns over all jointly possible assignments; the hemorrhage threshold requires hemorrhages; unknown quality allows both.
- The introduction now says the findings are written out for a grading exercise.
- Reply checks: hemorrhages in fewer than four quarters with "more than 20 in every quarter" is a conflict (presence stands, threshold unresolved); schema completeness is separate from a usable answer, so an all-absent bundle without quarter keys, or hemorrhages absent without the threshold field, is not complete.
- The lower-median rule for the beading count is stated.
- Synthetic set: 187 profiles; 15 paired boundary cases added; the 40 pilot-exposed profiles reported apart; the nine unknown-hemorrhage stress cases flagged; unknown counts in own findings tabulated, with more than three reported apart.
- **Abstract claim.** The "verification lies in reading the image" inference is removed from the plan. The plan registers counts and leaves interpretation to the Discussion. Isolated against bundled is prespecified.
- The one unusable reply in pilot 2 was Google on syn07 (beading in one quarter, nothing else), which ran to the output limit. With the new wording every model matched on that profile in all three repeats.

## 4. Attribution and reference

- Renamed a minimum-repair analysis with your caveat. Ties: number of tied images, union and intersection membership, the repair sets, and unit weights labelled as a convention. A second cost groups hemorrhage presence and count as one question. Discordant findings among grade-correct images are reported. Directions are "model positive, reference negative" and the reverse.
- Mask-only and second-read analyses are called sensitivity analyses, with the statement that neither bounds bias. The range over the two reads is reported as a range over those two choices. Beading kappa and IRMA positive agreement are in the plan; new vessels and preretinal hemorrhage tables are emitted. Hemorrhage-triggered and reader-triggered grade 3 are counted apart.

## 5. H2 and the pilot

- Your two-image fixture is a test (expectation 0.25, upper tail 1/8). `by_truth` now has excess; the null distribution, single-image strata and their contribution are reported; phi is given within leaf and a pooled value is labelled marginal; the size bins refine dataset, truth pattern and leaf; the lower edge of each bin is included; the contrast adjustment is removed from the plan.
- Isolated stays primary.
- Disclosure items 1 to 3: done in the plan (one call per text input in pilot 2; reference arms not exercised; Google 39 of 40; one own-text match was an open answer; order of decisions dated; wording "no call under this study's protocol").
- Item 2: manifests regenerated; current arithmetic is 17,425 calls per model.
- Item 4: `audit_sets` found no duplicate prepared image across tiers or pilot images. DR6 overlap is 1 of the 81 primary images, 9 of 96 DDR core, 20 of 150 label tier. The reserve path now checks patients.
- Item 5: the prompt names the middle 64 by 64 pixels; a lesion qualifies only if every pixel is within 56 native pixels of the anchor (your clipped case is a test); contrast columns are named native. Tiles were recut as set v3.

## Not done yet (to close before the first study call)

- Pin the external DR6 library by version and hash in the registration manifest, with its unchanged direct prompt and parser.
- Write into the plan two facts the code already fixes. APTOS: the 200 images of the earlier paper were excluded from the pool before the draw (the build recorded no failure of that step), and no drawn image was already in the study or pilot sets. Hemorrhage counts per quarter: touching lesions are one lesion (8-connected), and a lesion is counted in the quarter that holds its centre of mass (`quadrant_counts` in file 11); it is never counted in two quarters.
- The study-run notebook, with the same schedule validation, and the freeze step.
- The open-weight model test on the pilot images.
- Per-leaf isolated against bundled accuracy (agreement is emitted; accuracy by version is not yet).
