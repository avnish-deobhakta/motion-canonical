# Leaf study | Round 3 confirmation review

20 December 2026 · Draft 0.3 · **Conditional approval of the design. Correct the implementation and registration discrepancies below before study calls.**

The 81-image H1 and four-vendor H2 can stand. I found no reason to change the cohorts, hypothesis tests or text prompt. File 02’s remaining list is incomplete. The most consequential risk is treating an incomplete run as a completed experiment.

## 1. Round 2 regression results

I reran independent cases through build_tables with synthetic records, plus the self-contained rule and statistics sections of the supplied tests.

| Fixture | Result |
|---|---|
| Grades 0, 1, 2 when an open answer is expected | Pass. Split earns no credit in synthetic or own-text scoring. |
| One correct grade in three scheduled slots | Pass. Invalid. |
| Missing reply to a scheduled changed mask input | Pass. Invalid. A missing request in the manifest is a different failure, below. |
| Only two vendors represented | Pass. Default refusal. Explicit partial mode suppresses H1 support and registered H2 status. |
| All image calls failed versus no records for an image | Pass for H1. Both invalid. Secondary agreement still differs. |
| Bounds varying only unresolved outcomes | Pass. For invalid, ungradable and unresolved against three successes the interval was [2/3, 1]. |

The supplied exhaustive test passed all 17,496 feasible states and flagged 2,187 contradictions. The two-image H2 fixture again gave upper-tail p = 0.12079 against the analytic 0.125. The exact paired test, Holm, grouped repairs, ties and 3,000 serialization round trips passed the supplied checks.

## 2. Fix before authorizing the run

### A. Validate the complete schedule and the records actually scored

- **Missing text arm.** With all four vendors represented in the image log and an empty text log, build_tables returned panel_complete = True. File 05 validate_log can also return clean for an empty file. This is a check for inconsistent answered records, not completion. Require separate status for the H1 image and reference arms, H2 mask calls and descriptive arms. Reconcile scheduled IDs to terminal statuses. Preserve individual technical failures in denominators as planned. A wholly unrun arm must not generate a registered comparison. A notebook check is sufficient if it is mandatory, tested and frozen.
- **Missing prompt hash.** I changed the prompt in an answered record, omitted prompt_sha and obtained clean = True. Require the expected hash on every answered record, check any retained prompt against it, and reject duplicate scheduled IDs before converting to a dictionary. Verify this against the pinned DR6 record format. Reconcile before generating stage 2 and again before scoring.
- **Changed variant absent from the request file.** With a changed mask text omitted from the manifest, two missing answers became wrong numeric grades through primary-response substitution. Verify exact equality between the scheduled variants and the variants whose strings differ from the primary, including their text hashes. Reuse a primary response only after equality of the actual strings is established. Assert 231 primary, 15 mask, 10 reread and 38 linked reread cases for this build.
- **98% policy.** The unrounded comparison is fixed. The promised rerun excluding affected vendors or kinds needs a driver. Specify the affected analyses and keep any reduced panel explicitly descriptive. Do not recalculate the registered family over fewer vendors.

### B. Prevent missingness from becoming agreement

I set all image records to failed in a synthetic four-vendor run. File 06 reported **1.000 isolated-versus-bundled agreement on every predicate**. Both paths collapse technical failures and splits to cannot_assess before testing equality. Under vote_order a logged all-failed image also counted as a match, while an image with no records did not. The primary H1 failure count was correct in both cases.

Use valid winning states for agreement. Show definite matches, joint explicit abstentions, splits and insufficient replies separately. A pair of technical failures earns zero matches on the scheduled denominator and has undefined agreement conditional on usable pairs. Apply the same convention to rule-then-vote. Keep leaf vote counts and reasons through aggregation. Report text ungradable separately from reason majority. In call_check, require schema_complete for isolated completeness just as for bundled replies. An isolated HE answer of absent with neither quarters nor threshold still passes the current completeness check.

**Quarter placement changes the unit.** File 06 counts individual positive calls with usable locations. A single image can contribute three times, or once even when the voted answer was absent. Register that conditional call-level quantity explicitly or implement image-level localization. For the latter, restrict to true-positive voted images, require two valid votes per included quarter, report missing localization coverage and freeze the treatment of empty voted sets. The plan currently says image is the unit.

### C. Keep the SUSTech calls separate from own-text generation

The descriptive check is acceptable. File 10 supports 16 EX-only, 6 SE-only and 16 both. Report EX specificity as correct out of six annotated negatives. With the two DR6 overlaps removed the denominator is four. No inference about ordinary clinical specificity follows from these quotas.

File 08 assigns arm=image to the 38 extra images. If the notebook uses the single image log described in the plan, own_findings will include them and write_text_own_requests will create **114 unintended calls per model**. An entirely missing main-study image can conversely disappear. Use a separate log or filter stage 2 against the 327-image registry and assert the full vendor × image grid. Assert 981 own-text calls per model, zero SUSTech check IDs among them, and run file 08 score separately. File 05 planned_calls and file 09 total 17,197 before this separate check. The combined manifest must explicitly add 228, giving 17,425 per model and 69,700 across four APIs.

## 3. Does file 06 deliver the registered analyses?

**No.** The H1 primary and label-tier comparisons and the main H2 permutation are implemented. For the rows below, either add the promised computation in the frozen reporting code or narrow the plan before registration. Checking top-level dictionary keys will miss these discrepancies.

| Plan item | Remaining difference |
|---|---|
| Paired estimates | Pooled and sensitivity outputs contain p-values without the promised intervals. Isolated versus bundled gives counts and a p-value but omits the signed difference and interval. Add the estimates or omit extra inferential outputs on descriptive contrasts. |
| Minimum repairs by tier and grade | Only failure counts are stratified. Sizes, ties, membership, sets, weights and grade-correct discordances are pooled. weighted_share accumulates units of failures, not proportions. Sum without intermediate rounding and divide by the relevant failure count if reporting shares. |
| H2 and overlap | Missing unanimous failure including nonanswers, separate invalid versus unresolved tallies, and the expanded-panel rescue and majority analyses. The five-model permutation alone does not supply them. Report individual nonreturns alongside majority nonreturns for comparable denominators. |
| Size refinement | File 06 caps the bootstrap at 500, while the plan specifies 2,000. Remove the cap or register the exception. Secondary item 7 still says contrast adjustment despite the detailed size-only method. Delete that phrase. |
| DR6 exclusions | H1 core and label exclusions exist. The broader wording also covers nine DDR overlaps and two SUSTech overlaps. Run the additional restricted analyses or state the exact scope. |
| Tiles | Accuracy by crop size is present. There is no diameter-based curve, parent-image bootstrap or full response distribution by lesion, size and truth. Pass the exact file 09 contrast thresholds, dark 0.0414 and bright 0.0958, with the strict greater-than comparison. The plan rounds them and the default scorer skips contrast altogether. Iterate over scheduled vendors even if a tile log is empty. |
| Other outputs | Complete the acknowledged isolated/bundled accuracy by leaf. Specify whether VB means any beading or the two-quarter predicate. The latter is what file 06 scores. The 22 unmatched images are counted by reference grade only. State whether that is the intended description. |

## 4. Written rule and synthetic ceiling

I independently decoded the ten serialized lines, enumerated allowed completions including quality and HE consistency, and obtained the expected output on **187 of 187 distinct texts**. There were 116 numeric, 60 open and 11 ungradable answers, including nine unknown-HE/positive-threshold stress cases. I found no residual ambiguity requiring a prompt change. Align the short rule paragraph with the explicit fallback in the text prompt for one-quarter beading.

File 09 reports 561/561 correct calls per vendor, 2,244 total. All 187 inputs were therefore seen before registration. Label the 40/147 split as **earlier pilot exposure versus first tested in pilot 3**. All 187 are now repeat checks. The result supports exact performance on these fixed inputs and can detect later drift. It cannot establish performance on unseen profiles, rank tied models or identify why direct image grading fails. No further synthetic expansion is required.

## 5. Final release checklist

Close all five items in file 02 if retaining the stated analyses and open model. Pin the DR6 implementation and prompt, document actual APTOS exclusions and centroid counts, freeze and test the notebook, complete the Qwen pilot and implement the paired leaf accuracy outputs. File 11 confirms eight-connected counts by centroid. Correct the remaining statement in the limitations that no study image has ever gone to a model, given the disclosed 32 prior DR6 exposures.

Add the schedule and agreement tests above, reconcile the combined run manifest, and close the output table by implementation or explicit scope edits. Run one simulated report with complete data and another with omitted arms, missing hashes and failed replies. **Once those checks pass, I would register without another design review.**

Scope of verification — I used synthetic records and temporary keys with stand-ins for unavailable external DR6 dependencies. I ran the independent checks and the portable portions of the supplied tests. I could not verify the live runner, raw pilot records, actual image keys or the forthcoming study notebook. The pilot figures are from the supplied reports.
