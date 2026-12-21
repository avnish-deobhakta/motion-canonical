# Leaf study | Independent preregistration review 2

Draft 0.2 · 20 December 2026 · **Targeted major revision. Hold registration and study calls until the endpoint, prompts and scoring agree.**

## 1. Which comparison is worth registering? (Questions 1, 2 and 4)

**Restore the 81 IDRiD photographs as the primary H1 cohort.** Keep the 150 label-tier photographs as a prespecified low-grade stress test. Show the pooled 231 as a secondary estimate with explicit weights. Keep all 177 mask images for H2. This requires no new images, reader or calls.

The revised failure difference is well defined. The pooled statistic answers a legitimate question about a deliberately constructed mixture, but 150/231 (64.9%) of its weight comes from converting grades into findings and then reconstructing the grades. For those cases the text arm receives one of two answer templates. Image quality, actual visible MA status and absence of every other finding were never independently established by this conversion. A mismatch is disagreement with a grade-derived template. Calling it a false finding against lesion truth is unjustified.

The decisive evidence is file 09. There are **13 distinct primary texts across 231 cases**. All 81 core images yielded a hard-exudate ladder, so check the whole-image key for EX positivity on all 81. If confirmed, the core has no grade 0 or 1 by construction, leaving 11 distinct core texts. Tier, severity, reference method and partly dataset are inseparable. The table split exposes this design feature but cannot adjust it away.

I put 81 concordant successes and just 15 image-only failures among 150 label cases into paired_summary. The pooled gap is +6.49 points, exact p = 0.0000610 and even four times p is 0.000244. **The core effect is exactly zero.** This is a counterexample, not a prediction. The opposite concentration is equally possible. If retaining pooled H1, state the mixture in the abstract, show both tier effects alongside it, and restrict any claim of replication across tiers to evidence in each.

### Suggested H1 language

> For each of four prespecified API models, we estimate the paired difference in failure to reproduce the study-defined reference grade on 81 IDRiD photographs. We subtract the failure rate with supplied reference findings from the failure rate with isolated image questions followed by deterministic grading. We report the signed discordances and two-sided exact McNemar tests with Holm correction. Separately, we apply the same comparison to 100 grade-0 and 50 grade-1 images using grade-derived templates.

The exact test assumes fair independent discordance signs under its conditional null. The image bootstrap describes hypothetical case resampling. Neither estimates uncertainty over a universe of clinical patients, prompt formulations, model releases or rule patterns. Repeated identical inputs estimate repeat performance under those inputs. They add no logical diversity. Report text performance both per case and as the equal-weighted mean of within-text success rates. For a paired pattern-weighted estimate, average paired differences within each text, then average those means. The current drop_duplicates keeps an arbitrary first image for each pattern and could select one source for both low grades. “Unique inputs only” could also mean singletons. Replace that wording and procedure.

**Power verified.** At two-sided .0125 and 10%, 20%, 30% and 50% discordance, the respective 80% gaps for 231 are 6.95, 9.96, 12.24 and 15.76 points. For 81 they are unattainable, 16.34, 20.25 and 26.41 points. At 10% discordance the maximum power for 81 is 56.9%, not zero. These are homogeneous paired-design scenarios. Specify bootstrap strata explicitly. The current code groups all grades ≥2 together by using min(grade,2). A zero-error percentile interval of [0,0] would describe the empirical resamples only.

## 2. Errors that the current scorer can turn into apparent success (Questions 1 and 9)

**Fix these before trusting a near-perfect result.** I exercised files 04–07 with independent synthetic cases, including build_tables with in-memory records and a temporary synthetic key. The following are reachable behaviors. They do not assert that an actual study run has failed.

| Regression fixture | Observed in draft 0.2 | Required behavior |
|---|---|---|
| Three valid text grades 0, 1, 2 when the rule is unresolved | Both own-text and synthetic summaries award a match. I reproduced this with all four vendors and all three repeats. | A split is a failed vote. Only a majority explicitly answering cannot_determine earns credit for that rule outcome. |
| One logged grade 4 of three scheduled, reference 4 | voted_text accepts it as correct because vote_grades lowers the quorum to observed length. | Populate scheduled repeat slots first. One valid vote is invalid for the three-repeat study. |
| A changed mask request is missing, primary text grade 4, mask reference 0 | build_tables substitutes 4 and reports a wrong numeric answer. | Reuse only if the serialized strings are identical. Otherwise record missing and stop reconciliation or mark invalid under the frozen policy. |
| Only two API vendors in image logs | The scorer runs H2 on two and Holm on available tests. | Require all four planned vendors for the registered panel. Report partial panels separately. |
| All image calls fail but leave a logged record | Image output is unresolved. No image records at all gives invalid. | Define technical failure from the scheduled slots, retaining reasons independently of the grade. |
| Two ungradable/invalid image outcomes versus two text successes | Lower bound is 0 although neither image outcome is classified unresolved. | Code varies all nonnumeric states. Either rename these all-nonreturn bounds or vary only unresolved states as written. |

The split bug affects the evidence for rule execution even with perfect logging. There are 58/176 synthetic profiles for which the expected output is unresolved. Primary reference grades are numeric, so this particular bug does **not** turn splits into H1 successes. The missing-repeat bug can.

**Implementation contract.** Return grade, reason, valid count and winning count separately. Require two distinct scheduled repeats for a majority. Keep explicit abstention, split, insufficient valid replies, ungradable and invalid distinct through scoring. Do not credit agreement from two missing or split outcomes. Preserve gradable_reason in own_findings. Distinguish agreement with a genuinely indeterminate rule from successful numeric grading. Key all records to the schedule, validate task ID, arm, vendor, case, repeat and prompt hash, and reject duplicates or extras before scoring. Compare the 98% floor before rounding. For example 961/981 is below .98 but rounds to .980. Always show scheduled denominators for synthetic, own-text and tile results, including missing rows.

Minimal regression assertions for the revised scorer

~~~python
# Pseudocode for the planned three-repeat contract.
assert classify([0, 1, 2]).reason == "split"
assert not matches_rule([0, 1, 2], "cannot_assess")
assert matches_rule(["cannot_determine", 1, "cannot_determine"], "cannot_assess")
assert classify([4, None, None]).reason == "too_few_valid"
assert classify([0, 0, None]).grade == 0
assert not meets_floor(961, 981)
~~~

**Other missing outputs beyond the response letter.** File 06 does not emit the DR6 exclusion, feasible-set inclusion and size, nonreturn reasons, direct-by-workflow cross-tab, direct matrices split by tier, reader agreement tables, isolated-versus-bundled leaf comparisons, vote-order comparisons, grade-0 unanimous alarms, or the dataset-reference matrix. The supplied test asserts exactly the current sensitivity keys, omitting the DR6 exclusion. Add output-level assertions and run a mock full report. Include or remove every promised analysis before freezing. The extra key producing HE-4Q, the unchanged direct prompt and DR6 parser are external to this packet. Include their source and version, plus border-crossing hemorrhage counting rules.

## 3. The text rule is ambiguous on actual test inputs (Questions 2, 8 and 9)

**Fix the wording before spending calls.** With beading in one quarter and no other findings, syn007 expects 0. With MA added, syn008 expects 1. The prompt currently requires “none of the findings” for 0 and no other finding for 1. A reader sees beading in both. The program ignores it below two quarters. The pilot tables do not identify which profiles were wrong. Do not infer that these caused the two errors seen for each of two vendors.

Suggested replacement

> If image quality is inadequate, return ungradable. Otherwise check grades 4, 3 and 2 in descending order and stop at the first applicable grade. If none applies, return 1 when microaneurysms are present and 0 otherwise. Beading in exactly one quarter has no effect on this rule. For unknown values, consider all jointly possible assignments. More than 20 hemorrhages in every quarter requires hemorrhages to be present. Unknown quality permits both adequate and inadequate quality. If every admissible assignment produces the same output, return it. Otherwise return cannot_determine.

Preserve the explicit grade 4, 3 and 2 triggers. Nine profiles combine unknown HE presence with a positive HE-4Q predicate. Flag them as logical stress cases. The image parser also accepts HE present in only one named quarter together with more than 20 in every quarter, with zero problems. Keep independently usable presence, flag the conflict and make the threshold unresolved under a prespecified policy. Check malformed or duplicate quarter lists, conflicting nested and top-level thresholds, and missing required fields. An all-absent bundle without any quarter keys can pass complete, and isolated HE absent without the threshold passes complete. Separate schema completeness from logical sufficiency. State the lower-median VB count policy used after threshold voting.

The isolated instructions are reasonably balanced. Naming and describing one lesion at a time can change the response threshold. Repetition cannot remove that effect. Avoid claiming a directional wording bias from ten images. Use identical field contracts in both prompts. Replace the text context about observations recorded from a person with diabetes with a neutral statement that these are findings for a grading exercise, since some are constructed profiles.

### What would support an abstract claim?

Mechanical checkability follows from having an executable rule. Reliability is empirical. Lead with actual counts, worst-performing model and error types. Show all of the following before drawing an inference.

- Reference texts by tier and by distinct pattern, with per-call and majority results. Separate wrong numbers from nonreturns. Report the paired difference for bundled as well as isolated questions.
- Own-text agreement on determinate numeric inputs, explicitly unresolved inputs and ungradable inputs separately. Show introduced and corrected errors, with their respective at-risk denominators. This is the most informative check that performance extends beyond clean reference templates.
- Synthetic results separately for the 40 pilot-exposed profiles and the 136 added profiles. Freeze any proposed acceptability threshold before the run or report rates without a pass/fail adjective. Do not treat profiles selected by quota as an independent clinical sample.

Suggested abstract sentence if supported

> Across the four models, agreement with the specified rule was [range] on supplied reference findings and [range] on the models’ own written findings. The image workflow failed more often by [range] percentage points on the core photographs, of which [range] points reflected nonnumeric responses.

Delete the inference that verification lies entirely in reading the image. This experiment does not test a verification intervention, isolate reader error or observe the process used for direct grades. The isolated-versus-bundled result may itself be the more informative finding.

### Synthetic coverage actually generated

| Expected output | 0 | 1 | 2 | 3 | 4 | Unresolved | Ungradable |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 176 | 2 | 2 | 32 | 37 | 35 | 58 | 10 |
| Added 136 | 0 | 0 | 24 | 28 | 28 | 48 | 8 |

The 176 are a reasonable fixed challenge set. The draw is over threshold predicates, with VB counts sampled afterward. It excludes HE absent with unknown threshold and limits unknown leaf predicates to three, with quality handled separately. It does not sample all feasible written descriptions uniformly. Report the exact manifest and tabulate the unknown counts in actual own findings. For cases beyond the cap, report own-text behavior separately. Add paired boundary checks changing only VB 1→2, HE-4Q no→yes, unknown quality and a grade-4 override. Do not inflate low-grade diversity by counting duplicate templates. Correct wording and rerun the nonstudy pilot before freezing.

## 4. Attribution and reference uncertainty (Questions 3 and 5)

**Keep attribute as a minimum rule-input repair analysis.** Its exhaustive search is appropriate for this definition. It measures distance to the grade under a particular representation. It cannot identify why a model failed or how many independent visual mistakes it made.

- I supplied an all-negative response against a reference with HE, EX and SE. There are three tied singleton repairs. The present aggregation counts one failure for each of three findings. Report the number of tied cases, union and intersection membership, and the actual repair sets. If allocating a total of one unit per failed image, divide equally among tied sets and then among members of each set. Label that as a weighting convention.
- All negative against HE plus HE-4Q requires two predicate changes because changing only HE-4Q creates an impossible state. Both derive from a single question. Report a second repair cost grouping HE and HE-4Q as one question. Keep quality and technical failures separate from lesion claims. A forced correction of one predicate may still leave uncorrected wrong findings.
- Correct NV can hide every lower error. Provide counts of discordant leaves among grade-correct images, including the number with any disagreement. Cross-tabulate failure attribution by tier and reference grade. Call reader-based and inferred directions “model positive/reference negative” and the reverse.

**No second reader is necessary for a narrowly labeled agreement study.** The mask-only and reread analyses are sensitivity analyses. Neither gives mathematical bounds on clinical bias. The former changes the task, removes all grade-4 triggers and leaves HE-4Q as the sole grade-3 trigger. It retains the model quality gate. The latter selects all 19 mismatches plus 19 matches among the 59 linked cases, changes resolution and follows within a day. It describes that enriched subset only. Preserve matched text requests and report grade shifts and corresponding H1 shifts on the same 38.

For VB ≥2 the reads have 35/38 agreement, zero shared positives in three positive-by-either cases and κ ≈ −0.036. For IRMA the positive agreement is 57.1%. Report NV and PRH tables too. For grades 3 and 4 the surviving claim is agreement with this study rule using this reader’s observations. No clinical sensitivity for severe NPDR or PDR follows. Separate HE-triggered grade 3 from reader-triggered grade 3. If true robustness limits are wanted, show worst-case assignment over the two observed adjudications per reread image, keeping the matched text result attached. Describe these explicitly as bounds over those two choices only.

## 5. H2 and the pilot (Questions 6 and 7)

**Retain H2 with its restricted interpretation.** Within identical truth vectors, permuting whole error vectors is equivalent for the stated statistic to permuting whole answer vectors and then scoring. In a two-image stratum I gave all four models the same two errors, one miss and one false alarm, on the first image. Exact expectation is 0.25 and upper-tail probability 1/8. The supplied code returned 0.25 and 0.12079 over 10,000 draws. The implementation and narrowed claim agree conditional on a complete panel.

Report the contribution of fixed strata and cells where the statistic cannot vary, the null distribution and excess separately by truth. Current by_truth omits the excess field. Pooled phi mixes lesion types and prevalence, so label it marginal and show within-leaf results. The exploratory bins must retain dataset, leaf and truth pattern and then add size to constitute refinement. “Dataset only” on negatives coarsens the null. Define the boundary at 50 explicitly, since code assigns exactly 50 to “over 50.” Remove the contrast-adjustment promise unless actually implemented. H2 remains sensitive to common difficulty and shared annotation mistakes. Separate .05 families are defensible when reported separately without a global “either significant” claim.

**Keep isolated primary.** It predates the second pilot. File 08 supports the Anthropic marginal counts of 5/10 high grades isolated, 1/10 bundled and 1/10 direct. It does not establish which individual cases changed or that five were errors. Prespecify the paired isolated-versus-bundled failure difference, high-grade transition matrix, and triggers by model. Show them even when the primary conclusion weakens. If the effect disappears with bundling, describe prompt-specific performance.

### Disclosure and reproducibility fixes

1. The printed second pilot used three image repeats but **one** synthetic and **one** own-text call per input. It did not exercise the reference, mask or reread arms through the live runner. Google synthetic usability was 39/40, below the stated floor. The own-text 40/40 includes one unresolved match. State each fact and distinguish the one-call pilot from the planned majority endpoint.
2. File 09 records the earlier 40-profile build, 16,756 calls per model and 67,024 API calls. The current 176-profile arithmetic is 17,164 and 68,656. Regenerate the manifest and exact queues under final code, with one model lock across stages. Record the prompt change from this review. An unchanged pilot report cannot certify a changed prompt.
3. Explicitly date the decision to promote the 150 cases into primary H1 relative to pilot 2 and inspection of the 13-pattern count. Clarify DR6 access for the additional 20 overlapping label images, actual APTOS exclusions and whether the pilot error profiles were inspected individually. Replace “no study image has been sent to any model” with “no calls under this study protocol have been made on study photographs,” if accurate. The packet supplies no evidence of selection on current study outcomes.
4. Check duplicate prepared hashes across all tiers and pilot images, plausible re-encodings, and patient uniqueness after DR6 reserve selection. The reserve path does not re-check patient identities at final selection. Report actual overlap counts in each analysis. Ten overlaps among 177 do not imply ten among 81.
5. A tile wording mismatch remains. The code checks a central square of side 1/8 of the width, while “within about one eighth” can mean twice that extent across. Specify the middle 64 × 64 pixels of each 512-pixel image. A bounding box ≤112 does not ensure containment around an off-center centroid. My synthetic 492-pixel component passed eligibility with 464 pixels retained at 128. Audit actual retained fractions and margins before using full-component diameter. Native ring statistics are copied across scales. Label them native contrast or recompute after rendering. Negative controls are clear of the four annotated classes centrally, not necessarily of other visible spots.

## Release decision

Before the first study call, freeze the primary cohort, make the written rule match the executable rule, fix vote provenance and schedule checks, finish or explicitly drop outstanding outputs, and pass a complete simulated run with deliberate missingness. Pin the external DR6 code, replace machine-specific test paths, and archive final manifests and the narrowly targeted nonstudy pilot. No additional reader or expansion of the 176 profiles is a prerequisite for the restricted claims.

**Scope of verification.** I checked the paired-test tail calculation across discordant totals through 231, recomputed power, generated the synthetic profile distribution, tested attribution, voting, parsing, block permutation and tile containment, and exercised build_tables with synthetic records. I used stand-ins for the unavailable DR6 environment and data access. I did not run the authors’ full external test suite, access study images or keys, audit live requests or verify the pilot against raw logs. References to pilot and build outcomes come from the supplied printed reports.
