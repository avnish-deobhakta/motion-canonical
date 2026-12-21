# Leaf study | Independent preregistration review 1

20 December 2026 · Draft 0.1.0 · **Major revision before registration or study calls**

## Ranked threats to publication

1. **H1 cannot attribute direct grading errors.** Neither error indicator uses the direct grade. Even perfect direct grading on all 81 images would leave H1 unchanged. Change the claim or add an experiment linking the stages.
2. **The comparator embeds disputed findings in only one side of the measurement problem.** The text arm is given the very annotations that define correctness. The image arm must reproduce them. A fallible reader can manufacture the predicted difference. Resolve the reference and narrow the clinical interpretation.
3. **The primary comparison is incompletely specified.** The packet omits the actual text prompt, text queue, grade parser and repeat aggregation. Unknown gradability can silently become gradable. The reported pilot cannot establish full readiness.
4. **H2 cannot distinguish common case difficulty from residual model dependence.** Fatal to a claim of model-specific convergence beyond difficulty. A narrower claim about observed overlap survives.
5. **The tile questions cannot establish that a particular lesion was seen or misnamed.** Fatal to those categories. Correct the measurement before purchasing the calls.

These are ranked by impact on the proposed claims. The sample size limits precision but does not by itself invalidate a paired workflow comparison.

## 1. Replace the primary claim

Suggested registration language

> On the fixed set of 81 IDRiD photographs, for each prespecified model we compare the probability of failing to return the reference-rule grade under two workflows. The first elicits isolated image findings and applies a deterministic rule. The second supplies reference findings and the same rule in text and asks the model to compute the grade. The estimand is the first failure rate minus the second. A positive difference favors the supplied-findings workflow. We make no causal attribution of direct grading errors.

Use the title *Grading diabetic retinopathy from photographs and supplied findings: a paired evaluation of multimodal models*. Show the direct-grade confusion matrix against the reference alongside both workflow results. Cross-tabulate direct correct/wrong/nonreturn by the paired outcomes. Label these associations.

**Why the contrast is asymmetric.** Nine separate image calls per repeat create opportunities for missing fields, inconsistent findings and vetoes. The text arm gets clean inputs, the answer-generating algorithm and potentially an easier output schema. It may succeed by using a common grade. Conversely, the image arm gets flawless downstream computation, and grade hierarchy can mask multiple false findings. With true NV detected, every lower-grade mistake can disappear. A wrong text answer can reflect parsing, refusal or instruction following. These biases need not cancel.

**Best additional experiment.** After freezing image responses, give each model its own aggregated findings as text in precisely the reference-text schema, without revealing provenance or grade. Cross findings source (reference, model) with grader (rule, model). On model findings, compare model output with the rule on those same findings to measure rule execution under realistic inputs. Also compare both outputs with the reference to count errors introduced and corrected. Define unknown handling identically. This costs 1,215 additional calls at three repeats for five models on all 81 cases. If omitted, retain the narrow claim. Even this experiment does not recover a direct model's internal reasoning.

Freeze text serialization, including whether VB is a count or a derived threshold, and remove filenames, grades and source identifiers. Count unique serialized inputs and give a unique-pattern sensitivity analysis. A dominant-pattern or constant-grade baseline matters here. Repeated identical text is weak evidence for general rule competence. Add a small balanced synthetic truth table covering precedence and boundaries as a separate diagnostic.

## 2. Separate wrong answers from nonanswers

Keep all 81 in the primary denominator if the endpoint is workflow failure. For each arm classify correct numeric, wrong numeric, explicit unresolved, ungradable, and technical failure or invalid output. Retain separate subcodes for a repeat tie and a valid leaf abstention. Display the full paired table. The failure difference decomposes exactly into the wrong-numeric difference and the nonnumeric difference, each divided by 81. If the latter drives the result, state that in the abstract.

The text arm returns a grade directly. There is no specified text-side rule abstention. Even equal nominal penalties impose different burdens. Report grade coverage, wrong grades among jointly numeric pairs with their denominator, and whether the reference lies in an unresolved feasible set, with set size. Joint coverage selects easier cases and cannot replace the primary analysis. Bound the difference under hypothetical forced decisions by assigning all unresolved image cases correct and unresolved text cases wrong, then reversing. Define which nonreturns enter these bounds.

For leaf sensitivity and specificity show correct calls divided by all truth-positive or all truth-negative cases, plus conditional estimates among definite answers and coverage by truth. Under H2 keep invalid responses distinct from biological disagreements. Missing data can otherwise count as shared failure while an explicit abstention cannot.

## 3. H2 tests exchangeability within broad strata

Suppose half a stratum is easy with error probability zero and half hard with independent conditional error probability 0.6 for each of five models. Expected unanimous error is 0.5 × 0.6⁵ = 3.888%. Permuting at the marginal rate gives 0.3⁵ = 0.243%. That is a **16-fold excess with conditional independence**. Difficulty is part of real-world overlap. It only becomes a confound when the paper attributes the overlap to a shared model mechanism.

- Keep the simple statistic as an operational measure. Call it excess unanimous error relative to dataset, lesion and truth margins. Distinguish unanimous misses on positives from unanimous false alarms on negatives. Report the number at risk, observed count, null expectation and excess count for each. The expectation is the sum over strata of stratum size times the product of model error fractions. Check for structural zeros, especially absent classes. Suppress undefined ratios and phi.
- Choose one confirmatory panel now. I favor the four API vendors, with the fifth as sensitivity. Adding a model can only shrink the raw intersection. If testing both, adjust or use a fixed hierarchy. Specify whether H2 is a separate family or follows a prespecified H1 gate. For the upper tail use (1 + permutations at least as extreme) / 10,001 with a recorded seed.
- Independently permuting leaves also breaks within-image co-failure. For a pooled test, permute whole four-leaf response vectors independently by model within dataset and four-bit truth pattern where exchangeable. Report movable strata and recalculate the expected count under that null. If sparse, use separate leaf tests with multiplicity control or report descriptive overlap with paired image resampling. The block test alone still leaves difficulty.
- Prespecify a secondary difficulty analysis using truth-positive lesion area and largest component after resizing, contrast, quality and competing lesions. For negatives use quality and mimics, since target area is zero. Use a small number of externally fixed bins or parsimonious cross-fitted error models with image-level folds. Report observed overlap minus summed products of predicted risks with image resampling and refitting. Treat residual overlap as exploratory. Avoid defining difficulty from these five models' errors.
- For abstentions use a full response-state permutation and separately report unanimous definite error and unanimous failure to obtain a correct answer. Define rescue as correct given index-model wrong, with denominator. Specify ties, minimum votes and how the best individual is selected. Label the in-sample winner an oracle comparison.

## 4. Exact paired power with 81 independent images

Let q be the probability that exactly one workflow fails and Δ the image-minus-text failure probability difference. The number of discordant pairs M follows Binomial(81,q). Conditional on M, image-only failures follow Binomial(M,(1+Δ/q)/2). I summed both exact two-sided rejection tails over M using twice the smaller null tail, capped at one. These are design scenarios, without study responses.

| q | Power at +10 points | At +15 | At +20 | 80% detectable gap | 80% gap at nominal .05 |
|---|---:|---:|---:|---:|---:|
| 0.10 | 56.9% | impossible | impossible | unattainable | 9.8 points |
| 0.15 | 29.9% | 93.3% | impossible | 14.0 points | 12.1 points |
| 0.20 | 20.3% | 64.8% | 99.5% | 16.6 points | 14.1 points |
| 0.30 | 12.5% | 39.1% | 75.6% | 20.7 points | 17.5 points |
| 0.40 | 9.1% | 27.3% | 56.8% | 24.0 points | 20.3 points |
| 0.50 | 7.3% | 21.0% | 44.5% | 26.9 points | 22.5 points |

All but the last column use .01, the first Holm threshold for five tests. This is conservative per-model power. Exact Holm family power requires a joint model across vendors. At .01 even seven discordances all in one direction fail (p = .015625), while eight pass (p = .0078125). Only large effects are reliably detectable. Neither repeats nor vendors multiply the sample size.

Define success for individual models versus all five. Report signed discordant counts, paired risk differences and paired score intervals alongside adjusted p-values. Require positive direction for support. A null result provides no equivalence evidence. Specify the population to which inference extends, check for paired eyes or duplicate patients, and cluster if possible. For pooled descriptive intervals preserve the sampling design by resampling within IDRiD and DDR grade strata. For a purely fixed benchmark distinguish empirical counts from uncertainty under hypothetical case resampling.

## 5. Reference standard and clinical interpretation

The statement that reader-derived findings will not support model-error claims conflicts with H1. NV and preretinal/vitreous hemorrhage can override every mask finding. IRMA and VB can determine grade 3. If a reader incorrectly marks IRMA and the image model correctly calls it absent, the text model can earn credit for reproducing the error.

- Obtain a second masked retina specialist read of all 81 at the same 1024 resolution before viewing study responses. Independently record definite VB by quarter, prominent IRMA, NV, preretinal/vitreous hemorrhage and uncertainty. Prespecify blinded adjudication and retain both raw reads. If keeping the original definition, distinguish any IRMA from prominent IRMA prospectively. Existing binary answers cannot establish prominence retrospectively.
- The [AAO international severity table](https://www.aao.org/asset.axd?id=b465da67-9d41-4061-8d65-328b54310f03) specifies definite VB and prominent IRMA. The draft also substitutes photograph quarters, connected masks and a single field. Call the target a study-defined grade. Rename the “ceiling” reference–dataset agreement. A model could exceed 40/59 against the dataset. Show the 5 × 5 matrix and characterize the 22 unmatched images.
- The 38 rereads change resolution and reader occasion simultaneously. For IRMA the implied table is 4 both positive, 3 first only, 3 second only and 28 both negative. Agreement is 84.2% but positive agreement is 57.1%, κ ≈ 0.475. Report the same table for VB at the actual two-quarter threshold. Six grade changes out of 38 matter. Specify subset selection, interval, masking and denominator for 20/38 versus 19/38, particularly whether all 38 had dataset matches.
- **Critical repair to sensitivity (a).** Recompute both the reference grade and the text supplied to the model for each changed vector. Reusing the original text response against the alternate key penalizes faithful execution. Compare both versions on the same 38. Freeze and interleave both prompt sets. If another reader is unavailable, restrict interpretation to agreement with A.D., report a paired mask-only subrule with matching text inputs and quantify grade sensitivity to disputed leaves. A missing high-grade sign is not a negative finding.

## 6. Prompt and code audit

### Wording and measurement

Naming a lesion, listing positive prototypes first and requesting locations may encourage positive responses. “Do not guess” and “cannot assess” may favor abstention for small findings. Direction and magnitude are empirical. There is no explicit grade instruction in the available isolated prompts. A permissive IRMA definition could increase grade 3 while failure to recognize severe findings could lower it. The actual direct and text prompts cannot be evaluated from these files.

Use a symmetric instruction such as “Assess only the specified finding. Use absent when the relevant field is assessable and the finding is not visible. Use cannot_assess when image quality or field prevents a decision. For present, list every involved photograph quarter. If location is uncertain, report that separately.” Specify that a finding need not be present. Remove public-dataset cues unless retained for a documented replication. Match definitions across readers and models. The bundled prompt omits the gradability definition and gives the hemorrhage threshold largely through a key name. Copy both isolated definitions verbatim. Preserve the original DR6 prompt separately if replication requires it.

### Executed checks and concrete repairs

I ran the supplied rule and compared it to an independent lookup generated by expanding every feasible binary state to its partial observations. I tested parser examples with the absent runner libraries stubbed only for import. I did not run vendor calls or inspect images, keys, reading sheets or pilot logs.

| Test | Observed behavior | Required decision |
|---|---|---|
| All 3⁹ partial states with known gradability | All 17,496 feasible states matched the independent grade sets and outputs | Keep the core precedence logic. Publish the test and state its domain. |
| HE absent and HE-4Q present, other fields arbitrary | 2,187 impossible states. Direct rule gives empty possible set. Input adapter silently overwrites HE-4Q to absent. | Flag inconsistency before aggregation. Prespecify invalidation or explicit repair and retain counts. |
| All negative, gradability missing or cannot_assess | Numeric 0. The pilot also defaults missing gradability to present. | Propagate unknown gradability to unresolved, retaining possible ungradable and conditional numeric outcomes. Explicit no remains ungradable. |
| VB present with empty quarter list | VB ≥2 becomes absent | Treat location as unresolved. Validate distinct quarter names and answer consistency. |
| Isolated HE present without quarters or count | Valid under pilot check | Validate presence, localization and threshold separately. |
| Bundle of eight bare present strings | Passes the eight-answer check without gradability, quarters or count | Enforce schema and show field-level completeness by prompt and vendor. |

Relevant functions are rule_grade and rule_inputs in file 03, and leaf_answer, bundled_answers and e2e_report in file 04. The pilot checks logged calls, without reconciling expected IDs. Compare scheduled, attempted, terminal, schema-valid and scorable counts. The 98% criterion needs a denominator and a response to missingness by arm. Check model locking across queues and restarts.

**Freeze aggregation.** Derive VB ≥2 and HE-4Q within each validated repeat, then vote on the rule predicates. For example VB in UL+UR, UL+LL and UR+LR is positive in all three repeats, yet only UL wins a quarter-wise majority. Define localization voting separately. Require two matching valid votes, otherwise unresolved with a reason. Check contradictions after voting. Specify how one invalid repeat interacts with two valid replies, and compare vote-before-rule with rule-before-vote descriptively.

**Pilot claim.** The supplied queues cover image and tile calls only. The tile pilot uses crops from at most three source images. The direct prompt is an external import. The text-only implementation and full scoring path are absent. Replace “all prompts” with the verified scope. Test text-only transport, no image attachment, repeated voting, refusal, conflicting fields, malformed JSON, ties, grade zero and vendor failures on nonstudy fixtures. Freeze exact Qwen revision and image preprocessing. Under the supplied loops the planned per-model totals are 5,841 image, 4,558 tile and 243 proposed text calls. Distinguish direct and bundled calls on DDR from analyses limited to IDRiD.

## 7. Tile outcomes and additional publication risks

A dark dot elsewhere in a crop can satisfy the appearance question while the selected MA is invisible. A true MA and a visible hemorrhage can generate the same response. A correct negative answer to a yes/no label question supplies no alternative name. Mask-to-ring contrast at one location cannot establish the truth of an existential whole-crop question.

- Either designate the same target region in both calls with matched negative regions and score localization, or report the full appearance-by-label table as crop-level co-responses. Include appearance negative/label positive and abstentions. Use “misnamed” only with an actual competing label at the same location.
- A complete ladder of four positive and four matched negative crops per target would have a multiple of eight entries. **2,279 cannot be complete.** Audit missing controls by size, lesion and burden, state exclusion rules and show complete-ladder sensitivity. Check whether negative crops contain other dark or bright lesions. Document nesting, clipping, padding and downsampling.
- Crop size changes context and apparent size together. Define extent before analysis, for example equivalent diameter of the resized mask. Record contrast, interpolation and model preprocessing where known. Use paired positive and negative performance by scale, model and lesion, with parent-image resampling. Account for repeated targets within images. A whole-image positive may reflect a different lesion.
- Replace “missed near chance below 4–6 pixels” with an exploratory curve unless a threshold, endpoint, equivalence margin and minimum support are frozen. Sensitivity alone has no 50% chance baseline. Use balanced accuracy with declared abstention treatment or paired discrimination, and report uncertainty. One open model supports a model-specific comparison only.

## 8. Decisions made with information already available

**Already disclosed** are the primary target choice after observing 40/59 agreement, linkage thresholds after inspecting scores, prior key access and a nonstudy pilot. Retain those disclosures. Nothing in the packet establishes undisclosed selection on study-model outcomes.

**Clarify before signing** which decisions preceded inspection of reference frequencies, grade discrepancies and pilot outputs. The pilot reporter can display vendor accuracy, abstention, localization, own and direct grades, and tile responses by truth. Report what was actually viewed, by whom, and whether it influenced H1 direction, isolated versus bundled priority, scale cutoffs, model selection or scoring. Distinguish a report's capabilities from evidence it was read. Date the selection of 38 rereads, the DDR quota and seed, component-count conventions, treatment of any IRMA, and inclusion of the open model. Disclose whether prior DR6 responses on the ten overlapping images were available to designers and whether earlier model exposure is meant by “no study image” in this study.

**Freeze before calls.** Commit complete prompts, patient or duplicate handling, key-to-text generator, model versions, parser, vote logic, analysis code, synthetic unit tests, contrast threshold, hypotheses and amendments. The text arm necessarily accesses reference leaves, so separately generate and hash those requests and restrict access to linked responses. Do not describe the analyst as blinded to keys already viewed. Record access to responses as well as keys. A commitment made after response inspection but before a formal key join does not preserve prospective scoring decisions.

**Minimum defensible revision under a fixed budget.** Narrow H1 to workflow failure, repair the reference-text pairing, validate the complete scorer, report H2 as case overlap, and replace the tile mental-state categories with observed responses. If funds require a choice, prioritize independent reads and matched text calls over the appearance ladder.
