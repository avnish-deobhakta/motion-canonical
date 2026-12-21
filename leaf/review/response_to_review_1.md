# Response to independent review 1 (20 December 2026)

Numbering follows the review's sections. "Plan" is file 03; code is files 04 to 07.

## Ranked threats

1. **H1 cannot attribute direct grading errors.** Accepted. The primary claim is now a paired comparison of two workflows with no causal claim about direct grading (Plan, Questions and hypotheses). We wrote our own title. We added the experiment you proposed: after the image replies are frozen, each model's own voted findings are sent back as text in the same schema (`write_text_own_requests`, arm `text_own`). The direct-grade confusion matrix is reported beside both workflows.
2. **The comparator embeds disputed findings on one side.** Accepted as a limitation we cannot remove: no second reader is available. The plan says every result depending on beading, IRMA, new vessels or preretinal hemorrhage is agreement with one reader, and states the mechanism you described. Two bounds: a mask-only rule with matched text inputs, and the second read with reference grade and text both rebuilt (your "critical repair"). Both sets of requests are generated before the run and sent in the same queue.
3. **The primary comparison was incompletely specified.** Accepted. The text prompt, text queues, grade parser, voting and outcome states are in files 04 and 05; scoring is in file 06. All four defects you found are fixed and tested: beading present without usable quarters is unresolved; unknown gradability is never assumed gradable; hemorrhages absent with more than 20 per quarter is flagged, not repaired; the bundled check requires every field.
4. **H2 cannot separate difficulty from dependence.** Accepted. The claim is excess unanimous error relative to margins. Panel fixed as the four API models, the open-weight model as sensitivity. Whole four-leaf answer vectors are permuted within dataset and truth pattern. Misses and false alarms are reported apart, with at-risk, observed, expected and excess. p = (1 + count) / 10,001.
5. **Tile questions cannot show a particular lesion was seen.** Accepted. Tiles were rebuilt with the lesion at the exact centre; both questions ask about the central area; matched lesion-free locations in the same image; complete ladders only (2,048 crops, 256 ladders). The "seen but misnamed" categories are gone; outcomes are observed answers and a co-response table.

## Section by section

- **1, text serialisation.** Frozen: ten lines, beading as a count of quarters, IRMA as present or absent, no filenames, grades or provenance. Unique-input sensitivity analysis added (one image per distinct text). Synthetic truth table added and since enlarged from 40 to 176 profiles.
- **2, wrong answers and non-answers.** Five outcome states; full paired table; exact decomposition into wrong-number and non-answer parts; coverage; both-numeric wrong counts; bounds. All 231 images stay in the denominator.
- **3, H2 details.** As above. Rescue, majority vote with the tie rule, and the in-sample oracle label are specified in the plan. Difficulty: fixed size bins rather than cross-fitted models (declined as too heavy for this sample; labelled exploratory).
- **4, power.** We reproduced your table exactly (two cells checked to three decimals, then the full calculation). With the grade 0 and 1 tier the primary set is 231 images; detectable differences at the first Holm threshold for four tests are in the plan.
- **5, reference standard.** "Study-defined grade" and "reference against dataset agreement" adopted. Second-read tables and kappa reported; selection, interval, masking and denominators stated. Second masked reader: not available.
- **6, prompts.** Symmetric instruction adopted nearly verbatim; dataset cue removed; bundled prompt repeats both definitions. Kept: "research evaluation, not patient care", to avoid refusals. Call accounting: scheduled, logged, answered, usable, complete, with scheduled as denominator.
- **6, aggregation.** Vote on rule predicates within validated repeats; two matching valid votes; your beading example is a unit test. Rule-then-vote reported descriptively.
- **6, pilot claim.** A second pilot was run with the revised prompts, three repeats, text-only transport and both text arms (file 08). Fabricated malformed, refused, conflicting and missing replies are exercised in `tests/test_e2e.py`.
- **7, tiles.** As above. Extent is the equivalent diameter of the chosen lesion in pixels as sent. No threshold claim. Ladders use lesions that fit the smallest crop, stated as a limitation.
- **8, decisions with information available.** Expanded disclosure, including both pilots, who read them, and what changed afterward.

## Added since your review, not requested by it

- A tier of 150 grade 0 and grade 1 images from five public sources, whose findings follow from the dataset grade. It gives lesion-free images (the core set has almost none) and enlarges the primary set.
- An "expected result" paragraph and leaf attribution, written after the second pilot showed near-perfect rule-following from text.

## Not yet written (will be before registration)

- In file 06: rescue and majority-vote tables, the finer-strata expected overlap with bootstrap intervals (only the descriptive bin table exists), quarter placement, the tile co-response table and contrast threshold, and resampling intervals other than for the primary difference.
- The study-run notebook, the open-weight model test, and a small exudate-only check on SUSTech-SYSU images (pending a look at how its annotations are stored).
