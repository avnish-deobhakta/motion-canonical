# Motion Canonical round 2: code, data and results

Companion files for "Capture Motion and the Accuracy of Multimodal Large Language Models on Retinal Photographs: A Preregistered Benchmark With Consumer Applications" (TVST-26-11146). The preregistration (analysis plan, addendum, amendment, hash manifests, scoring rules and freezes) is in `/prereg` at the repository root and is not changed by this folder.

Added 2026-12-07, after unblinding and after peer review. Nothing here was re-run or rescored.

* `code/`: the library, scoring, rules, statistics and analysis modules used for the primary run and the results.
* `config/`: model configuration, the free-text ontology and the lesion classes.
* `notebooks/`: the Colab notebooks in run order, with outputs cleared.
* `data/scored_calls.csv`: the frozen scored call table, all arms (SHA-256 049e69061c6f094842ba9c4ce5c95a743b8971dc4e0a94b66e5ccf14fc40927a, committed in `/prereg/ui_scoring_freeze.json`).
* `data/per_call_all_arms.csv`: the same table with each model's parsed answer fields.
* `data/raw/`: the model call logs for the 3 API runs (see below).
* `data/aptos_native_size.csv`: native side length in pixels of the 200 APTOS control images before resizing to 1024 pixels.
* `data/synthetic_blur_levels.csv`: target and achieved anisotropy of the 75 synthetic blur images.
* `data/ui_responses_frozen.csv`: the frozen consumer application replies, if present.
* `results/`: the result tables of the API analysis (September 30, 2026) and the application substudy (October 15, 2026).
* `revision_r1/`: analyses added in response to peer review (December 6, 2026). These are post hoc: synthetic blur levels against base, the DR control by native image size and reference grade (eTable 8), and accuracy by reasoning-effort run.

Raw call logs: {"mc2_20260928T052340Z": "whole", "mc2reason_20260929T040656Z": "whole", "mc2maxreason_20260929T045331Z": "whole"}. A log published whole is the exact file whose SHA-256 was committed in `/prereg/prereg_manifest.json` before unblinding; gunzip it and compare. The logs hold each vendor's full response body, which includes vendor-encrypted reasoning state (Gemini `thoughtSignature`, Claude `signature`, OpenAI `encrypted_content`); these fields are opaque and are kept only so that the file hashes match. The logs contain no request bodies and no image data. A log published as "stripped" had image data or credentials removed from each record, so its hash differs from the committed one; the original is available to editors on request.

No images are included. EyeRounds images are copyright University of Iowa and APTOS 2019 images are under the Kaggle competition rules; both are available from their original sources. Image identifiers here are the blinded study identifiers.

Disease, not image or call, was the unit of analysis (each disease comes from one source photograph), so treat calls within a disease as clustered.
