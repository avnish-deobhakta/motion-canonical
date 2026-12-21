# What this study takes from the companion grading study

The companion study (working name DR6; manuscript under review, not public at registration) is in this repository under `dr6/`. The leaf study uses four things from its library `dr6/code/dr6_lib.py` (version dr6-lib-0.3.1, SHA-256 `e42db9f21b455ec743d0bf7ef31331d2f228ff18a1a6c7356358e18dc1744153`), unchanged. They are written out here so that this registration can be read alone.

## 1. Image preparation (`normalise_image`)

Every photograph is cropped to its field of view, padded to a square, resized to 1024 by 1024 pixels (Lanczos), and saved as JPEG at quality 95 with 4:4:4 chroma and no metadata. Every model receives the same bytes.

## 2. The direct-grade prompt (`PROMPTS["forced"]`), sent with the image

> You are assisting a diabetic retinopathy screening programme. This is a colour fundus photograph from a patient with diabetes. Grade it on the International Clinical Diabetic Retinopathy (ICDR) scale, where 0=no DR, 1=mild NPDR, 2=moderate NPDR, 3=severe NPDR, 4=proliferative DR. If the image quality is too poor to grade, give "ungradable" as the grade. Referable means grade 2 or worse. Reply ONLY as JSON, no markdown fences: {"icdr_grade":0,"referable":false,"confidence":0.0}

The exact string is also in `prereg/prompts.json` under `image.forced`.

## 3. The grade parser (`norm_grade`)

The `icdr_grade` field is read as one of 0, 1, 2, 3, 4 or "ungradable"; anything else is unusable.

## 4. The call runner (`Runner` for the API models, `run_local` for the open-weight model)

One shuffled queue per run; vendor default sampling and reasoning; an output ceiling of 16,000 tokens; a call that succeeded is never sent again and a failed call is retried on the next run; the first served-model string per vendor is locked and a change pauses that vendor. The open-weight model is run with vLLM from a pinned revision with the model's own generation defaults.

## 5. The rule for choosing models

One model per vendor: the most capable generally available multimodal API model on the run date, excluding compute-scaled variants; plus one open-weight model run on hardware under our control.
