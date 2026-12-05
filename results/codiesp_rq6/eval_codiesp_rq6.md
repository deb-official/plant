# PLANT against a training-free LLM on CodiEsp (RQ6), 250 test cases

Note-level R-precision x 100. PLANT and the baseline: mean over seeds. Training-free: the regime chosen on dev.
Difference = PLANT - other. 95%, cases: bootstrap over test cases, seeds held fixed. p: two-sided paired
permutation test over test cases, Holm-adjusted over the 8 cells of its family.

## Primary: PLANT minus the training-free pipeline

| LLM | Codes | Other | PLANT | Difference | 95%, cases | p (Holm) | PLANT ahead in seeds | 95%, seeds | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| mistral7b | never seen (617 codes, 219 cases) | 28.9 | 1.3 | -27.6 | [-31.9, -23.6] | 0.0004 | 0 of 7 | [-28.1, -27.2] | training-free ahead |
| mistral7b | seen 1-7 (2153 codes, 243 cases) | 23.6 | 4.3 | -19.4 | [-22.2, -16.5] | 0.0004 | 0 of 7 | [-20.2, -18.5] | training-free ahead |
| mistral7b | seen 8+ (177 codes, 247 cases) | 37.2 | 48.5 | +11.3 | [+7.5, +15.1] | 0.0004 | 7 of 7 | [+9.4, +13.2] | PLANT ahead |
| mistral7b | all (2947 codes, 250 cases) | 28.8 | 27.2 | -1.6 | [-4.0, +0.6] | 0.3089 | 0 of 7 | [-2.7, -0.6] | not distinguishable |
| llama8b | never seen (617 codes, 219 cases) | 27.4 | 1.5 | -25.8 | [-30.2, -21.9] | 0.0004 | 0 of 5 | [-27.3, -24.4] | training-free ahead |
| llama8b | seen 1-7 (2153 codes, 243 cases) | 26.3 | 4.9 | -21.4 | [-24.4, -18.4] | 0.0004 | 0 of 5 | [-22.5, -20.3] | training-free ahead |
| llama8b | seen 8+ (177 codes, 247 cases) | 44.8 | 43.2 | -1.6 | [-5.4, +1.9] | 0.3971 | 2 of 5 | [-9.5, +6.4] | not distinguishable |
| llama8b | all (2947 codes, 250 cases) | 33.2 | 25.6 | -7.6 | [-10.1, -5.3] | 0.0004 | 0 of 5 | [-11.6, -3.7] | training-free ahead |

## Secondary: PLANT minus the baseline (seeds paired)

| LLM | Codes | Other | PLANT | Difference | 95%, cases | p (Holm) | PLANT ahead in seeds | 95%, seeds | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| mistral7b | never seen (617 codes, 219 cases) | 0.6 | 1.3 | +0.7 | [+0.2, +1.2] | 0.0068 | 6 of 7 | [+0.1, +1.3] | PLANT ahead |
| mistral7b | seen 1-7 (2153 codes, 243 cases) | 9.1 | 4.3 | -4.8 | [-6.0, -3.7] | 0.0004 | 0 of 7 | [-6.4, -3.2] | baseline ahead |
| mistral7b | seen 8+ (177 codes, 247 cases) | 34.8 | 48.5 | +13.7 | [+11.6, +16.0] | 0.0004 | 7 of 7 | [+11.2, +16.2] | PLANT ahead |
| mistral7b | all (2947 codes, 250 cases) | 23.0 | 27.2 | +4.2 | [+3.0, +5.3] | 0.0004 | 7 of 7 | [+2.8, +5.5] | PLANT ahead |
| llama8b | never seen (617 codes, 219 cases) | 0.6 | 1.5 | +1.0 | [+0.4, +1.5] | 0.0005 | 4 of 5 | [-0.3, +2.3] | PLANT ahead |
| llama8b | seen 1-7 (2153 codes, 243 cases) | 1.4 | 4.9 | +3.5 | [+2.7, +4.3] | 0.0004 | 5 of 5 | [+2.4, +4.7] | PLANT ahead |
| llama8b | seen 8+ (177 codes, 247 cases) | 19.1 | 43.2 | +24.1 | [+21.3, +26.8] | 0.0004 | 5 of 5 | [+16.2, +31.9] | PLANT ahead |
| llama8b | all (2947 codes, 250 cases) | 13.9 | 25.6 | +11.7 | [+10.5, +12.8] | 0.0004 | 5 of 5 | [+8.1, +15.2] | PLANT ahead |

## All systems (note-level R-precision / MAP)

| LLM | System | never seen | seen 1-7 | seen 8+ | all | seen once | seen 2-7 |
|---|---|---|---|---|---|---|---|
| mistral7b | baseline | 0.6 / 1.6 | 9.1 / 9.1 | 34.8 / 39.1 | 23.0 / 19.1 | 1.6 / 3.0 | 10.8 / 12.6 |
| mistral7b | plant | 1.3 / 2.5 | 4.3 / 4.5 | 48.5 / 55.2 | 27.2 / 24.8 | 1.0 / 2.2 | 5.7 / 6.8 |
| mistral7b | TF-0 | 29.5 / 35.3 | 23.4 / 24.6 | 36.5 / 39.9 | 28.3 / 25.6 | 19.5 / 25.5 | 27.4 / 31.1 |
| mistral7b | TF-2 (chosen on dev) | 28.9 / 34.2 | 23.6 / 25.2 | 37.2 / 41.7 | 28.8 / 26.7 | 20.4 / 25.1 | 27.9 / 31.4 |
| llama8b | baseline | 0.6 / 1.5 | 1.4 / 2.0 | 19.1 / 20.6 | 13.9 / 10.0 | 0.2 / 0.6 | 1.6 / 2.6 |
| llama8b | plant | 1.5 / 2.5 | 4.9 / 5.0 | 43.2 / 49.1 | 25.6 / 22.9 | 0.8 / 1.8 | 5.7 / 7.0 |
| llama8b | TF-0 (chosen on dev) | 27.4 / 34.1 | 26.3 / 27.6 | 44.8 / 48.9 | 33.2 / 31.0 | 18.6 / 25.5 | 31.1 / 35.1 |
| llama8b | TF-2 | 28.4 / 34.9 | 26.2 / 28.0 | 43.0 / 46.4 | 32.4 / 30.2 | 22.1 / 26.4 | 31.8 / 35.6 |
| no model | training-frequency prior | 0.5 / 1.4 | 1.1 / 1.6 | 18.8 / 20.2 | 13.7 / 10.0 | 0.0 / 0.4 | 1.2 / 2.1 |

## The paper's P@k (P@1 never seen, P@5 1-7, P@8 8+, P@15 all; over all test cases)

| LLM | System | never seen | seen 1-7 | seen 8+ | all |
|---|---|---|---|---|---|
| mistral7b | baseline | 0.6 | 9.1 | 29.6 | 21.8 |
| mistral7b | plant | 1.3 | 4.1 | 40.3 | 26.4 |
| mistral7b | TF-0 | 39.6 | 24.3 | 32.4 | 27.6 |
| mistral7b | TF-2 | 38.0 | 23.8 | 33.0 | 28.2 |
| llama8b | baseline | 0.6 | 1.2 | 17.8 | 14.4 |
| llama8b | plant | 1.2 | 5.0 | 36.8 | 24.7 |
| llama8b | TF-0 | 37.2 | 26.1 | 38.0 | 31.9 |
| llama8b | TF-2 | 39.2 | 26.6 | 36.0 | 31.0 |
| no model | training-frequency prior | 0.4 | 1.2 | 17.8 | 14.2 |

## Training-free runs

| LLM | Regime | Dev R-precision, all codes | Phrases per case (test) | Test cases without phrases | Cut at max tokens (test) |
|---|---|---|---|---|---|
| mistral7b | TF-0 | 28.7 | 18.9 | 0 | 6 |
| mistral7b | TF-2 (chosen) | 29.1 | 19.7 | 0 | 2 |
| llama8b | TF-0 (chosen) | 34.5 | 32.0 | 0 | 19 |
| llama8b | TF-2 | 33.0 | 23.3 | 0 | 5 |

## Echo check, mistral7b: share of test cases whose phrases include each example phrase

| Example phrase | TF-0 | TF-2 |
|---|---|---|
| Chest pain | 0.0% | 0.0% |
| ST-elevation myocardial infarction | 0.0% | 0.0% |
| Cardiac catheterization | 0.0% | 0.0% |
| Coronary stent placement | 0.0% | 0.0% |
| Acute kidney injury | 0.0% | 0.0% |
| Type 2 diabetes mellitus | 2.4% | 2.4% |
| Hypertension | 11.2% | 11.6% |
| example 1: 4 or more of its 7 phrases | 0.0% | 0.0% |
| Altered mental status | 0.0% | 0.0% |
| Urinary tract infection | 0.0% | 0.4% |
| Sepsis | 2.4% | 2.4% |
| Insertion of central venous catheter | 0.0% | 0.0% |
| Atrial fibrillation | 0.0% | 0.4% |
| Chronic kidney disease | 0.0% | 0.0% |
| example 2: 4 or more of its 6 phrases | 0.0% | 0.0% |

## Echo check, llama8b: share of test cases whose phrases include each example phrase

| Example phrase | TF-0 | TF-2 |
|---|---|---|
| Chest pain | 0.4% | 0.8% |
| ST-elevation myocardial infarction | 0.0% | 0.4% |
| Cardiac catheterization | 0.0% | 1.2% |
| Coronary stent placement | 0.0% | 2.0% |
| Acute kidney injury | 0.0% | 4.0% |
| Type 2 diabetes mellitus | 2.8% | 7.6% |
| Hypertension | 15.2% | 16.8% |
| example 1: 4 or more of its 7 phrases | 0.0% | 1.6% |
| Altered mental status | 0.0% | 0.8% |
| Urinary tract infection | 1.6% | 2.4% |
| Sepsis | 3.2% | 3.6% |
| Insertion of central venous catheter | 0.0% | 5.6% |
| Atrial fibrillation | 0.8% | 1.2% |
| Chronic kidney disease | 0.0% | 1.6% |
| example 2: 4 or more of its 6 phrases | 0.0% | 0.8% |
