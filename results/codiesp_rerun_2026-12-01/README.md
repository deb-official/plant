# CodiEsp, seed 1, rerun from this repository (2026-12-01)

A fresh run of `scripts/run_codiesp.sh` (Mistral-7B-Instruct-v0.3, `PLANT_SEED=1`, every default) from the code of
this repository before its 1.0 release, scored with `scripts/eval_codiesp.py`. The dataset was rebuilt from Zenodo by
`scripts/create_codiesp.py` and matched the published CSV MD5 (`f63760483d3c3d1a295204d3997c7774`).

| | Stored seed 1 (2026-11-22) | This rerun |
|---|---|---|
| GPU | 1× H100 80GB | 1× H200 |
| Python, transformers, peft | 3.10, 4.49.0, 0.21.2 | 3.12, 4.51.3, 0.21.3 (`requirements/constraints.txt`) |
| Baseline, note-level R-precision (all codes) | 21.6 | 20.8 |
| PLANT, note-level R-precision (all codes) | 26.0 | 25.5 |
| PLANT − baseline [95%, test notes] | +4.4 [+2.7, +6.1] | **+4.7 [+3.0, +6.4]** |
| MAP, baseline / PLANT | 18.5 / 23.8 | 17.2 / 23.9 |
| Wall clock, five stages | 84 min | 90 min |

By code group, PLANT − baseline: seen 8+ times +15.9 (seven stored seeds: +13.7), seen 2-7 times −4.1 (−5.1), seen once
−0.0 (−0.6), never seen +0.5 (+0.7); chunk level, all codes, −0.2 (−0.0). The rerun sits within the spread of the
seven stored seeds (PLANT − baseline +1.7 to +6.4). Full tables: `eval_codiesp.md` and `eval_codiesp.json`.
