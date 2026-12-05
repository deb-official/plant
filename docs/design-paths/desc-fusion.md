# Description-match fusion (`fuse_desc.py`)

## Idea

The MIG prior fed descriptions through Stage 4 and cost PLANT about 3 points ([mig-prior.md](mig-prior.md)). The
fusion adds the same kind of information after training instead, on CPU, with nothing retrained. A code's description
score in a case is the sum of idf(t) over the content tokens t of its English description that occur in the case (a
code without a description uses the tokens that at least half of its descendants' descriptions share). The fused
score is s = z + w_b x D + o_b: z is the model's note-level logit standardised per seed with dev statistics, D the
description score over its dev standard deviation, and b the code's band by training notes (never seen, 1-7, 8+;
o_8+ = 0). The five settings (three weights, two offsets) are chosen on dev to maximise all-codes R-precision. The
baseline gets the same procedure with its own settings.

## Code and command

`scripts/fuse_desc.py` (its docstring has the full method). From `scripts/`:

```bash
python3 fuse_desc.py --seeds_run <the seven-seed run> --codes_dir <dir with codiesp-D_codes.tsv, codiesp-P_codes.tsv> \
    --out <OUT> [--dev_only]
```

`--dev_only` chooses the settings and reports dev only, reading no test file. The script reads the run store's layout
of the seven-seed run: `<seeds_run>/data/codiesp_icd10_full.csv` and `<seeds_run>/<box>/box/plant/tmp_codiesp_s<seed>/CODIESP`,
with the box of each seed in its `BOX` table. For seeds run with `run_codiesp_seeds.sh`, arrange the directories that
way or edit `root` and `BOX`. It writes `fuse_desc.json`, `fuse_desc.md` and `runs/fused_s<seed>/` (fused note-level
scores laid out as runs for `eval_codiesp_rq6.py`).

## Rule fixed before any test number (store README DESC-FUSION-2026-11-26)

The method and the dev selection above; the groups and statistics of `eval_codiesp_rq6.py`. The fusion helps if, on
test, PLANT + description minus PLANT has its bootstrap interval above zero on codes seen 1-7 and on never-seen codes,
and not below zero on all codes. A first selection rule (each weight by its own band, then the offsets) was dropped
after a dev-only check, before any test number: for PLANT it chose w_never = 10, and all-codes dev R-precision fell
from 24.1 to 8.5.

## Status

**Not adopted.** It met its criterion on test. RQ6 was not rerun with the fused scores; it was rerun with PLANT-D, one
fixed rule instead of five settings tuned on dev ([plant-d.md](plant-d.md)).

## Results

Settings chosen on dev (the same from both starts of the search): PLANT w = (1.0, 0.7, 1.0) for (never seen, 1-7,
8+), offsets (-0.5, -1.25, 0); baseline w = (0.05, 0.05, 0.1), offsets 0. Dev, 7 seeds (optimistic, chosen there):
PLANT 24.1 to 31.4, baseline 21.2 to 25.7.

**Test**, CodiEsp, Mistral-7B, 7 seeds, 250 cases, note-level R-precision x 100 (store README DESC-FUSION-2026-11-26):

| Codes | baseline | PLANT | baseline + description | PLANT + description | description alone |
|---|---|---|---|---|---|
| never seen (617) | 0.6 | 1.3 | 12.7 | 18.6 | 21.2 |
| seen 1-7 (2,153) | 9.1 | 4.3 | 13.9 | 11.4 | 10.7 |
| seen 8+ (177) | 34.8 | 48.5 | 38.3 | 50.5 | 22.9 |
| all (2,947) | 23.0 | 27.2 | 26.8 | 33.1 | 12.2 |

PLANT + description minus each other system, mean [95% bootstrap over cases], seeds ahead:

| Codes | minus PLANT | minus baseline | minus baseline + description |
|---|---|---|---|
| never seen | +17.3 [+14.5, +20.1], 7/7 | +18.0 [+15.3, +20.8], 7/7 | +5.9 [+4.4, +7.5], 5/7 |
| seen 1-7 | +7.1 [+6.1, +8.2], 7/7 | +2.3 [+1.0, +3.8], 6/7 | -2.5 [-3.6, -1.4], 2/7 |
| seen 8+ | +2.0 [+0.5, +3.5], 6/7 | +15.8 [+13.2, +18.4], 7/7 | +12.3 [+10.3, +14.4], 7/7 |
| all | +5.9 [+4.9, +6.9], 7/7 | +10.1 [+8.6, +11.7], 7/7 | +6.3 [+5.2, +7.4], 7/7 |
| seen 2-7 | +8.1 [+6.7, +9.6], 7/7 | +3.0 [+1.0, +4.9], 7/7 | -3.6 [-5.1, -2.1], 1/7 |

MAP, all codes: PLANT 24.8 to 31.6; baseline 19.1 to 23.7.

## Caveats

- Post hoc and tuned on dev (five settings); PLANT-D's single fixed rule is the cleaner form.
- On never-seen codes and codes seen once, the description score alone ranks better than the fusion (21.2 against
  18.6; 10.9 against 7.5): PLANT's own scores add nothing there.
- Against the baseline given the same treatment, PLANT + description is behind on codes seen 2-7 (-3.6).
