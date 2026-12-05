# PLANT vs baseline on CodiEsp test (1 run(s), 250 notes)

R-precision x 100. Difference = PLANT - baseline. 95% intervals of the mean difference: notes = bootstrap
over test notes, resampled jointly for all runs; seeds = t interval over the runs' differences.

## note level

| Codes | Baseline | PLANT | Mean difference | 95%, notes | 95%, seeds | Spread across runs | PLANT wins |
|---|---|---|---|---|---|---|---|
| all (2947) | 20.8 | 25.5 | +4.7 | [+3.0, +6.4] | — | — | 1 of 1 |
| seen (2330) | 23.4 | 29.6 | +6.2 | [+4.0, +8.3] | — | — | 1 of 1 |
| never seen (617) | 0.2 | 0.7 | +0.5 | [+0.0, +1.1] | — | — | 1 of 1 |
| seen once (1373) | 1.6 | 1.5 | -0.0 | [-1.5, +1.7] | — | — | 0 of 1 |
| seen 2-7 (780) | 9.5 | 5.4 | -4.1 | [-6.5, -1.7] | — | — | 0 of 1 |
| seen 8+ (177) | 31.5 | 47.4 | +15.9 | [+12.3, +19.3] | — | — | 1 of 1 |

## chunk level

| Codes | Baseline | PLANT | Mean difference | 95%, notes | 95%, seeds | Spread across runs | PLANT wins |
|---|---|---|---|---|---|---|---|
| all (2947) | 22.1 | 22.0 | -0.2 | [-1.6, +1.2] | — | — | 0 of 1 |
| seen (2330) | 24.5 | 25.1 | +0.6 | [-1.0, +2.3] | — | — | 1 of 1 |
| never seen (617) | 0.2 | 0.9 | +0.8 | [+0.3, +1.4] | — | — | 1 of 1 |
| seen once (1373) | 1.6 | 1.1 | -0.5 | [-1.7, +0.8] | — | — | 0 of 1 |
| seen 2-7 (780) | 9.6 | 4.9 | -4.6 | [-6.6, -2.7] | — | — | 0 of 1 |
| seen 8+ (177) | 32.8 | 40.4 | +7.6 | [+4.9, +10.3] | — | — | 1 of 1 |

## Per run (all codes, note level)

| Run | Baseline | PLANT | Difference [95%, notes] | MAP baseline | MAP PLANT |
|---|---|---|---|---|---|
| tmp_codiesp_s1 | 20.8 | 25.5 | +4.7 [+3.0, +6.4] | 17.2 | 23.9 |
