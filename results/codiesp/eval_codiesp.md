# PLANT vs baseline on CodiEsp test (7 run(s), 250 notes)

R-precision x 100. Difference = PLANT - baseline. 95% intervals of the mean difference: notes = bootstrap
over test notes, resampled jointly for all runs; seeds = t interval over the runs' differences.

## note level

| Codes | Baseline | PLANT | Mean difference | 95%, notes | 95%, seeds | Spread across runs | PLANT wins |
|---|---|---|---|---|---|---|---|
| all (2947) | 23.0 | 27.2 | +4.2 | [+3.0, +5.3] | [+2.8, +5.5] | sd 1.5, 1.7 to 6.4 | 7 of 7 |
| seen (2330) | 26.0 | 31.7 | +5.7 | [+4.2, +7.2] | [+3.9, +7.5] | sd 1.9, 2.9 to 8.4 | 7 of 7 |
| never seen (617) | 0.6 | 1.3 | +0.7 | [+0.2, +1.2] | [+0.1, +1.3] | sd 0.6, -0.0 to 1.5 | 6 of 7 |
| seen once (1373) | 1.6 | 1.0 | -0.6 | [-1.4, +0.1] | [-1.8, +0.6] | sd 1.3, -3.1 to 1.0 | 3 of 7 |
| seen 2-7 (780) | 10.8 | 5.7 | -5.1 | [-6.6, -3.7] | [-7.0, -3.3] | sd 2.0, -8.2 to -3.2 | 0 of 7 |
| seen 8+ (177) | 34.8 | 48.5 | +13.7 | [+11.6, +16.0] | [+11.2, +16.2] | sd 2.7, 10.0 to 17.8 | 7 of 7 |

## chunk level

| Codes | Baseline | PLANT | Mean difference | 95%, notes | 95%, seeds | Spread across runs | PLANT wins |
|---|---|---|---|---|---|---|---|
| all (2947) | 22.9 | 22.8 | -0.0 | [-1.0, +0.9] | [-1.0, +0.9] | sd 1.0, -1.6 to 1.2 | 4 of 7 |
| seen (2330) | 25.7 | 26.3 | +0.6 | [-0.5, +1.8] | [-0.8, +2.1] | sd 1.6, -1.8 to 2.2 | 5 of 7 |
| never seen (617) | 0.6 | 1.4 | +0.8 | [+0.4, +1.3] | [+0.2, +1.5] | sd 0.7, -0.2 to 1.9 | 6 of 7 |
| seen once (1373) | 1.5 | 0.8 | -0.6 | [-1.4, +0.0] | [-1.4, +0.2] | sd 0.9, -2.3 to 0.6 | 1 of 7 |
| seen 2-7 (780) | 10.6 | 5.5 | -5.1 | [-6.3, -3.9] | [-6.7, -3.4] | sd 1.8, -7.3 to -2.7 | 0 of 7 |
| seen 8+ (177) | 34.8 | 40.3 | +5.5 | [+3.7, +7.4] | [+3.7, +7.3] | sd 2.0, 3.0 to 7.9 | 7 of 7 |

## Per run (all codes, note level)

| Run | Baseline | PLANT | Difference [95%, notes] | MAP baseline | MAP PLANT |
|---|---|---|---|---|---|
| tmp_codiesp_s1 | 21.6 | 26.0 | +4.4 [+2.7, +6.1] | 18.5 | 23.8 |
| tmp_codiesp_s2 | 24.3 | 28.1 | +3.9 [+2.1, +5.6] | 20.2 | 25.5 |
| tmp_codiesp_s3 | 21.0 | 27.4 | +6.4 [+4.7, +8.1] | 17.5 | 24.7 |
| tmp_codiesp_s4 | 22.0 | 26.7 | +4.7 [+3.1, +6.2] | 17.9 | 23.9 |
| tmp_codiesp_s5 | 23.3 | 28.1 | +4.8 [+3.3, +6.2] | 19.0 | 25.8 |
| tmp_codiesp_s6 | 24.9 | 28.3 | +3.4 [+1.7, +5.1] | 20.5 | 26.0 |
| tmp_codiesp_s7 | 23.9 | 25.6 | +1.7 [-0.0, +3.3] | 20.0 | 23.5 |
