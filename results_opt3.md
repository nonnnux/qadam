# results: optimizer state, round 3

torch=2.15.0+cu132, gpu=NVIDIA GeForce RTX 4060 Laptop GPU (7.62 GiB), attn dense, ffn dense, block 128, batch 16, fp32, params=10700928, weight decay 0.1 (decoupled), grad norm clip 1.0, lr_sched linear (100-step warmup, 0 at the last step)
- m codes: sign + 3-bit magnitude; levels (k/7)^m_pow * block max |m|; v codes: 16 log levels over v_octaves below block max v, no zero level. Both use stochastic rounding that is unbiased in linear value
- state bytes/param = numel*element_size of every tensor in opt.state (codes, scales, step counters) / params; memory ratio = config bytes / adamw bytes
- val: 20 fixed batches each; seed 1338 = report set, seed 1340 = selection set (factor values and lr are picked on it)
- diff = config - adamw bits/char paired by seed; std = sample std (n-1); criteria use unrounded values; the diff criterion is signed: mean diff <= 0.005; ms/step excludes the first 5 steps

## stage 1 screening: lr 0.001, 1500 steps, bits/char mean over seeds

| config | val (report set) | diff vs adamw | val (selection set) | diff vs adamw (selection) | state bytes/param | seeds |
|---|---|---|---|---|---|---|
| adamw | 2.2718 | - | 2.3083 | - | 8.000019 | 1337 1338 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 2.2898 | +0.0180 | 2.3202 | +0.0119 | 1.062519 | 1337 1338 |
| qadam 4/4, qbl 128, v_oct 8, m_pow 1 | 2.2666 | -0.0052 | 2.2929 | -0.0153 | 1.062519 | 1337 1338 |
| qadam 4/4, qbl 128, v_oct 12, m_pow 1 | 2.2677 | -0.0041 | 2.2977 | -0.0105 | 1.062519 | 1337 1338 |
| qadam 4/4, qbl 128, v_oct 16, m_pow 1 | 2.2639 | -0.0079 | 2.2950 | -0.0133 | 1.062519 | 1337 1338 |
| qadam 4/4, qbl 32, v_oct 32, m_pow 1 | 2.3031 | +0.0313 | 2.3312 | +0.0230 | 1.250019 | 1337 1338 |
| qadam 4/4, qbl 64, v_oct 32, m_pow 1 | 2.2829 | +0.0111 | 2.3147 | +0.0064 | 1.125019 | 1337 1338 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 2 | 2.2797 | +0.0079 | 2.3110 | +0.0027 | 1.062519 | 1337 1338 |

Combined config (per factor, lowest mean selection-set value among baseline and screened values): qadam 4/4, qbl 64, v_oct 8, m_pow 2

## combined config lr search: seed 1337, 1000 steps, selection-set val loss (nats), * = chosen

| config | lr 0.0005 | lr 0.001 | lr 0.002 |
|---|---|---|---|
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 1.7195 | 1.6783 * | 1.7153 |

## stage 2 final: 3000 steps, report-set val bits/char (adamw and d at lr 0.001, chosen in round 2)

| config | best lr | val bits/char mean | std | diff vs adamw by seed, mean ± std/√n | state bytes/param | memory ratio (config / adamw) | ms/step | mean diff <= 0.005 | bytes/param <= 1.25 | seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| adamw | 0.001 | 2.1325 | 0.0023 | - | 8.000019 | 1.000000 | 27.4 | - | - | 1337 1338 1339 1340 1341 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 2.1521 | 0.0069 | +0.0196 ± 0.0033 | 1.062519 | 0.132815 | 50.4 | no | yes | 1337 1338 1339 1340 1341 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 2.1295 | 0.0074 | -0.0030 ± 0.0041 | 1.125019 | 0.140627 | 54.8 | yes | yes | 1337 1338 1339 1340 1341 |

## state error against an fp32 shadow: seed 1337, 500-step run (linear decay over 500)

err = sum|q - s| / sum|s|, bias = sum(q - s) / sum|s| over all params; q = decoded stored state, s = same update rule on never-quantized state with the same (clipped) gradients.

| config | lr | step | lr at step | m err | m bias | v err | v bias |
|---|---|---|---|---|---|---|---|
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 50 | 0.0005 | 0.4611 | -0.0003479 | 0.6441 | -0.007759 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 100 | 0.001 | 0.4612 | 0.0002752 | 0.6729 | 0.001106 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 150 | 0.000875 | 0.4423 | 0.0003803 | 0.6635 | -0.01919 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 200 | 0.00075 | 0.4467 | -0.0002653 | 0.6698 | -0.01539 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 250 | 0.000625 | 0.4576 | 0.0008387 | 0.6857 | -0.00726 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 300 | 0.0005 | 0.4561 | 0.0004871 | 0.6923 | -0.002322 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 350 | 0.000375 | 0.4571 | -0.0006473 | 0.6998 | -0.0018 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 400 | 0.00025 | 0.4561 | -1.01e-05 | 0.6955 | -0.004944 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 450 | 0.000125 | 0.4548 | 0.0001117 | 0.6969 | -0.001515 |
| qadam 4/4, qbl 128, v_oct 32, m_pow 1 (d) | 0.001 | 500 | 0 | 0.4451 | 0.000738 | 0.6999 | 0.002566 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 50 | 0.0005 | 0.4391 | 8.664e-05 | 0.2652 | -0.004138 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 100 | 0.001 | 0.419 | -0.0007678 | 0.2963 | 0.00302 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 150 | 0.000875 | 0.419 | -0.0006952 | 0.313 | 0.002822 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 200 | 0.00075 | 0.3987 | -0.0002097 | 0.3147 | 0.001422 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 250 | 0.000625 | 0.3957 | -0.0005617 | 0.3244 | -0.0004558 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 300 | 0.0005 | 0.401 | 0.0002044 | 0.3291 | 0.0007892 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 350 | 0.000375 | 0.3998 | 0.0001716 | 0.3362 | 0.001968 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 400 | 0.00025 | 0.4036 | -0.0001975 | 0.3374 | 0.001066 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 450 | 0.000125 | 0.3998 | 0.0005058 | 0.3391 | -0.0005212 |
| qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 0.001 | 500 | 0 | 0.3869 | 0.0001313 | 0.3397 | -0.001066 |

## refactor check (deterministic mode)

```
step  1 before 4.275485038757324 after 4.275485038757324
step  2 before 4.145427703857422 after 4.145427703857422
step  3 before 3.9287619590759277 after 3.9287619590759277
step  4 before 3.7286083698272705 after 3.7286083698272705
step  5 before 3.6126792430877686 after 3.6126792430877686
step  6 before 3.5188417434692383 after 3.5188417434692383
step  7 before 3.475222587585449 after 3.475222587585449
step  8 before 3.4126133918762207 after 3.4126133918762207
step  9 before 3.346874475479126 after 3.346874475479126
step 10 before 3.336561441421509 after 3.336561441421509
step 11 before 3.3192200660705566 after 3.3192200660705566
step 12 before 3.36728572845459 after 3.36728572845459
step 13 before 3.277465581893921 after 3.277465581893921
step 14 before 3.35830020904541 after 3.35830020904541
step 15 before 3.1958374977111816 after 3.1958374977111816
step 16 before 3.1089229583740234 after 3.1089229583740234
step 17 before 3.2305679321289062 after 3.2305679321289062
step 18 before 3.161794662475586 after 3.161794662475586
step 19 before 3.01615309715271 after 3.01615309715271
step 20 before 3.1302859783172607 after 3.1302859783172607
self-check ok: 20 losses and all state codes/scales identical before and after the refactor
```
