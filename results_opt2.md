# results: optimizer state, round 2

torch=2.15.0+cu132, gpu=NVIDIA GeForce RTX 4060 Laptop GPU (7.62 GiB), attn dense, ffn dense, block 128, batch 16, fp32, params=10700928, weight decay 0.1 (decoupled), grad norm clip 1.0
- lr_sched linear (k = step number from 1, T = --steps): lr*k/100 for k <= 100, then lr*(T-k)/(T-100); 0 at k = T
- adamw: torch.optim.AdamW, betas (0.9, 0.999), eps 1e-8
- qadam: AdamW update; state decoded to fp32, updated, re-quantized every step; m = sign + (m_bits-1)-bit linear magnitude of max |m|; v = 2^v_bits log levels over 32 octaves below max v, no zero level; stochastic rounding (GPU generator seeded with --seed)
- qbl B: B = 0 one fp32 scale per tensor, B = 128 one per 128 consecutive values of the flattened tensor (last block zero-padded), for both m and v
- norm_state: v is quantized first and decoded to v'; u = m / (sqrt(v') + 1e-8) is quantized with the m scheme (qbl applies to u); load gives m = u' * (sqrt(v') + 1e-8)
- storage: 8-bit codes one uint8 each, 4-bit codes two per uint8; state bytes/param = numel*element_size of every tensor in opt.state (codes, scales, step counters) / params
- val: two sets of 20 fixed batches; seed 1340 picks lr, seed 1338 is reported. FAIL: non-finite train loss, or final reported val loss above ln(vocab) = 4.1744
- std = sample std (n-1); diff = config - adamw bits/char, paired by seed; memory ratio = config bytes / adamw bytes (4x smaller: ratio <= 0.25); criteria are computed from unrounded values; ms/step excludes the first 5 steps

## main: 3000 steps at the best lr

| config | best lr | val bits/char mean | std | diff vs adamw by seed, mean ± std | memory ratio (config / adamw) | state bytes/param | ms/step | abs mean diff <= adamw std | memory >= 4x smaller | seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| a. adamw | 0.001 | 2.1336 | 0.0014 | - | 1.000000 | 8.0000 | 27.5 | - | - | 1337 1338 1339 |
| b. qadam 8/8, qbl 0 | 0.001 | 2.1362 | 0.0032 | +0.0027 ± 0.0046 | 0.250007 | 2.0001 | 40.0 | no | no | 1337 1338 1339 |
| c. qadam 4/4, qbl 0 | 0.001 | 2.1769 | 0.0070 | +0.0433 ± 0.0078 | 0.125007 | 1.0001 | 45.9 | no | yes | 1337 1338 1339 |
| d. qadam 4/4, qbl 128 | 0.001 | 2.1490 | 0.0072 | +0.0155 ± 0.0065 | 0.132815 | 1.0625 | 50.2 | no | yes | 1337 1338 1339 |
| e. qadam 4/4, qbl 0, norm_state | 0.001 | 2.1663 | 0.0018 | +0.0328 ± 0.0032 | 0.125007 | 1.0001 | 51.8 | no | yes | 1337 1338 1339 |
| f. qadam 4/4, qbl 128, norm_state | 0.001 | 2.1572 | 0.0032 | +0.0236 ± 0.0032 | 0.132815 | 1.0625 | 57.5 | no | yes | 1337 1338 1339 |

## lr search: seed 1337, 1000 steps, selection-set (seed 1340) val loss (nats), * = chosen

| config | lr 0.0001 | lr 0.0003 | lr 0.001 | lr 0.003 |
|---|---|---|---|---|
| a. adamw | 2.0289 | 1.8375 | 1.6920 * | 1.7766 |
| b. qadam 8/8, qbl 0 | 2.0262 | 1.8342 | 1.6911 * | 1.7633 |
| c. qadam 4/4, qbl 0 | 1.9623 | 1.7608 | 1.7123 * | 1.8871 |
| d. qadam 4/4, qbl 128 | 1.9681 | 1.7675 | 1.6873 * | 1.8047 |
| e. qadam 4/4, qbl 0, norm_state | 1.9736 | 1.7662 | 1.7011 * | 2.0246 |
| f. qadam 4/4, qbl 128, norm_state | 1.9663 | 1.7678 | 1.6855 * | 1.8003 |

## state error against an fp32 shadow: seed 1337, 500-step run at the best lr (linear decay over 500)

Shadow m, v follow the same recursion on the same (clipped) gradients, never quantized. err = sum|q - s| / sum|s|, bias = sum(q - s) / sum|s| over all params; q = decoded stored state.

| config | best lr | step | lr at step | m err | m bias | v err | v bias |
|---|---|---|---|---|---|---|---|
| c. qadam 4/4, qbl 0 | 0.001 | 50 | 0.0005 | 1.624 | -0.0007318 | 0.7103 | -0.01 |
| c. qadam 4/4, qbl 0 | 0.001 | 100 | 0.001 | 1.448 | 0.001676 | 0.7136 | -0.007067 |
| c. qadam 4/4, qbl 0 | 0.001 | 150 | 0.000875 | 1.471 | -0.0009447 | 0.7172 | -0.01537 |
| c. qadam 4/4, qbl 0 | 0.001 | 200 | 0.00075 | 1.494 | -0.002918 | 0.7189 | -0.006916 |
| c. qadam 4/4, qbl 0 | 0.001 | 250 | 0.000625 | 1.463 | 0.0003353 | 0.718 | -0.01303 |
| c. qadam 4/4, qbl 0 | 0.001 | 300 | 0.0005 | 1.484 | -0.0001338 | 0.717 | -0.01266 |
| c. qadam 4/4, qbl 0 | 0.001 | 350 | 0.000375 | 1.489 | -0.00033 | 0.7203 | -0.01267 |
| c. qadam 4/4, qbl 0 | 0.001 | 400 | 0.00025 | 1.45 | -0.001742 | 0.7238 | -0.0126 |
| c. qadam 4/4, qbl 0 | 0.001 | 450 | 0.000125 | 1.421 | 0.001671 | 0.7206 | -0.008421 |
| c. qadam 4/4, qbl 0 | 0.001 | 500 | 0 | 1.397 | 0.0004118 | 0.7193 | -0.005062 |
| d. qadam 4/4, qbl 128 | 0.001 | 50 | 0.0005 | 0.4611 | -0.0003479 | 0.6441 | -0.007759 |
| d. qadam 4/4, qbl 128 | 0.001 | 100 | 0.001 | 0.4612 | 0.0002752 | 0.6729 | 0.001106 |
| d. qadam 4/4, qbl 128 | 0.001 | 150 | 0.000875 | 0.4423 | 0.0003803 | 0.6635 | -0.01919 |
| d. qadam 4/4, qbl 128 | 0.001 | 200 | 0.00075 | 0.4467 | -0.0002653 | 0.6698 | -0.01539 |
| d. qadam 4/4, qbl 128 | 0.001 | 250 | 0.000625 | 0.4576 | 0.0008387 | 0.6857 | -0.00726 |
| d. qadam 4/4, qbl 128 | 0.001 | 300 | 0.0005 | 0.4561 | 0.0004871 | 0.6923 | -0.002322 |
| d. qadam 4/4, qbl 128 | 0.001 | 350 | 0.000375 | 0.4571 | -0.0006473 | 0.6998 | -0.0018 |
| d. qadam 4/4, qbl 128 | 0.001 | 400 | 0.00025 | 0.4561 | -1.01e-05 | 0.6955 | -0.004944 |
| d. qadam 4/4, qbl 128 | 0.001 | 450 | 0.000125 | 0.4548 | 0.0001117 | 0.6969 | -0.001515 |
| d. qadam 4/4, qbl 128 | 0.001 | 500 | 0 | 0.4451 | 0.000738 | 0.6999 | 0.002566 |
