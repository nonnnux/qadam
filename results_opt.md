# results: optimizer state

torch=2.15.0+cu132, gpu=NVIDIA GeForce RTX 4060 Laptop GPU (7.62 GiB), attn dense, ffn dense, block 128, batch 16, fp32, params=10700928
- schedule: lr * min(1, step/100) (linear warmup, then constant); weight decay 0.1 (decoupled, all params); grad norm clip 1.0
- adamw: torch.optim.AdamW, betas (0.9, 0.999), eps 1e-8
- lion: p *= 1-lr*wd; p -= lr*sign(0.9*m + 0.1*g); then m = 0.99*m + 0.01*g; m in fp32
- qadam: AdamW update, betas (0.9, 0.999), eps 1e-8; state decoded to fp32, updated, re-quantized every step; 32 bits = fp32, no quantization
- qadam m: sign bit + (m_bits-1)-bit linear magnitude, scale = max |m| per tensor (fp32 scalar)
- qadam v: 2^v_bits log-spaced levels from max v per tensor (fp32 scalar) down 32 octaves; no zero level, smaller values are raised to the lowest level
- rounding: stochastic between the two neighbouring levels, linear in value; torch.Generator on the GPU seeded with --seed
- storage: 8-bit codes one uint8 each, 4-bit codes packed two per uint8
- state bytes/param: numel*element_size of every tensor in opt.state (codes, scales, step counters) / params
- FAIL: non-finite train loss, or final val loss above ln(vocab) = 4.1744
- val: 20 fixed batches (seed 1338), used both to pick lr and to report; std = sample std (n-1); ms/step excludes the first 5 steps

## main: 3000 steps at the best lr

| opt | m_bits | v_bits | best lr | val bits/char mean | std | optimizer state bytes/param | ms/step | seeds |
|---|---|---|---|---|---|---|---|---|
| adamw | 32 | 32 | 0.001 | 2.2138 | 0.0133 | 8.0000 | 27.6 | 1337 1338 1339 |
| lion | 32 | - | 0.0003 | 2.2767 | 0.0092 | 4.0000 | 26.0 | 1337 1338 1339 |
| qadam | 8 | 8 | 0.001 | 2.2138 | 0.0153 | 2.0001 | 40.0 | 1337 1338 1339 |
| qadam | 4 | 4 | 0.0003 | 2.2512 | 0.0181 | 1.0001 | 45.7 | 1337 1338 1339 |

## lr search: seed 1337, 1000 steps, val loss (nats), * = chosen

| opt | m_bits | v_bits | lr 0.0001 | lr 0.0003 | lr 0.001 | lr 0.003 | lr 0.01 |
|---|---|---|---|---|---|---|---|
| adamw | 32 | 32 | - | 1.7961 | 1.7496 * | 1.8333 | 2.6414 |
| lion | 32 | - | 1.7920 | 1.7839 * | 2.5561 | 3.0381 | - |
| qadam | 8 | 8 | - | 1.7998 | 1.7522 * | 1.8555 | 2.6221 |
| qadam | 4 | 4 | - | 1.7595 * | 1.7750 | 1.9609 | 2.6889 |
