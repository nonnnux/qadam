# results: larger models on enwik8

torch=2.15.0+cu132, gpu=NVIDIA GeForce RTX 4060 Laptop GPU (7.62 GiB), attn dense, ffn dense, block 128, batch 16, fp32, weight decay 0.1 (decoupled), grad norm clip 1.0, lr_sched linear (100-step warmup, 0 at the last step)
- data: enwik8 bytes, train = first 90000000 bytes, val = last 5000000 bytes, vocab 205 (distinct bytes of the whole file), ln(vocab) = 5.3230
- val: 20 fixed batches each from the val range; seed 1338 = report set, seed 1340 = selection set (lr is picked on it). bits/byte = nats / ln 2
- adamw: torch.optim.AdamW with its default implementation (foreach on CUDA)
- diff = config - adamw bits/byte paired by seed; std = sample std (n-1); verdict: signed mean diff <= 0.005; memory = optimizer-state bytes config / adamw <= 0.15
- peak VRAM = torch.cuda.max_memory_allocated from just after the model is on the GPU to the end of the run (weights, grads, optimizer state, activations, val batches, evaluation; self-checks excluded); not including the CUDA context or allocator cache
- sum = weights (tied embedding counted once) + grads + optimizer state, counted from tensors; the state includes the step counters, which live in CPU memory (4 bytes per parameter tensor)

## main: 4000 steps at the best lr

| size | config | params | best lr | val bits/byte mean | std | diff vs adamw by seed, mean ± std/√n | optimizer state MiB | peak VRAM MiB | ms/step | verdict (diff <= 0.005, memory ratio <= 0.15) | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 layers / 512 / 8 heads | adamw | 25353728 | 0.0005 | 2.0269 | 0.0037 | - | 193.4 | 929 | 61.0 | - | 1337 1338 |
| 8 layers / 512 / 8 heads | qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 25353728 | 0.0005 | 2.0238 | 0.0018 | -0.0031 ± 0.0013 | 27.2 | 765 | 95.4 | diff yes, memory yes | 1337 1338 |
| 12 layers / 768 / 12 heads | adamw | 85228800 | 0.0005 | 2.1195 | 0.0140 | - | 650.2 | 2485 | 195.4 | - | 1337 1338 |
| 12 layers / 768 / 12 heads | qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 85228800 | 0.0005 | 2.1375 | 0.0162 | +0.0180 ± 0.0016 | 91.4 | 1949 | 258.6 | diff no, memory yes | 1337 1338 |

## memory

| size | config | state bytes | state bytes/param | state ratio | weights MiB | grads MiB | sum MiB | sum saved vs adamw MiB | sum ratio | measured peak MiB | peak saved vs adamw MiB | peak ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 layers / 512 / 8 heads | adamw | 202830096 | 8.000011 | - | 96.7 | 96.7 | 386.9 | - | - | 929.0 | - | - |
| 8 layers / 512 / 8 heads | qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 28523216 | 1.125011 | 0.140626 | 96.7 | 96.7 | 220.6 | 166.2 | 0.5703 | 764.9 | 164.2 | 0.8233 |
| 12 layers / 768 / 12 heads | adamw | 681830800 | 8.000005 | - | 325.1 | 325.1 | 1300.5 | - | - | 2484.9 | - | - |
| 12 layers / 768 / 12 heads | qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 95882800 | 1.125005 | 0.140626 | 325.1 | 325.1 | 741.7 | 558.8 | 0.5703 | 1949.4 | 535.5 | 0.7845 |

## lr search: seed 1337, 1000 steps, selection-set val bits/byte, * = chosen

| size | config | lr 0.0002 | lr 0.0005 | lr 0.001 |
|---|---|---|---|---|
| 8 layers / 512 / 8 heads | adamw | 2.8233 | 2.6035 * | 2.6621 |
| 8 layers / 512 / 8 heads | qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 2.7990 | 2.5943 * | 2.6604 |
| 12 layers / 768 / 12 heads | adamw | 2.6712 | 2.6175 * | 2.7825 |
| 12 layers / 768 / 12 heads | qadam 4/4, qbl 64, v_oct 8, m_pow 2 | 2.6543 | 2.6300 * | 2.8047 |

## regression check, default small model (deterministic mode)

```
self-check ok: adamw, default small model: data, 20 train losses and 1 val loss identical before and after; loss step 1 4.275485038757324, step 20 3.0793280601501465, val 2.967804431915283
self-check ok: qadam 4/4 qbl 64 v_oct 8 m_pow 2, default small model: data, 20 train losses and 1 val loss identical before and after; loss step 1 4.275485038757324, step 20 3.078141212463379, val 2.9668192863464355
```
