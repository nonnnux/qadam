# results: gpu/cpu runs

torch=2.15.0+cu132, cpu=AMD Ryzen 7 7435HS, cpu threads=8, gpu=NVIDIA GeForce RTX 4060 Laptop GPU (7.62 GiB)
--seed drives init and training batches; the 20 val batches are fixed (seed 1338).
val bits/char = last val loss / ln 2, mean over seeds; std = sample std (n-1). window 0 = full block.
ms/step (first 5 steps excluded), tok/s and VRAM (torch.cuda.max_memory_allocated, MiB) are means over seeds.

## steps=50

| attn | window | block | val bits/char mean | std | ms/step | VRAM MiB | ffn | topk | device | dtype | batch | tok/s | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| - | 0 | 128 | 3.7900 | - | 310.6 | - | dense | 0 | cpu | fp32 | 16 | 6594 | 1337 |
| - | 0 | 128 | 3.7900 | - | 27.7 | 476 | dense | 0 | cuda | fp32 | 16 | 73843 | 1337 |
| binary | 0 | 256 | 3.7827 | - | 678.0 | - | dense | 0 | cpu | fp32 | 16 | 6041 | 1337 |
| binary | 0 | 256 | 3.7831 | - | 27.6 | 645 | dense | 0 | cuda | bf16 | 16 | 148185 | 1337 |
| binary | 0 | 256 | 3.7825 | - | 54.8 | 839 | dense | 0 | cuda | fp32 | 16 | 74812 | 1337 |
| binary | 0 | 256 | 3.7000 | - | 113.7 | 1926 | dense | 0 | cuda | bf16 | 64 | 144067 | 1337 |
| binary | 0 | 256 | 3.6993 | - | 217.2 | 2858 | dense | 0 | cuda | fp32 | 64 | 75426 | 1337 |
| dense | 0 | 256 | 3.7544 | - | 625.3 | - | dense | 0 | cpu | fp32 | 16 | 6551 | 1337 |
| dense | 0 | 256 | 3.7599 | - | 20.5 | 550 | dense | 0 | cuda | bf16 | 16 | 199795 | 1337 |
| dense | 0 | 256 | 3.7544 | - | 53.7 | 766 | dense | 0 | cuda | fp32 | 16 | 76221 | 1337 |
| dense | 0 | 256 | 3.6843 | - | 78.6 | 1564 | dense | 0 | cuda | bf16 | 64 | 208496 | 1337 |
| dense | 0 | 256 | 3.6934 | - | 210.4 | 2570 | dense | 0 | cuda | fp32 | 64 | 77874 | 1337 |
| - | 0 | 128 | 3.9530 | - | 327.4 | - | ternary | 0 | cpu | fp32 | 16 | 6254 | 1337 |
| - | 0 | 128 | 3.9532 | - | 28.1 | 511 | ternary | 0 | cuda | fp32 | 16 | 72819 | 1337 |

## steps=1500

| attn | window | block | val bits/char mean | std | ms/step | VRAM MiB | ffn | topk | device | dtype | batch | tok/s | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| binary | 0 | 256 | 2.6843 | 0.1038 | 55.2 | 839 | dense | 0 | cuda | fp32 | 16 | 74173 | 1337 1338 1339 |
| binary | 16 | 256 | 2.3656 | 0.0166 | 58.7 | 840 | dense | 0 | cuda | fp32 | 16 | 69744 | 1337 1338 1339 |
| binary | 32 | 256 | 2.3887 | 0.0172 | 58.8 | 840 | dense | 0 | cuda | fp32 | 16 | 69715 | 1337 1338 1339 |
| dense | 0 | 256 | 2.3020 | 0.0045 | 54.3 | 766 | dense | 0 | cuda | fp32 | 16 | 75422 | 1337 1338 1339 |
| dense | 16 | 256 | 2.2937 | 0.0189 | 57.8 | 768 | dense | 0 | cuda | fp32 | 16 | 70913 | 1337 1338 1339 |
| dense | 32 | 256 | 2.2999 | 0.0067 | 57.9 | 768 | dense | 0 | cuda | fp32 | 16 | 70778 | 1337 1338 1339 |
