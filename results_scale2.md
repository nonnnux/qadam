# results: scale2 (big model 12 layers / 768 / 12 heads, enwik8, seed 1337)

bits/byte = val nats / ln 2 on the report set (20 batches, seed 1338); lr 5e-4, linear decay, batch 16, block 128, fp32.

## 1: per-seed val bits/byte from runs_scale/ (4000 steps, lr 5e-4)

| seed | adamw | qadam 4/4 qbl 64 oct 8 mp 2 | qadam - adamw |
|---|---|---|---|
| 1337 | 2.1294 | 2.1490 | +0.0195 |
| 1338 | 2.1096 | 2.1260 | +0.0164 |

## 2: --diag, qadam 4/4 qbl 64 oct 8 mp 2, 1000 steps, error against the fp32 shadow

m err / v err = sum|stored - shadow| / sum|shadow| over the group's tensors; v clipped = share of v values below the lowest v level (scale block max * 2^-octaves) of their block, measured on the v written at that step; logged at every 250th step and at the end of each minute of training time.

step 191

| group | params | m err | v err | v clipped |
|---|---|---|---|---|
| embedding | 255744 | 0.4101 | 0.2687 | 0.000039 |
| layernorm/bias | 38400 | 0.4639 | 0.3272 | 0.000026 |
| attn qkv | 21233664 | 0.4150 | 0.2948 | 0.000016 |
| attn proj | 7077888 | 0.4360 | 0.2942 | 0.000143 |
| ffn up | 28311552 | 0.4387 | 0.2883 | 0.000003 |
| ffn down | 28311552 | 0.4924 | 0.2898 | 0.001912 |

step 250

| group | params | m err | v err | v clipped |
|---|---|---|---|---|
| embedding | 255744 | 0.3918 | 0.2801 | 0.000023 |
| layernorm/bias | 38400 | 0.4164 | 0.3356 | 0.000000 |
| attn qkv | 21233664 | 0.4024 | 0.3073 | 0.000011 |
| attn proj | 7077888 | 0.3995 | 0.3033 | 0.000097 |
| ffn up | 28311552 | 0.4014 | 0.2952 | 0.000003 |
| ffn down | 28311552 | 0.4362 | 0.2970 | 0.001504 |

step 381

| group | params | m err | v err | v clipped |
|---|---|---|---|---|
| embedding | 255744 | 0.3918 | 0.2904 | 0.000094 |
| layernorm/bias | 38400 | 0.4085 | 0.3492 | 0.000026 |
| attn qkv | 21233664 | 0.3982 | 0.3247 | 0.000011 |
| attn proj | 7077888 | 0.3984 | 0.3190 | 0.000052 |
| ffn up | 28311552 | 0.3979 | 0.3093 | 0.000002 |
| ffn down | 28311552 | 0.4382 | 0.3104 | 0.000959 |

step 500

| group | params | m err | v err | v clipped |
|---|---|---|---|---|
| embedding | 255744 | 0.3841 | 0.3002 | 0.000078 |
| layernorm/bias | 38400 | 0.3840 | 0.3547 | 0.000000 |
| attn qkv | 21233664 | 0.3826 | 0.3337 | 0.000007 |
| attn proj | 7077888 | 0.3854 | 0.3287 | 0.000020 |
| ffn up | 28311552 | 0.3851 | 0.3197 | 0.000001 |
| ffn down | 28311552 | 0.4196 | 0.3207 | 0.000645 |

step 570

| group | params | m err | v err | v clipped |
|---|---|---|---|---|
| embedding | 255744 | 0.3924 | 0.3058 | 0.000039 |
| layernorm/bias | 38400 | 0.4372 | 0.3521 | 0.000000 |
| attn qkv | 21233664 | 0.3930 | 0.3373 | 0.000005 |
| attn proj | 7077888 | 0.3933 | 0.3323 | 0.000006 |
| ffn up | 28311552 | 0.3973 | 0.3252 | 0.000001 |
| ffn down | 28311552 | 0.4352 | 0.3264 | 0.000524 |

step 750

| group | params | m err | v err | v clipped |
|---|---|---|---|---|
| embedding | 255744 | 0.3980 | 0.3146 | 0.000047 |
| layernorm/bias | 38400 | 0.3878 | 0.3593 | 0.000000 |
| attn qkv | 21233664 | 0.3931 | 0.3435 | 0.000004 |
| attn proj | 7077888 | 0.3981 | 0.3397 | 0.000002 |
| ffn up | 28311552 | 0.4014 | 0.3363 | 0.000000 |
| ffn down | 28311552 | 0.4394 | 0.3392 | 0.000290 |

step 759

| group | params | m err | v err | v clipped |
|---|---|---|---|---|
| embedding | 255744 | 0.3941 | 0.3137 | 0.000031 |
| layernorm/bias | 38400 | 0.4017 | 0.3611 | 0.000000 |
| attn qkv | 21233664 | 0.3989 | 0.3436 | 0.000006 |
| attn proj | 7077888 | 0.3949 | 0.3402 | 0.000002 |
| ffn up | 28311552 | 0.3996 | 0.3368 | 0.000001 |
| ffn down | 28311552 | 0.4392 | 0.3398 | 0.000289 |

step 948

| group | params | m err | v err | v clipped |
|---|---|---|---|---|
| embedding | 255744 | 0.3811 | 0.3181 | 0.000043 |
| layernorm/bias | 38400 | 0.3914 | 0.3584 | 0.000000 |
| attn qkv | 21233664 | 0.3877 | 0.3479 | 0.000002 |
| attn proj | 7077888 | 0.3861 | 0.3445 | 0.000000 |
| ffn up | 28311552 | 0.3830 | 0.3442 | 0.000000 |
| ffn down | 28311552 | 0.4113 | 0.3508 | 0.000149 |

step 1000

| group | params | m err | v err | v clipped |
|---|---|---|---|---|
| embedding | 255744 | 0.3883 | 0.3192 | 0.000031 |
| layernorm/bias | 38400 | 0.3741 | 0.3586 | 0.000000 |
| attn qkv | 21233664 | 0.3875 | 0.3488 | 0.000002 |
| attn proj | 7077888 | 0.3881 | 0.3453 | 0.000000 |
| ffn up | 28311552 | 0.3867 | 0.3455 | 0.000000 |
| ffn down | 28311552 | 0.4201 | 0.3530 | 0.000138 |

## 3: variants, 4000 steps; adamw = runs_scale/ seed 1337 run

bytes/param counted from the state tensors (codes + scales + one fp32 step counter per parameter tensor, 4 bytes x 52 tensors); without the counters: 1.125002 / 1.125002 / 1.250002 / 1.250002 (in table order). Peak VRAM = torch.cuda.max_memory_allocated as in results_scale.md.

| config | val bits/byte | diff vs adamw | bytes/param | peak VRAM MiB | ms/step | diff <= 0.005 | bytes/param <= 1.25 |
|---|---|---|---|---|---|---|---|
| adamw | 2.1294 | - | 8.000005 | 2485 | 195.5 | - | - |
| existing combo (4/4, qbl 64, oct 8) | 2.1490 | +0.0195 | 1.125005 | 1949 | 258.6 | no | yes |
| a) --v_octaves 12 | 2.1521 | +0.0226 | 1.125005 | 1949 | 258.4 | no | yes |
| b) --qblock 32 | 2.1438 | +0.0144 | 1.250005 | 1960 | 261.0 | no | no |
| c) --v_bits 5 (m 4 bit) | 2.1391 | +0.0096 | 1.250005 | 1957 | 290.4 | no | no |
