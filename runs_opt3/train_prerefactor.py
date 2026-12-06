"""CPU char-level GPT: dense vs ternary (BitNet b1.58 style, weights only) FFN.

--attn switches to the attention experiment (binary keys / sliding window / top-k), fake-quant fp32.
Runs on CPU or CUDA; every run writes runs_gpu/*.json and regenerates results_gpu.md.
--opt switches to the optimizer-state experiment (adamw / lion / low-bit qadam, CUDA only),
which writes runs_opt/*.json and results_opt.md instead. With --lr_sched linear, --qblock,
--norm_state or --diag an --opt run writes runs_opt2/*.json and results_opt2.md.
"""
import argparse
import contextlib
import copy
import json
import math
import os
import platform
import statistics
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "input.txt")

SEED = 1337
THREADS = 8
BATCH, BLOCK = 16, 128
N_LAYER, N_HEAD, N_EMBD = 6, 6, 384
LR, WEIGHT_DECAY, WARMUP, CLIP = 5e-4, 0.1, 100, 1.0
EVAL_BATCHES = 20
SKIP_TIMING = 5  # first steps are excluded from ms/step
SEARCH_STEPS, MAIN_STEPS = 1000, 3000  # --opt experiment: lr search / main runs
QADAM_TOL = 1e-4  # allowed 20-step loss gap, qadam 32/32 vs AdamW
V_RANGE = 32  # octaves below the scale (per-tensor or per-block max) covered by qadam's log grid for v
SELECT_SEED = 1340  # opt2: val batches used only to pick lr (reported val stays at SEED + 1)
OPT2 = {("adamw", 32, 32, 0, False): "a. adamw",
        ("qadam", 8, 8, 0, False): "b. qadam 8/8, qbl 0",
        ("qadam", 4, 4, 0, False): "c. qadam 4/4, qbl 0",
        ("qadam", 4, 4, 128, False): "d. qadam 4/4, qbl 128",
        ("qadam", 4, 4, 0, True): "e. qadam 4/4, qbl 0, norm_state",
        ("qadam", 4, 4, 128, True): "f. qadam 4/4, qbl 128, norm_state"}


class BitLinear(nn.Linear):
    def ternary(self):
        gamma = self.weight.abs().mean()
        return (self.weight / (gamma + 1e-8)).round().clamp(-1, 1), gamma

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):  # fake-quant stays fp32 under bf16
            q, gamma = self.ternary()
            # STE: forward uses the quantized value, gradient goes to the latent weight
            w = self.weight + (q * gamma - self.weight).detach()
            return F.linear(x.float(), w, self.bias)


def binarize(x):
    b = torch.where(x >= 0, 1.0, -1.0)
    return (x - x.detach()) + b  # identity STE; this order keeps the forward value exactly +-1


def attend(q, k, v, binary=False, window=0, topk=0):
    """Causal attention. window: each token sees at most `window` tokens including itself (0 = all)."""
    fp32 = torch.autocast(q.device.type, enabled=False) if binary else contextlib.nullcontext()
    with fp32:  # binary fake-quant stays fp32 under bf16
        if binary:
            q, k, v = binarize(q.float()), binarize(k.float()), v.float()
        return _attend(q, k, v, window, topk)


def _attend(q, k, v, window, topk):
    T = q.shape[-2]
    i = torch.arange(T, device=q.device)
    allowed = i[None, :] <= i[:, None]
    if window:
        allowed &= i[:, None] - i[None, :] < window
    if not topk:
        if not window:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    dot = q @ k.transpose(-2, -1)
    scores = (dot / math.sqrt(q.shape[-1])).masked_fill(~allowed, float("-inf"))
    # binary scores are integers and tie often: select by (score, recency)
    rank = (dot.detach() * T + i).masked_fill(~allowed, float("-inf"))
    idx = rank.topk(min(topk, T), dim=-1).indices
    keep = torch.zeros_like(rank, dtype=torch.bool).scatter_(-1, idx, True) & allowed
    return scores.masked_fill(~keep, float("-inf")).softmax(-1) @ v


def pack4(c):  # two 4-bit codes per byte
    c = c.flatten()
    if c.numel() % 2:
        c = torch.cat([c, c.new_zeros(1)])
    return c[0::2] | (c[1::2] << 4)


def unpack4(b, shape):
    return torch.stack((b & 15, b >> 4), 1).flatten()[:math.prod(shape)].view(shape)


def sround(low, p, gen):  # stochastic rounding: low + 1 with probability p
    return low + (torch.rand(p.shape, generator=gen, device=p.device) < p)


def to_blocks(x, size):  # flatten, zero-pad, one block per row
    x = x.flatten()
    return F.pad(x, (0, -x.numel() % size)).view(-1, size)


def quant_m(m, bits, gen, blocked=False):
    """sign bit + (bits-1)-bit linear magnitude, scale = max |m| of the tensor (blocked: of each row)."""
    top = 2 ** (bits - 1) - 1
    s = m.abs().amax(-1, keepdim=True) if blocked else m.abs().max()
    x = m.abs() / s.clamp_min(1e-30) * top
    mag = sround(x.floor(), x - x.floor(), gen).clamp(max=top).to(torch.uint8)
    return mag | ((m < 0).to(torch.uint8) << (bits - 1)), s


def dequant_m(code, s, bits):
    top = 2 ** (bits - 1) - 1
    mag = (code & top).float() * (s / top)
    return torch.where(code > top, -mag, mag)


def v_level(code, s, bits):
    top = 2 ** bits - 1
    return s * torch.exp2((code - top) * (V_RANGE / top))


def quant_v(v, bits, gen, blocked=False):
    """2^bits log-spaced levels below max v (blocked: of each row); rounding is stochastic in linear v (unbiased inside the grid).
    No zero level: values under the lowest level go up to it, so a stored v never decodes to 0."""
    top = 2 ** bits - 1
    s = v.amax(-1, keepdim=True) if blocked else v.max()
    x = v / s.clamp_min(1e-30)
    low = (torch.log2(x) * (top / V_RANGE) + top).floor().clamp(0, top - 1)
    a, b = v_level(low, s, bits), v_level(low + 1, s, bits)
    p = ((v - a) / (b - a).clamp_min(1e-45)).clamp(0, 1)
    return sround(low, p, gen).to(torch.uint8), s


def dequant_v(code, s, bits):
    return v_level(code.float(), s, bits)


class QAdam(torch.optim.Optimizer):
    """AdamW update (same order as torch.optim.AdamW); m and v are kept as low-bit codes. 32 = plain fp32.
    qblock: one scale per `qblock` consecutive values (0 = per tensor). norm_state: the m slot holds
    m / (sqrt(v_stored) + eps), where v_stored is the decoded value of the v codes written in the same step."""

    def __init__(self, params, lr, weight_decay, m_bits=32, v_bits=32, seed=SEED, betas=(0.9, 0.999), eps=1e-8,
                 qblock=0, norm_state=False):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps))
        self.m_bits, self.v_bits, self.seed, self.gen = m_bits, v_bits, seed, None
        self.qblock, self.norm_state = qblock, norm_state
        self.shadow = None  # diagnostics: {param: (m, v)} in fp32, deliberately outside self.state

    def _store(self, st, key, x, bits, quant):
        if bits == 32:
            st[key] = x
            return
        if self.qblock:
            code, s = quant(to_blocks(x, self.qblock), bits, self.gen, blocked=True)
            code = code.flatten()[:x.numel()]
        else:
            code, s = quant(x, bits, self.gen)
        st[key], st[key + "_scale"] = pack4(code) if bits == 4 else code, s

    def _load(self, st, key, shape, bits, dequant):
        if bits == 32:
            return st[key]
        n = math.prod(shape)
        code = unpack4(st[key], (n,) if self.qblock else shape) if bits == 4 else st[key]
        if self.qblock:
            return dequant(to_blocks(code, self.qblock), st[key + "_scale"], bits).flatten()[:n].view(shape)
        return dequant(code, st[key + "_scale"], bits)

    def _store_mv(self, st, m, v, eps):
        if not self.norm_state:
            self._store(st, "m", m, self.m_bits, quant_m)
            self._store(st, "v", v, self.v_bits, quant_v)
        else:  # v first: m is normalized by exactly the value that load will see
            self._store(st, "v", v, self.v_bits, quant_v)
            stored_v = self._load(st, "v", v.shape, self.v_bits, dequant_v)
            self._store(st, "m", m / (stored_v.sqrt() + eps), self.m_bits, quant_m)

    def _load_mv(self, st, shape, eps):
        v = self._load(st, "v", shape, self.v_bits, dequant_v)
        m = self._load(st, "m", shape, self.m_bits, dequant_m)
        if self.norm_state:
            m = m * (v.sqrt() + eps)
        return m, v

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if self.gen is None:
                    self.gen = torch.Generator(device=p.device).manual_seed(self.seed)
                st, g = self.state[p], p.grad
                if not st:
                    st["step"] = torch.tensor(0.0)
                    self._store_mv(st, torch.zeros_like(p), torch.zeros_like(p), eps)
                st["step"] += 1
                t = st["step"].item()
                m, v = self._load_mv(st, p.shape, eps)
                p.mul_(1 - lr * wd)
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                denom = (v.sqrt() / math.sqrt(1 - b2 ** t)).add_(eps)
                p.addcdiv_(m, denom, value=-lr / (1 - b1 ** t))
                self._store_mv(st, m, v, eps)
                if self.shadow is not None:
                    if p not in self.shadow:
                        self.shadow[p] = (torch.zeros_like(p), torch.zeros_like(p))
                    sm, sv = self.shadow[p]
                    sm.mul_(b1).add_(g, alpha=1 - b1)
                    sv.mul_(b2).addcmul_(g, g, value=1 - b2)

    @torch.no_grad()
    def shadow_error(self):
        """Stored (decoded) state against the fp32 shadow, over all params:
        err = sum|q - s| / sum|s|, bias = sum(q - s) / sum|s|."""
        eps = self.param_groups[0]["eps"]
        sums = torch.zeros(2, 3, dtype=torch.float64)
        for p, shadow in self.shadow.items():
            for i, (q, ref) in enumerate(zip(self._load_mv(self.state[p], p.shape, eps), shadow)):
                d = q.double() - ref.double()
                sums[i] += torch.stack((d.abs().sum(), d.sum(), ref.double().abs().sum())).cpu()
        (me, mb, mn), (ve, vb, vn) = sums.tolist()
        return dict(m_err=me / mn, m_bias=mb / mn, v_err=ve / vn, v_bias=vb / vn)


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, betas=(0.9, 0.99)):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, betas=betas))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st, g = self.state[p], p.grad
                if not st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                p.mul_(1 - lr * wd)
                p.add_(torch.sign(m * b1 + g * (1 - b1)), alpha=-lr)
                m.mul_(b2).add_(g, alpha=1 - b2)


def make_opt(name, params, lr, m_bits, v_bits, seed, qblock=0, norm_state=False):
    if name == "lion":
        return Lion(params, lr, WEIGHT_DECAY)
    if name == "qadam":
        return QAdam(params, lr, WEIGHT_DECAY, m_bits, v_bits, seed, qblock=qblock, norm_state=norm_state)
    return torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)


def state_bytes(opt):
    return sum(t.numel() * t.element_size() for st in opt.state.values() for t in st.values())


def lr_at(lr, step, sched="const", total=0):
    """step is 0-based. Warmup lr*(step+1)/WARMUP; then constant, or linear down to 0 at step total-1."""
    if sched == "linear" and step + 1 > WARMUP:
        return lr * (total - step - 1) / (total - WARMUP)
    return lr * min(1.0, (step + 1) / WARMUP)


def check_schedule(lr, total):
    at = lambda i: lr_at(lr, i, "linear", total)
    assert math.isclose(at(0), lr / WARMUP) and math.isclose(at(WARMUP - 1), lr)
    assert math.isclose(at(WARMUP), lr * (total - WARMUP - 1) / (total - WARMUP))
    assert at(total - 1) == 0 and all(at(i) >= at(i + 1) for i in range(WARMUP - 1, total - 1))
    print(f"self-check ok: linear lr at step 0 {at(0):g}, step 99 {at(WARMUP - 1):g}, step 100 {at(WARMUP):g}, "
          f"step {total - 1} {at(total - 1):g}", flush=True)


def train_step(model, opt, x, y, lr):
    for g in opt.param_groups:
        g["lr"] = lr
    loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    opt.step()
    return loss.item()


def check_quant(device):
    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(64, device=device) * torch.logspace(-3, 0, 64, device=device)
    y = torch.randn(300, device=device) * torch.logspace(-3, 0, 300, device=device)  # 300: last block is padded
    y[128:256] = 0  # an all-zero block (scale 0)
    n = 20000
    for blocked, value_m in ((False, x), (True, to_blocks(y, 128))):
        for bits in (4, 8):
            top_m, top_v = 2 ** (bits - 1) - 1, 2 ** bits - 1
            for value, quant, dequant in ((value_m, quant_m, dequant_m), (value_m * value_m, quant_v, dequant_v)):
                code, s = quant(value, bits, gen, blocked)
                if bits == 4:
                    assert torch.equal(unpack4(pack4(code), code.shape), code)
                back = dequant(code, s, bits)
                if quant is quant_m:  # error below one linear step of that block's scale
                    gap = (s / top_m).expand_as(value)
                    inside = torch.ones_like(value, dtype=torch.bool)
                else:  # error below one level ratio, for values inside the grid
                    gap = value * (2 ** (V_RANGE / top_v) - 1)
                    inside = (value >= v_level(torch.zeros((), device=device), s, bits)) & (value > 0)
                    assert inside.sum() >= 40 and (back > 0)[value > 0].all()
                assert (back[value.abs().sum(-1) == 0] == 0).all() if blocked else True
                assert ((back - value).abs()[inside] <= gap[inside] * 1.001).all()
                mean = dequant(*quant(value.expand(n, *value.shape), bits, gen, blocked), bits).double().mean(0)
                # stochastic rounding is unbiased: the mean is within 5 standard errors (sd <= gap / 2)
                assert ((mean - value).abs()[inside] <= 5 * gap[inside] / 2 / math.sqrt(n) + 1e-7).all()
    print("self-check ok: m/v round trip within one level, stochastic rounding unbiased "
          "(4, 8 bits; per tensor and per block of 128)", flush=True)


def check_norm_state(device):
    """m / sqrt(v) storage: restoring with the stored v is within one step of the stored ratio."""
    g = torch.Generator().manual_seed(0)
    m = (torch.randn(300, generator=g) * 1e-2).to(device)
    v = (torch.rand(300, generator=g) * 1e-3 + 1e-5).to(device)
    for qblock in (0, 128):
        for bits in (4, 8, 32):
            opt = QAdam([torch.zeros(1, device=device)], 1e-3, 0, bits, bits, qblock=qblock, norm_state=True)
            opt.gen = torch.Generator(device=device).manual_seed(0)
            st = {}
            opt._store_mv(st, m.clone(), v.clone(), 1e-8)
            back_m, back_v = opt._load_mv(st, m.shape, 1e-8)
            if bits == 32:
                assert torch.allclose(back_m, m, rtol=1e-6, atol=0)
                continue
            s = st["m_scale"]
            if qblock:
                s = s.expand(-1, qblock).flatten()[:300]
            step = s / (2 ** (bits - 1) - 1) * (back_v.sqrt() + 1e-8)
            assert ((back_m - m).abs() <= step * 1.001).all()
    print("self-check ok: norm_state round trip within one level of m/sqrt(stored v)", flush=True)


def check_qadam32(device, data, vocab, lr, sched, total):
    """20 steps of qadam 32/32 (qblock off/on x norm_state off/on) against torch AdamW, same init and batches."""
    torch.manual_seed(SEED)
    base = GPT(vocab, "dense").to(device)
    runs = {}
    for key in ("adamw", (0, False), (128, False), (0, True), (128, True)):
        model = copy.deepcopy(base)
        assert model.head.weight is model.tok.weight
        if key == "adamw":
            opt = make_opt("adamw", model.parameters(), lr, 32, 32, SEED)
        else:
            opt = make_opt("qadam", model.parameters(), lr, 32, 32, SEED, *key)
        gen = torch.Generator().manual_seed(SEED)
        runs[key] = [train_step(model, opt, *(t.to(device) for t in get_batch(data, gen)),
                                lr_at(lr, i, sched, total)) for i in range(20)]
    for key in list(runs)[1:]:
        diff = max(abs(a - b) for a, b in zip(runs["adamw"], runs[key]))
        assert diff < QADAM_TOL, (key, diff)
        print(f"self-check ok: qadam 32/32 qblock {key[0]} norm_state {int(key[1])} vs AdamW, 20 steps, "
              f"max |loss diff| {diff:.2e} < {QADAM_TOL:g}", flush=True)


def check_attention(device):
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(2, 12, 16, generator=g).to(device)
    qb, kb = binarize(q), binarize(k)
    hamming = (qb[:, None, :] != kb[None, :, :]).sum(-1)
    assert torch.equal(qb @ kb.T, (16 - 2 * hamming).float())
    eye = torch.eye(12, device=device)  # with v = identity the output is the weight matrix
    for binary in (False, True):
        for window in (0, 1, 3, 8):
            for topk in (0, 1, 2, 5) if binary else (0,):
                w = attend(q, k, eye, binary, window, topk)
                assert torch.allclose(w.sum(-1), torch.ones(12, device=device))
                assert (w.triu(1) == 0).all()
                if window:
                    assert ((w != 0).sum(-1) <= window).all()
                    assert (w.tril(-window) == 0).all()
                if topk:
                    assert ((w != 0).sum(-1) <= topk).all()
    print("self-check ok: binary score = D - 2*hamming, window/causal mask, top-k count", flush=True)


class Block(nn.Module):
    def __init__(self, linear, attn=None):
        super().__init__()
        self.attn = attn  # None = original attention; else kwargs for attend()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD, bias=False)
        self.proj = nn.Linear(N_EMBD, N_EMBD, bias=False)
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.fc1 = linear(N_EMBD, 4 * N_EMBD, bias=False)
        self.fc2 = linear(4 * N_EMBD, N_EMBD, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2)
                   for t in self.qkv(self.ln1(x)).split(C, dim=2))
        if self.attn is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = attend(q, k, v, **self.attn)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, vocab, ffn, attn=None):
        super().__init__()
        linear = BitLinear if ffn == "ternary" else nn.Linear
        self.tok = nn.Embedding(vocab, N_EMBD)
        self.pos = nn.Embedding(BLOCK, N_EMBD)
        self.blocks = nn.Sequential(*(Block(linear, attn) for _ in range(N_LAYER)))
        self.ln = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab, bias=False)
        self.apply(self._init)
        self.head.weight = self.tok.weight

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x, y):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        logits = self.head(self.ln(self.blocks(h)))
        return F.cross_entropy(logits.flatten(0, 1), y.flatten())


def load_data():
    if not os.path.exists(DATA):
        os.makedirs(os.path.dirname(DATA), exist_ok=True)
        urllib.request.urlretrieve(URL, DATA + ".part")
        os.replace(DATA + ".part", DATA)
    with open(DATA, encoding="utf-8") as f:
        text = f.read()
    stoi = {c: i for i, c in enumerate(sorted(set(text)))}
    ids = torch.tensor([stoi[c] for c in text])
    n = int(0.9 * len(ids))
    return ids[:n], ids[n:], len(stoi)


def get_batch(data, gen):
    ix = torch.randint(len(data) - BLOCK - 1, (BATCH,), generator=gen).tolist()
    return (torch.stack([data[i:i + BLOCK] for i in ix]),
            torch.stack([data[i + 1:i + BLOCK + 1] for i in ix]))


@torch.no_grad()
def evaluate(model, batches, amp):
    model.eval()
    with amp():
        loss = sum(model(x, y).item() for x, y in batches) / len(batches)
    model.train()
    return loss


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def write_results(out):
    folder = os.path.join(out, "runs_gpu")
    groups = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json"):
            with open(os.path.join(folder, name)) as f:
                r = json.load(f)
            c = r["config"]
            key = (c["steps"], c["ffn"], c["attn"] or "-", c["window"], c["topk"], c["block"],
                   c["batch"], c["device"], c["dtype"], c["minutes"])
            groups.setdefault(key, []).append(r)
    md = ["# results: gpu/cpu runs", ""]
    if groups:
        c = next(iter(groups.values()))[0]["config"]
        md += [f'torch={c["torch"]}, cpu={c["cpu"]}, cpu threads={c["threads"]}, gpu={c["gpu"]}',
               f'--seed drives init and training batches; the {c["eval_batches"]} val batches are fixed (seed {SEED + 1}).',
               "val bits/char = last val loss / ln 2, mean over seeds; std = sample std (n-1). "
               "window 0 = full block.",
               "ms/step (first 5 steps excluded), tok/s and VRAM (torch.cuda.max_memory_allocated, MiB) "
               "are means over seeds.", ""]
    mean = statistics.fmean
    for steps in sorted({k[0] for k in groups}):
        rows = []
        for key in sorted((k for k in groups if k[0] == steps), key=str):
            _, ffn, attn, window, topk, block, batch, device, dtype, minutes = key
            rs = sorted(groups[key], key=lambda r: r["config"]["seed"])
            bpc = [r["log"][-1]["val"] / math.log(2) for r in rs]
            vram = [r["vram_mib"] for r in rs if r["vram_mib"] is not None]
            rows.append([attn, window, block, f"{mean(bpc):.4f}",
                         f"{statistics.stdev(bpc):.4f}" if len(bpc) > 1 else "-",
                         f'{mean(r["ms_step"] for r in rs):.1f}', f"{mean(vram):.0f}" if vram else "-",
                         ffn, topk, device, dtype, batch, f'{mean(r["tok_s"] for r in rs):.0f}',
                         " ".join(str(r["config"]["seed"]) for r in rs)])
        md += [f"## steps={steps}" if steps else "## time-budget runs", "", table(
            ["attn", "window", "block", "val bits/char mean", "std", "ms/step", "VRAM MiB",
             "ffn", "topk", "device", "dtype", "batch", "tok/s", "seeds"], rows)]
    with open(os.path.join(out, "results_gpu.md"), "w") as f:
        f.write("\n".join(md))


def write_results_opt(out):
    folder = os.path.join(out, "runs_opt")
    runs = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json"):
            with open(os.path.join(folder, name)) as f:
                runs.append(json.load(f))
    kinds = {}
    for r in runs:
        c = r["config"]
        kinds.setdefault((c["opt"], str(c["m_bits"]), str(c["v_bits"])), []).append(r)
    order = {"adamw": 0, "lion": 1, "qadam": 2}
    keys = sorted(kinds, key=lambda k: (order[k[0]], -int(k[1])))
    search = {k: {r["config"]["lr"]: r for r in kinds[k]
                  if r["config"]["steps"] == SEARCH_STEPS and r["config"]["seed"] == SEED} for k in keys}
    best = best_lrs(runs)
    lrs = sorted({lr for s in search.values() for lr in s})
    search_rows = []
    for k in keys:
        cells = []
        for lr in lrs:
            r = search[k].get(lr)
            if r is None:
                cells.append("-")
            else:
                cells.append("FAIL" if r["failed"] else f'{r["log"][-1]["val"]:.4f}' + (" *" if best.get(k) == lr else ""))
        search_rows.append([*k, *cells])
    main_rows = []
    for k in keys:
        rs = sorted((r for r in kinds[k] if r["config"]["steps"] == MAIN_STEPS and r["config"]["lr"] == best.get(k)),
                    key=lambda r: r["config"]["seed"])
        if not rs:
            continue
        ok = [r for r in rs if not r["failed"]]
        bpc = [r["log"][-1]["val"] / math.log(2) for r in ok]
        main_rows.append([*k, f"{best[k]:g}",
                          f"{statistics.fmean(bpc):.4f}" if bpc else "FAIL",
                          f"{statistics.stdev(bpc):.4f}" if len(bpc) > 1 else "-",
                          f'{statistics.fmean(r["state_bytes_per_param"] for r in rs):.4f}',
                          f'{statistics.fmean(r["ms_step"] for r in rs):.1f}',
                          " ".join(str(r["config"]["seed"]) + ("(FAIL)" if r["failed"] else "") for r in rs)])
    md = ["# results: optimizer state", ""]
    if runs:
        c = runs[0]["config"]
        md += [f'torch={c["torch"]}, gpu={c["gpu"]}, attn dense, ffn dense, block {c["block"]}, batch {c["batch"]}, '
               f'{c["dtype"]}, params={c["params"]}',
               f"- schedule: lr * min(1, step/{WARMUP}) (linear warmup, then constant); weight decay {WEIGHT_DECAY} "
               f"(decoupled, all params); grad norm clip {CLIP}",
               "- adamw: torch.optim.AdamW, betas (0.9, 0.999), eps 1e-8",
               "- lion: p *= 1-lr*wd; p -= lr*sign(0.9*m + 0.1*g); then m = 0.99*m + 0.01*g; m in fp32",
               "- qadam: AdamW update, betas (0.9, 0.999), eps 1e-8; state decoded to fp32, updated, re-quantized every step; "
               "32 bits = fp32, no quantization",
               "- qadam m: sign bit + (m_bits-1)-bit linear magnitude, scale = max |m| per tensor (fp32 scalar)",
               f"- qadam v: 2^v_bits log-spaced levels from max v per tensor (fp32 scalar) down {V_RANGE} octaves; "
               "no zero level, smaller values are raised to the lowest level",
               "- rounding: stochastic between the two neighbouring levels, linear in value; torch.Generator on the GPU seeded with --seed",
               "- storage: 8-bit codes one uint8 each, 4-bit codes packed two per uint8",
               "- state bytes/param: numel*element_size of every tensor in opt.state (codes, scales, step counters) / params",
               f"- FAIL: non-finite train loss, or final val loss above ln(vocab) = {math.log(c['vocab']):.4f}",
               f"- val: {c['eval_batches']} fixed batches (seed {SEED + 1}), used both to pick lr and to report; "
               "std = sample std (n-1); ms/step excludes the first 5 steps", ""]
    md += [f"## main: {MAIN_STEPS} steps at the best lr", "",
           table(["opt", "m_bits", "v_bits", "best lr", "val bits/char mean", "std", "optimizer state bytes/param",
                  "ms/step", "seeds"], main_rows),
           f"## lr search: seed {SEED}, {SEARCH_STEPS} steps, val loss (nats), * = chosen", "",
           table(["opt", "m_bits", "v_bits", *(f"lr {lr:g}" for lr in lrs)], search_rows)]
    with open(os.path.join(out, "results_opt.md"), "w") as f:
        f.write("\n".join(md))


def best_lrs(runs):
    """(opt, m_bits, v_bits) -> search lr with the lowest final val loss among runs that did not fail."""
    best = {}
    for r in runs:
        c = r["config"]
        if c["steps"] == SEARCH_STEPS and c["seed"] == SEED and not r["failed"]:
            k = (c["opt"], str(c["m_bits"]), str(c["v_bits"]))
            if k not in best or r["log"][-1]["val"] < best[k][0]:
                best[k] = (r["log"][-1]["val"], c["lr"])
    return {k: lr for k, (_, lr) in best.items()}


def opt2_key(c):
    return (c["opt"], c["m_bits"], c["v_bits"], c["qblock"], c["norm_state"])


def load_opt2(out):
    folder = os.path.join(out, "runs_opt2")
    runs = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json"):
            with open(os.path.join(folder, name)) as f:
                runs.append(json.load(f))
    return runs


def best_lrs2(runs):
    """config key -> search lr with the lowest final selection-set loss among runs that did not fail."""
    best = {}
    for r in runs:
        c = r["config"]
        if not c["diag"] and c["steps"] == SEARCH_STEPS and c["seed"] == SEED and not r["failed"]:
            k, loss = opt2_key(c), r["log"][-1]["val_sel"]
            if k not in best or loss < best[k][0]:
                best[k] = (loss, c["lr"])
    return {k: lr for k, (_, lr) in best.items()}


def write_results_opt2(out):
    runs = load_opt2(out)
    normal = [r for r in runs if not r["config"]["diag"]]
    keys = sorted({opt2_key(r["config"]) for r in runs}, key=lambda k: (OPT2.get(k, "z"), str(k)))
    label = {k: OPT2.get(k, str(k)) for k in keys}
    search = {k: {r["config"]["lr"]: r for r in normal if opt2_key(r["config"]) == k
                  and r["config"]["steps"] == SEARCH_STEPS and r["config"]["seed"] == SEED} for k in keys}
    best = best_lrs2(runs)
    edge = {k: " (grid edge)" if k in best and best[k] in (min(search[k]), max(search[k])) else "" for k in keys}
    lrs = sorted({lr for s in search.values() for lr in s})
    search_rows = []
    for k in keys:
        cells = []
        for lr in lrs:
            r = search[k].get(lr)
            if r is None:
                cells.append("-")
            elif r["failed"]:
                cells.append("FAIL")
            else:
                cells.append(f'{r["log"][-1]["val_sel"]:.4f}' + (" *" + edge[k] if best.get(k) == lr else ""))
        search_rows.append([label[k], *cells])
    main = {k: sorted((r for r in normal if opt2_key(r["config"]) == k and r["config"]["steps"] == MAIN_STEPS
                       and r["config"]["lr"] == best.get(k)), key=lambda r: r["config"]["seed"]) for k in keys}
    bpc = {k: {r["config"]["seed"]: r["log"][-1]["val"] / math.log(2) for r in rs if not r["failed"]}
           for k, rs in main.items()}
    size = {k: statistics.fmean(r["state_bytes_per_param"] for r in rs) for k, rs in main.items() if rs}
    base = ("adamw", 32, 32, 0, False)
    ref = bpc.get(base, {})
    mean, std = statistics.fmean, statistics.stdev
    main_rows = []
    for k in keys:
        if not main[k]:
            continue
        own = list(bpc[k].values())
        diffs = [bpc[k][s] - ref[s] for s in sorted(set(bpc[k]) & set(ref))]
        ratio = size[k] / size[base] if base in size else None
        yes = lambda b: "yes" if b else "no"
        other = k != base
        main_rows.append([
            label[k], f"{best[k]:g}{edge[k]}",
            f"{mean(own):.4f}" if own else "FAIL", f"{std(own):.4f}" if len(own) > 1 else "-",
            f"{mean(diffs):+.4f} ± {std(diffs):.4f}" if other and len(diffs) > 1 else "-",
            f"{ratio:.6f}" if ratio else "-", f"{size[k]:.4f}",
            f'{mean(r["ms_step"] for r in main[k]):.1f}',
            yes(abs(mean(own) - mean(ref.values())) <= std(ref.values())) if other and own and len(ref) > 1 else "-",
            yes(ratio <= 1 / 4) if other and ratio else "-",
            " ".join(str(r["config"]["seed"]) + ("(FAIL)" if r["failed"] else "") for r in main[k])])
    diag_rows = [[label[opt2_key(r["config"])], f'{r["config"]["lr"]:g}', e["step"], f'{e["lr"]:.3g}',
                  *(f"{e['diag'][n]:.4g}" for n in ("m_err", "m_bias", "v_err", "v_bias"))]
                 for r in sorted((r for r in runs if r["config"]["diag"]), key=lambda r: label[opt2_key(r["config"])])
                 for e in r["log"]]
    md = ["# results: optimizer state, round 2", ""]
    if runs:
        c = runs[0]["config"]
        md += [f'torch={c["torch"]}, gpu={c["gpu"]}, attn dense, ffn dense, block {c["block"]}, batch {c["batch"]}, '
               f'{c["dtype"]}, params={c["params"]}, weight decay {WEIGHT_DECAY} (decoupled), grad norm clip {CLIP}',
               f"- lr_sched linear (k = step number from 1, T = --steps): lr*k/{WARMUP} for k <= {WARMUP}, then "
               f"lr*(T-k)/(T-{WARMUP}); 0 at k = T",
               "- adamw: torch.optim.AdamW, betas (0.9, 0.999), eps 1e-8",
               "- qadam: AdamW update; state decoded to fp32, updated, re-quantized every step; "
               "m = sign + (m_bits-1)-bit linear magnitude of max |m|; v = 2^v_bits log levels over "
               f"{V_RANGE} octaves below max v, no zero level; stochastic rounding (GPU generator seeded with --seed)",
               "- qbl B: B = 0 one fp32 scale per tensor, B = 128 one per 128 consecutive values of the flattened "
               "tensor (last block zero-padded), for both m and v",
               "- norm_state: v is quantized first and decoded to v'; u = m / (sqrt(v') + 1e-8) is quantized with "
               "the m scheme (qbl applies to u); load gives m = u' * (sqrt(v') + 1e-8)",
               "- storage: 8-bit codes one uint8 each, 4-bit codes two per uint8; state bytes/param = "
               "numel*element_size of every tensor in opt.state (codes, scales, step counters) / params",
               f"- val: two sets of {c['eval_batches']} fixed batches; seed {SELECT_SEED} picks lr, "
               f"seed {SEED + 1} is reported. FAIL: non-finite train loss, or final reported val loss above "
               f"ln(vocab) = {math.log(c['vocab']):.4f}",
               "- std = sample std (n-1); diff = config - adamw bits/char, paired by seed; "
               "memory ratio = config bytes / adamw bytes (4x smaller: ratio <= 0.25); criteria are computed from unrounded values; "
               "ms/step excludes the first 5 steps", ""]
    md += [f"## main: {MAIN_STEPS} steps at the best lr", "",
           table(["config", "best lr", "val bits/char mean", "std", "diff vs adamw by seed, mean ± std",
                  "memory ratio (config / adamw)", "state bytes/param", "ms/step",
                  "abs mean diff <= adamw std", "memory >= 4x smaller", "seeds"], main_rows),
           f"## lr search: seed {SEED}, {SEARCH_STEPS} steps, selection-set (seed {SELECT_SEED}) val loss (nats), "
           "* = chosen", "",
           table(["config", *(f"lr {lr:g}" for lr in lrs)], search_rows),
           f"## state error against an fp32 shadow: seed {SEED}, 500-step run at the best lr (linear decay over 500)",
           "",
           "Shadow m, v follow the same recursion on the same (clipped) gradients, never quantized. "
           "err = sum|q - s| / sum|s|, bias = sum(q - s) / sum|s| over all params; q = decoded stored state.", "",
           table(["config", "best lr", "step", "lr at step", "m err", "m bias", "v err", "v bias"], diag_rows)]
    with open(os.path.join(out, "results_opt2.md"), "w") as f:
        f.write("\n".join(md))


def main():
    global BLOCK, BATCH
    p = argparse.ArgumentParser()
    p.add_argument("--ffn", choices=["dense", "ternary"], default="dense")
    p.add_argument("--attn", choices=["dense", "binary"], help="attention experiment; needs --steps")
    p.add_argument("--window", type=int, default=0, help="sliding window incl. current token, 0 = full")
    p.add_argument("--topk", type=int, default=0, help="binary only, 0 = all in window")
    p.add_argument("--block", type=int, default=BLOCK)
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=SEED, help="init and training batches; val batches stay fixed")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--minutes", type=float, default=10, help="training time budget (eval excluded)")
    p.add_argument("--steps", type=int, default=0, help="max steps, 0 = no limit")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--out", default=".")
    p.add_argument("--opt", choices=["adamw", "lion", "qadam"], help="optimizer experiment; needs --steps")
    p.add_argument("--lr", type=float, help=f"--opt only, default {LR}")
    p.add_argument("--m_bits", type=int, choices=[4, 8, 32], help="qadam only, default 8")
    p.add_argument("--v_bits", type=int, choices=[4, 8, 32], help="qadam only, default 8")
    p.add_argument("--lr_sched", choices=["const", "linear"], default="const", help="--opt only")
    p.add_argument("--qblock", type=int, default=0, help="qadam only: values per scale, 0 = per tensor")
    p.add_argument("--norm_state", action="store_true", help="qadam only: store m/sqrt(v) instead of m")
    p.add_argument("--diag", action="store_true", help="qadam only: log state error against an fp32 shadow")
    args = p.parse_args()
    if args.opt != "qadam" and (args.m_bits or args.v_bits):
        p.error("--m_bits/--v_bits need --opt qadam")
    if args.opt != "qadam" and (args.qblock or args.norm_state or args.diag):
        p.error("--qblock/--norm_state/--diag need --opt qadam")
    if args.qblock < 0:
        p.error("--qblock must be >= 0")
    if args.lr_sched == "linear" and (args.opt is None or args.steps <= WARMUP):
        p.error(f"--lr_sched linear needs --opt and --steps > {WARMUP}")
    if args.lr is not None and (args.opt is None or args.lr <= 0):
        p.error("--lr needs --opt and must be > 0")
    if args.opt:
        fixed = (args.ffn, args.attn or "dense", args.window, args.topk, args.block, args.batch, args.device, args.dtype)
        if fixed != ("dense", "dense", 0, 0, 128, 16, "cuda", "fp32"):
            p.error("--opt runs are fixed to ffn dense, attn dense, block 128, batch 16, cuda, fp32")
        if args.steps <= 0:
            p.error("--opt needs --steps")
    if args.attn is None and (args.window or args.topk or args.block != BLOCK):
        p.error("--window/--topk/--block need --attn")
    if args.attn and args.steps <= 0:
        p.error("--attn needs --steps")
    if args.topk and args.attn != "binary":
        p.error("--topk needs --attn binary")
    if min(args.window, args.topk) < 0 or min(args.block, args.batch) < 1:
        p.error("--window/--topk must be >= 0, --block/--batch >= 1")
    cuda = torch.cuda.is_available()
    gpu = None
    if cuda:
        props = torch.cuda.get_device_properties(0)
        gpu = f"{props.name} ({props.total_memory / 2**30:.2f} GiB)"
    print(f"cuda available: {cuda}, gpu: {gpu}, bf16: {cuda and torch.cuda.is_bf16_supported()}", flush=True)
    if args.device == "cuda" and not cuda:
        p.error("--device cuda but CUDA is not available")
    device = torch.device(args.device)
    on_gpu = args.device == "cuda"

    def amp():
        return torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.dtype == "bf16")

    BLOCK, BATCH = args.block, args.batch
    attn = None
    if args.attn:
        args.minutes = 0  # fixed step count, no time budget
        attn = dict(binary=args.attn == "binary", window=args.window, topk=args.topk)
        check_attention(device)
    lr, m_bits, v_bits = LR, None, None
    if args.opt:
        args.minutes = 0
        lr = args.lr or LR
        m_bits, v_bits = {"adamw": (32, 32), "lion": (32, "-"),
                          "qadam": (args.m_bits or 8, args.v_bits or 8)}[args.opt]
    budget = args.minutes * 60 if args.minutes else math.inf
    run_name = (f"{args.ffn}_{args.attn or 'sdpa'}_w{args.window}_k{args.topk}_b{args.block}"
                f"_bs{args.batch}_{args.device}_{args.dtype}_s{args.seed}_n{args.steps}"
                + (f"_m{args.minutes:g}" if args.minutes else ""))
    results_dir = "runs_gpu"
    if args.opt:
        results_dir = "runs_opt"
        run_name = f"{args.opt}_m{m_bits}_v{v_bits}_lr{lr:g}_s{args.seed}_n{args.steps}".replace("_v-", "")
    opt2 = bool(args.lr_sched == "linear" or args.qblock or args.norm_state or args.diag)
    if opt2:
        results_dir = "runs_opt2"
        run_name = (f"{args.opt}_m{m_bits}_v{v_bits}_qb{args.qblock}_ns{int(args.norm_state)}_{args.lr_sched}"
                    f"_lr{lr:g}_s{args.seed}_n{args.steps}" + ("_diag" if args.diag else "")).replace("_v-", "")
    torch.set_num_threads(THREADS)
    train_data, val_data, vocab = load_data()
    if args.opt == "qadam":  # before seeding: the checks must not change the run's RNG
        check_quant(device)
        check_norm_state(device)
        check_qadam32(device, train_data, vocab, lr, args.lr_sched, args.steps)
    if args.lr_sched == "linear":
        check_schedule(lr, args.steps)
    torch.manual_seed(args.seed)
    train_gen = torch.Generator().manual_seed(args.seed)
    val_gen = torch.Generator().manual_seed(SEED + 1)
    val_batches = [tuple(t.to(device) for t in get_batch(val_data, val_gen)) for _ in range(EVAL_BATCHES)]

    sel_batches = None
    if opt2:
        sel_gen = torch.Generator().manual_seed(SELECT_SEED)
        sel_batches = [tuple(t.to(device) for t in get_batch(val_data, sel_gen)) for _ in range(EVAL_BATCHES)]

    model = GPT(vocab, args.ffn, attn)  # built on CPU: same init on every device
    n_params = sum(x.numel() for x in model.parameters())
    n_ffn = sum(x.numel() for b in model.blocks for m in (b.fc1, b.fc2) for x in m.parameters())
    assert 10e6 <= n_params <= 20e6, n_params
    model.to(device)
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    opt = make_opt(args.opt or "adamw", model.parameters(), lr, m_bits, v_bits, args.seed,
                   args.qblock, args.norm_state)
    if args.diag:
        opt.shadow = {}
    config = dict(ffn=args.ffn, params=n_params, ffn_params=n_ffn, batch=BATCH, block=BLOCK,
                  layers=N_LAYER, heads=N_HEAD, embd=N_EMBD, lr=lr, warmup=WARMUP,
                  seed=args.seed, device=args.device, dtype=args.dtype, gpu=gpu, threads=THREADS, minutes=args.minutes, eval_batches=EVAL_BATCHES,
                  log_every=args.log_every, torch=torch.__version__, cpu=cpu_name(),
                  attn=args.attn, window=args.window, topk=args.topk, steps=args.steps)
    if args.attn:
        per_token = N_LAYER * N_HEAD * (N_EMBD // N_HEAD) * ((1 if args.attn == "binary" else 32) + 32)
        config.update(kv_bits_per_token=per_token,
                      window_kv_bits=(args.window or args.block) * per_token)
    if args.opt:
        config.update(opt=args.opt, m_bits=m_bits, v_bits=v_bits, vocab=vocab)
    if opt2:
        config.update(lr_sched=args.lr_sched, qblock=args.qblock, norm_state=args.norm_state, diag=args.diag)
    print(config, flush=True)
    os.makedirs(os.path.join(args.out, results_dir), exist_ok=True)

    log, losses, interval, timed = [], [], [], []
    step, train_time, next_minute = 0, 0.0, 1
    while True:
        t0 = time.perf_counter()
        x, y = (t.to(device) for t in get_batch(train_data, train_gen))
        for g in opt.param_groups:
            g["lr"] = lr_at(lr, step, args.lr_sched, args.steps)
        with amp():
            loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        if on_gpu:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        step += 1
        train_time += dt
        losses.append(loss.item())
        diverged = args.opt is not None and not math.isfinite(losses[-1])
        if step > SKIP_TIMING:
            interval.append(dt)
            timed.append(dt)

        if step == 1 and args.ffn == "ternary":  # self-check
            m = model.blocks[0].fc1
            q, _ = m.ternary()
            assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}
            assert m.weight.grad.abs().sum() > 0
            print("self-check ok: weights in {-1,0,1}, latent grad non-zero", flush=True)

        done = diverged or train_time >= budget or (args.steps and step >= args.steps)
        if args.opt and step == 1:
            per_param = state_bytes(opt) / n_params
            print(f"optimizer state: {state_bytes(opt)} bytes, {per_param:.4f} bytes/param", flush=True)
        minute = 0
        while train_time >= next_minute * 60:
            minute, next_minute = next_minute, next_minute + 1
        if step % args.log_every == 0 or minute or done:
            ms = 1000 * sum(interval) / len(interval) if interval else 1000 * dt
            e = dict(step=step, time_s=train_time, minute=minute,
                     train=sum(losses[-args.log_every:]) / len(losses[-args.log_every:]), val=evaluate(model, val_batches, amp),
                     ms_step=ms, tok_s=BATCH * BLOCK / ms * 1000)
            if opt2:
                e.update(val_sel=evaluate(model, sel_batches, amp), lr=opt.param_groups[0]["lr"])
            if args.diag:
                e["diag"] = opt.shadow_error()
            log.append(e)
            interval = []
            print(f'step {step} time {train_time:.1f}s train {e["train"]:.4f} val {e["val"]:.4f} '
                  f'ms/step {ms:.1f} tok/s {e["tok_s"]:.0f}'
                  + (f' val_sel {e["val_sel"]:.4f}' if opt2 else '')
                  + (" " + " ".join(f"{k} {v:.4g}" for k, v in e["diag"].items()) if args.diag else ""), flush=True)
            mean_ms = 1000 * sum(timed) / len(timed) if timed else ms
            vram = torch.cuda.max_memory_allocated() / 2**20 if on_gpu else None
            result = dict(config=config, log=log, ms_step=mean_ms, vram_mib=vram,
                          tok_s=BATCH * BLOCK / mean_ms * 1000)
            if args.opt:  # a run still in progress counts as failed until it reaches its last step
                result.update(state_bytes_per_param=per_param,
                              failed=not (done and e["val"] <= math.log(vocab) and not diverged))
            with open(os.path.join(args.out, results_dir, f"{run_name}.json"), "w") as f:
                json.dump(result, f)
        if done:
            break

    (write_results_opt2 if opt2 else write_results_opt if args.opt else write_results)(args.out)
    s = log[-1]
    print(f'summary: ffn {args.ffn} steps {step} time {train_time:.1f}s train {s["train"]:.4f} '
          f'val {s["val"]:.4f} ms/step {mean_ms:.1f} tok/s {BATCH * BLOCK / mean_ms * 1000:.0f}'
          + (f' vram {torch.cuda.max_memory_allocated() / 2**20:.0f}MiB' if on_gpu else '')
          + (f' opt {args.opt} lr {lr:g} failed {result["failed"]}' if args.opt else ''))


if __name__ == "__main__":
    main()
