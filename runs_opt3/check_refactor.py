"""Deterministic mode: qadam 4/4 qbl 128, 20 steps, code before the storage/update-rule split vs train.py now."""
import os
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # must be set before torch starts CUDA
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import train
import train_prerefactor as old

torch.use_deterministic_algorithms(True)
data, _, vocab = train.load_data()


def run(mod):
    torch.manual_seed(mod.SEED)
    model = mod.GPT(vocab, "dense").to("cuda")
    opt = mod.make_opt("qadam", model.parameters(), 1e-3, 4, 4, mod.SEED, 128, False)
    gen = torch.Generator().manual_seed(mod.SEED)
    losses = [mod.train_step(model, opt, *(t.to("cuda") for t in train.get_batch(data, gen)),
                             mod.lr_at(1e-3, i, "linear", 1000)) for i in range(20)]
    return losses, {n: [opt.state[p][n] for p in model.parameters()] for n in ("m", "v", "m_scale", "v_scale")}


(a, sa), (b, sb) = run(old), run(train)
for i, (x, y) in enumerate(zip(a, b)):
    print(f"step {i + 1:2d} before {x!r} after {y!r}")
assert a == b, "losses differ"
assert all(torch.equal(x, y) for n in sa for x, y in zip(sa[n], sb[n])), "optimizer state differs"
print("self-check ok: 20 losses and all state codes/scales identical before and after the refactor")
