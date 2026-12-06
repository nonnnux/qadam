"""Deterministic mode: default small model on tiny shakespeare, 20 steps, train.py before task 8 (train_before.py) vs train.py now."""
import os
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # must be set before torch starts CUDA
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import train
import train_before as before

torch.use_deterministic_algorithms(True)
before.DATA = train.DATA  # same input file; each module still runs its own load_data and get_batch


def run(mod, name):
    train_data, val_data, vocab = mod.load_data()
    torch.manual_seed(mod.SEED)
    model = mod.GPT(vocab, "dense").to("cuda")
    kw = {} if name == "adamw" else dict(v_octaves=8, m_pow=2.0)
    bits = (32, 32, 0) if name == "adamw" else (4, 4, 64)
    opt = mod.make_opt(name, model.parameters(), 1e-3, bits[0], bits[1], mod.SEED, bits[2], False, **kw)
    gen = torch.Generator().manual_seed(mod.SEED)
    losses = [mod.train_step(model, opt, *(t.to("cuda") for t in mod.get_batch(train_data, gen)),
                             mod.lr_at(1e-3, i, "linear", 1000)) for i in range(20)]
    val_gen = torch.Generator().manual_seed(mod.SEED + 1)
    losses.append(mod.evaluate(model, [tuple(t.to("cuda") for t in mod.get_batch(val_data, val_gen))],
                               lambda: torch.autocast("cuda", enabled=False)))
    return (train_data, val_data), losses


for name in ("adamw", "qadam"):
    (data_a, a), (data_b, b) = run(before, name), run(train, name)
    assert all(torch.equal(x, y) for x, y in zip(data_a, data_b)), "data differs"
    assert a == b, (name, a, b)
    print(f"self-check ok: {name}{'' if name == 'adamw' else ' 4/4 qbl 64 v_oct 8 m_pow 2'}, default small model: "
          f"data, 20 train losses and 1 val loss identical before and after; loss step 1 {a[0]!r}, step 20 {a[19]!r}, "
          f"val {a[20]!r}")
