"""results_scale2.md from runs_scale2/ (and runs_scale/, read only)."""
import glob, json, math
R = "/home/skldghk/llm_test_3/"
bits = lambda r: r["log"][-1]["val"] / math.log(2)
L = ["# results: scale2 (big model 12 layers / 768 / 12 heads, enwik8, seed 1337)", "",
     "bits/byte = val nats / ln 2 on the report set (20 batches, seed 1338); lr 5e-4, linear decay, batch 16, block 128, fp32.", ""]
# 1
L += ["## 1: per-seed val bits/byte from runs_scale/ (4000 steps, lr 5e-4)", "",
      "| seed | adamw | qadam 4/4 qbl 64 oct 8 mp 2 | qadam - adamw |", "|---|---|---|---|"]
runs = {}
for f in glob.glob(R + "runs_scale/*L12_E768_H12*_n4000.json"):
    r = json.load(open(f)); runs[r["config"]["opt"], r["config"]["seed"]] = bits(r)
for s in sorted({s for _, s in runs}):
    L.append(f"| {s} | {runs['adamw', s]:.4f} | {runs['qadam', s]:.4f} | {runs['qadam', s] - runs['adamw', s]:+.4f} |")
# 2
d = json.load(open(glob.glob(R + "runs_scale2/*_diag.json")[0]))
L += ["", "## 2: --diag, qadam 4/4 qbl 64 oct 8 mp 2, 1000 steps, error against the fp32 shadow",
      "", "m err / v err = sum|stored - shadow| / sum|shadow| over the group's tensors; v clipped = share of v values below the lowest v level "
      "(scale block max * 2^-octaves) of their block, measured on the v written at that step; logged at every 250th step "
      "and at the end of each minute of training time.", ""]
for e in d["log"]:
    L += [f"step {e['step']}", "", "| group | params | m err | v err | v clipped |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['numel']} | {v['m_err']:.4f} | {v['v_err']:.4f} | {v['v_clipped']:.6f} |" for k, v in e["diag_groups"].items()]
    L.append("")
# 3
ref = json.load(open(R + "runs_scale/enwik8_L12_E768_H12_adamw_m32_v32_qb0_ns0_oct32_mp1_lr0.0005_s1337_n4000.json"))
base = json.load(open(R + "runs_scale/enwik8_L12_E768_H12_qadam_m4_v4_qb64_ns0_oct8_mp2_lr0.0005_s1337_n4000.json"))
rows = [("existing combo (4/4, qbl 64, oct 8)", base)]
for name, key in (("a) --v_octaves 12", "oct12"), ("b) --qblock 32", "qb32"), ("c) --v_bits 5 (m 4 bit)", "v5")):
    rows.append((name, json.load(open(glob.glob(R + f"runs_scale2/*{'_v5_' if key == 'v5' else key}*n4000.json")[0]))))
L += ["## 3: variants, 4000 steps; adamw = runs_scale/ seed 1337 run", "",
      "bytes/param counted from the state tensors (codes + scales + one fp32 step counter per parameter tensor, 4 bytes x 52 tensors); "
      f"without the counters: {' / '.join(f'{(r[chr(115)+chr(116)+chr(97)+chr(116)+chr(101)+chr(95)+chr(98)+chr(121)+chr(116)+chr(101)+chr(115)] - 208) / r[chr(99)+chr(111)+chr(110)+chr(102)+chr(105)+chr(103)][chr(112)+chr(97)+chr(114)+chr(97)+chr(109)+chr(115)]:.6f}' for _, r in rows)} (in table order). "
      "Peak VRAM = torch.cuda.max_memory_allocated as in results_scale.md.", "",
      "| config | val bits/byte | diff vs adamw | bytes/param | peak VRAM MiB | ms/step | diff <= 0.005 | bytes/param <= 1.25 |", "|---|---|---|---|---|---|---|---|"]
L.append(f"| adamw | {bits(ref):.4f} | - | {ref['state_bytes_per_param']:.6f} | {ref['vram_mib']:.0f} | {ref['ms_step']:.1f} | - | - |")
for name, r in rows:
    df, bp = bits(r) - bits(ref), r["state_bytes_per_param"]
    L.append(f"| {name} | {bits(r):.4f} | {df:+.4f} | {bp:.6f} | {r['vram_mib']:.0f} | {r['ms_step']:.1f} | {'yes' if df <= 0.005 else 'no'} | {'yes' if bp <= 1.25 else 'no'} |")
open(R + "results_scale2.md", "w").write("\n".join(L) + "\n")
