"""Part 1: big model, per-seed val bits/byte of adamw and qadam from runs_scale/ (read only), differences."""
import glob, json, math
rows = {}
for f in glob.glob("/home/skldghk/llm_test_3/runs_scale/*L12_E768_H12*_n4000.json"):
    r = json.load(open(f)); c = r["config"]
    assert not r["failed"] and r["log"][-1]["step"] == 4000
    rows[c["opt"], c["seed"]] = r["log"][-1]["val"] / math.log(2)
seeds = sorted({s for _, s in rows})
lines = ["| seed | adamw val bits/byte | qadam val bits/byte | qadam - adamw |", "|---|---|---|---|"]
for s in seeds:
    a, q = rows["adamw", s], rows["qadam", s]
    lines.append(f"| {s} | {a:.4f} | {q:.4f} | {q - a:+.4f} |")
print("\n".join(lines))
