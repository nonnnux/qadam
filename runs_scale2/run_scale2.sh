#!/bin/bash
# Big model (12/768/12), enwik8, seed 1337, lr 5e-4, linear decay. Output only to runs_scale2/ (never runs_scale/).
# 1) --diag, 1000 steps; 2) three qadam variants, 4000 steps. The adamw reference is the existing runs_scale/ run.
cd /home/skldghk/llm_test_3 || exit 1
PY=/home/skldghk/llm_test/.venv/bin/python
OUT=${OUT:-.}
COMMON="--data enwik8 --n_layer 12 --n_embd 768 --n_head 12 --opt qadam --opt3 --scale2 --lr_sched linear --lr 0.0005 --seed 1337 --m_bits 4 --m_pow 2 --out $OUT"
run() {  # run TAG ARGS...
  tag=$1; shift
  $PY -B -u train.py $COMMON "$@" > "$OUT/runs_scale2/$tag.log" 2>&1 || { echo "FAIL $tag"; tail -20 "$OUT/runs_scale2/$tag.log"; exit 1; }
  echo "$(date +%T) $tag: $(tail -1 "$OUT/runs_scale2/$tag.log")"
}
mkdir -p "$OUT/runs_scale2"
B=enwik8_L12_E768_H12_qadam_m4
run ${B}_v4_qb64_ns0_oct8_mp2_lr0.0005_s1337_n1000_diag --steps 1000 --log-every 250 --v_bits 4 --qblock 64 --v_octaves 8 --diag
run ${B}_v4_qb64_ns0_oct12_mp2_lr0.0005_s1337_n4000 --steps 4000 --log-every 500 --v_bits 4 --qblock 64 --v_octaves 12
run ${B}_v4_qb32_ns0_oct8_mp2_lr0.0005_s1337_n4000 --steps 4000 --log-every 500 --v_bits 4 --qblock 32 --v_octaves 8
run ${B}_v5_qb64_ns0_oct8_mp2_lr0.0005_s1337_n4000 --steps 4000 --log-every 500 --v_bits 5 --qblock 64 --v_octaves 8
echo DONE
