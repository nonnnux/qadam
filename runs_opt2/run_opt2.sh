#!/bin/bash
# round 2: lr search (seed 1337, 1000 steps), main runs (3000 steps) at each best lr, state-error diagnostics for c and d.
# SEEDS="1337 1338 1339" by default.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/home/skldghk/llm_test/.venv/bin/python}
SEEDS=${SEEDS:-"1337 1338 1339"}
CONFIGS=("adamw 32 32 0 0" "qadam 8 8 0 0" "qadam 4 4 0 0" "qadam 4 4 128 0" "qadam 4 4 0 1" "qadam 4 4 128 1")
run() {  # opt m v qblock norm lr seed steps log_every [diag]
  local extra=() suffix=""
  [ "$1" = qadam ] && extra+=(--m_bits "$2" --v_bits "$3" --qblock "$4")
  [ "$5" = 1 ] && extra+=(--norm_state)
  [ -n "${10}" ] && { extra+=(--diag); suffix=_diag; }
  local tag="$1_m$2_v$3_qb$4_ns$5_linear_lr$6_s$7_n$8$suffix"
  $PY -B -u train.py --opt "$1" "${extra[@]}" --lr_sched linear --lr "$6" --seed "$7" --steps "$8" --attn dense \
    --ffn dense --block 128 --batch 16 --device cuda --dtype fp32 --log-every "$9" > "runs_opt2/$tag.log" 2>&1 \
    || { echo "ERROR $tag"; tail -20 "runs_opt2/$tag.log"; exit 1; }
  echo "$(date +%T) $tag: $(tail -1 "runs_opt2/$tag.log")"
}
best() {  # opt m v qblock norm
  $PY -B -c '
import sys, train
o, m, v, q, n = sys.argv[1:]
print(train.best_lrs2(train.load_opt2(".")).get((o, int(m), int(v), int(q), n == "1"), ""))' "$@"
}
for c in "${CONFIGS[@]}"; do
  for lr in 0.0001 0.0003 0.001 0.003; do run $c "$lr" 1337 1000 250; done
done
for c in "${CONFIGS[@]}"; do
  lr=$(best $c)
  if [ -z "$lr" ]; then echo "$c: every search lr failed"; continue; fi
  for s in $SEEDS; do run $c "$lr" "$s" 3000 250; done
done
for c in "qadam 4 4 0 0" "qadam 4 4 128 0"; do
  lr=$(best $c)
  [ -n "$lr" ] && run $c "$lr" 1337 500 50 diag
done
echo DONE
