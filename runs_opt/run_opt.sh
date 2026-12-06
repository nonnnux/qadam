#!/bin/bash
# lr search (seed 1337, 1000 steps), then 3 seeds x 3000 steps at each config's best lr.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/home/skldghk/llm_test/.venv/bin/python}
CONFIGS=("adamw 32 32" "lion 32 -" "qadam 8 8" "qadam 4 4")
run() {  # opt m v lr seed steps
  local bits=() tag="$1_m$2_v$3"
  [ "$1" = qadam ] && bits=(--m_bits "$2" --v_bits "$3")
  [ "$1" = lion ] && tag="lion_m32"
  local log="runs_opt/${tag}_lr$4_s$5_n$6.log"
  $PY -B -u train.py --opt "$1" "${bits[@]}" --lr "$4" --seed "$5" --steps "$6" --attn dense --ffn dense \
    --block 128 --batch 16 --device cuda --dtype fp32 --log-every 250 > "$log" 2>&1 \
    || { echo "ERROR $log"; tail -20 "$log"; exit 1; }
  echo "$(date +%T) $tag lr $4 seed $5: $(tail -1 "$log")"
}
for c in "${CONFIGS[@]}"; do
  read -r o m v <<< "$c"
  lrs="0.0003 0.001 0.003 0.01"
  [ "$o" = lion ] && lrs="0.0001 0.0003 0.001 0.003"
  for lr in $lrs; do run "$o" "$m" "$v" "$lr" 1337 1000; done
done
for c in "${CONFIGS[@]}"; do
  read -r o m v <<< "$c"
  lr=$($PY -B -c '
import glob, json, sys, train
runs = [json.load(open(f)) for f in glob.glob("runs_opt/*.json")]
print(train.best_lrs(runs).get(tuple(sys.argv[1:4]), ""))' "$o" "$m" "$v")
  if [ -z "$lr" ]; then echo "$c: every search lr failed"; continue; fi
  for s in 1337 1338 1339; do run "$o" "$m" "$v" "$lr" "$s" 3000; done
done
echo DONE
