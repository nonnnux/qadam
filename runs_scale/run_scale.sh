#!/bin/bash
# larger models on enwik8: lr search (seed 1337, 1000 steps), then 4000-step runs at the best lr per size x config.
# FINAL_SEEDS="1337 1338" by default (3 seeds were estimated at about 165 min total, over the 2 h limit).
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/home/skldghk/llm_test/.venv/bin/python}
FINAL_SEEDS=${FINAL_SEEDS:-"1337 1338"}
SIZES=("8 512 8" "12 768 12")
OUT=${OUT:-.}
mkdir -p "$OUT/runs_scale"
[ "$OUT" = . ] && { $PY -B runs_scale/check_regress.py > runs_scale/check_regress.log 2>&1 || { tail -20 runs_scale/check_regress.log; exit 1; }; }
run() {  # layers embd heads opt lr seed steps log_every
  local extra=() mid=m32_v32_qb0_ns0_oct32_mp1
  [ "$4" = qadam ] && { extra=(--m_bits 4 --v_bits 4 --qblock 64 --v_octaves 8 --m_pow 2); mid=m4_v4_qb64_ns0_oct8_mp2; }
  local tag="enwik8_L$1_E$2_H$3_$4_${mid}_lr$5_s$6_n$7"  # same as the JSON name train.py builds
  $PY -B -u train.py --data enwik8 --n_layer "$1" --n_embd "$2" --n_head "$3" --opt "$4" "${extra[@]}" --opt3 \
    --lr_sched linear --lr "$5" --seed "$6" --steps "$7" --attn dense --ffn dense --block 128 --batch 16 \
    --device cuda --dtype fp32 --log-every "$8" --out "$OUT" > "$OUT/runs_scale/$tag.log" 2>&1 \
    || { echo "ERROR $tag"; tail -20 "$OUT/runs_scale/$tag.log"; exit 1; }
  echo "$(date +%T) $tag: $(tail -1 "$OUT/runs_scale/$tag.log")"
}
if [ -n "$SMOKE" ]; then
  for size in "12 768 12" "8 512 8"; do
    for o in adamw qadam; do run $size $o 0.0005 1337 130 130; done
  done
  exit
fi
for size in "${SIZES[@]}"; do
  for o in adamw qadam; do
    for lr in 0.0002 0.0005 0.001; do run $size $o "$lr" 1337 1000 250; done
  done
done
for s in $FINAL_SEEDS; do
  for size in "${SIZES[@]}"; do
    for o in adamw qadam; do
      read -r layers _ <<< "$size"
      lr=$($PY -B -c 'import sys, train; print(train.best_lr_scale(train.load_scale("."), int(sys.argv[1]), sys.argv[2]) or "")' "$layers" $o)
      [ -n "$lr" ] || { echo "ERROR every search lr failed: $size $o"; exit 1; }
      run $size $o "$lr" "$s" 4000 250
    done
  done
done
$PY -B -c 'import train; train.write_results_scale(".")'
echo DONE
