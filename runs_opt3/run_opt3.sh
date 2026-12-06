#!/bin/bash
# round 3: stage 1 screening, lr search for the combined config, stage 2 final runs, state-error diagnostics.
# FINAL_SEEDS="1337 1338 1339 1340 1341" by default. adamw and d use lr 0.001 (chosen in round 2).
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/home/skldghk/llm_test/.venv/bin/python}
FINAL_SEEDS=${FINAL_SEEDS:-"1337 1338 1339 1340 1341"}
OUT=${OUT:-.}
mkdir -p "$OUT/runs_opt3"
[ "$OUT" = . ] && { $PY -B runs_opt3/check_refactor.py > runs_opt3/check_refactor.log 2>&1 || { tail -20 runs_opt3/check_refactor.log; exit 1; }; }
run() {  # opt qblock v_octaves m_pow lr seed steps log_every [diag]
  local extra=() bits=m32_v32 suffix=""
  [ "$1" = qadam ] && { extra+=(--m_bits 4 --v_bits 4 --qblock "$2" --v_octaves "$3" --m_pow "$4"); bits=m4_v4; }
  [ -n "$9" ] && { extra+=(--diag); suffix=_diag; }
  local tag="$1_${bits}_qb$2_ns0_oct$3_mp$4_lr$5_s$6_n$7$suffix"
  $PY -B -u train.py --opt "$1" "${extra[@]}" --opt3 --lr_sched linear --lr "$5" --seed "$6" --steps "$7" --attn dense \
    --ffn dense --block 128 --batch 16 --device cuda --dtype fp32 --log-every "$8" --out "$OUT" \
    > "$OUT/runs_opt3/$tag.log" 2>&1 || { echo "ERROR $tag"; tail -20 "$OUT/runs_opt3/$tag.log"; exit 1; }
  echo "$(date +%T) $tag: $(tail -1 "$OUT/runs_opt3/$tag.log")"
}
ADAMW="adamw 0 32 1"
BASE="qadam 128 32 1"
SCREEN=("$ADAMW" "$BASE" "qadam 128 8 1" "qadam 128 12 1" "qadam 128 16 1" "qadam 128 32 2" "qadam 32 32 1" "qadam 64 32 1")
if [ -n "$SMOKE" ]; then
  for c in "${SCREEN[@]}"; do run $c 0.001 1337 130 130; done
  exit
fi
for s in 1337 1338; do
  for c in "${SCREEN[@]}"; do run $c 0.001 "$s" 1500 250; done
done
COMBO=$($PY -B -c 'import train; k = train.combo3(train.load_opt3(".")); print(*k[:3], f"{k[3]:g}") if k else None') || exit 1
[ -n "$COMBO" ] || { echo "ERROR no combined config (a screening run failed)"; exit 1; }
echo "combined config: $COMBO"
for lr in 0.0005 0.001 0.002; do run $COMBO "$lr" 1337 1000 250; done
LR=$($PY -B -c 'import sys, train; o, q, r, p = sys.argv[1:]
print(train.best_lr3(train.load_opt3("."), (o, int(q), int(r), float(p), "adam")) or "")' $COMBO)
[ -n "$LR" ] || { echo "ERROR every search lr failed"; exit 1; }
echo "combined lr: $LR"
for s in $FINAL_SEEDS; do
  run $ADAMW 0.001 "$s" 3000 250
  run $BASE 0.001 "$s" 3000 250
  [ "$COMBO" != "$BASE" ] && run $COMBO "$LR" "$s" 3000 250
done
run $BASE 0.001 1337 500 50 diag
[ "$COMBO" != "$BASE" ] && run $COMBO "$LR" 1337 500 50 diag
$PY -B -c 'import train; train.write_results_opt3(".")'
echo DONE
