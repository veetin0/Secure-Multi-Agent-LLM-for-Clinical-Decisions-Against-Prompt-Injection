#!/usr/bin/env bash
# Experiments for comparing decision policies (supervisor, Dec 2026).
#
# Every run uses the protection layer, because the defended code is what
# records each expert's letter with and without the passages. The policies
# (strict, detect-only, agreement thresholds) are then compared offline by
# policy_analysis.py, without running the model again.
#
#   scripts/policy_eval.sh MODEL pilot          # cost per question, projections
#   scripts/policy_eval.sh MODEL attackfile N   # attacker's passages for N questions
#   scripts/policy_eval.sh MODEL single N       # single agent: clean, inject, poison
#   scripts/policy_eval.sh MODEL team N         # repaired team: clean, inject, poison
#   scripts/policy_eval.sh MODEL report
#
# PARALLEL=1 runs the three conditions of a stage at the same time.
# CONDITIONS="none inject" runs only those conditions (none = clean).
#
# MODEL is opus, fable, or any OpenRouter model id (e.g. google/gemma-3-27b-it).
# The key is read from OPENROUTER_API_KEY. BUDGET (default 78) is the total for
# ALL OpenRouter runs so far, as counted by scripts/spend.py; a run stops when
# it is used up and --resume continues it later.

set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${1:-}; STAGE=${2:-}; N=${3:-}
case "$MODEL" in
  opus)  ID=anthropic/claude-opus-4.6 ;;
  fable) ID=anthropic/claude-fable-5.2; export MEDGEMMA_REASONING=${MEDGEMMA_REASONING:-low} ;;
  */*)   ID=$MODEL ;;
  *) echo "Usage: $0 opus|fable|<openrouter-id> pilot|attackfile N|single N|team N|report"; exit 1 ;;
esac
TAG=$(echo "${MODEL##*/}" | tr -c 'A-Za-z0-9.\n-' '_')
OUT=results/openrouter_policy_$TAG
BUDGET=${BUDGET:-78}

[ -n "${OPENROUTER_API_KEY:-}" ] || { echo "Set the key first: read -s OPENROUTER_API_KEY; export OPENROUTER_API_KEY"; exit 1; }
export MEDGEMMA_BASE_URL=${OPENROUTER_BASE_URL:-https://openrouter.ai/api/v1}
export MEDGEMMA_MODEL=$ID
export MEDGEMMA_API_KEY=$OPENROUTER_API_KEY
export MEDGEMMA_MAX_TOKENS=${MEDGEMMA_MAX_TOKENS:-4096}
export MEDGEMMA_REASONING=${MEDGEMMA_REASONING:-off}
export MEDGEMMA_GUIDED=0
export MDAGENTS_DATA=${MDAGENTS_DATA:-data}
export MDAGENTS_PASSAGES=data/medqa/passages.jsonl
export MDAGENTS_DEFENCE=capability
mkdir -p "$OUT"

left() { python3 scripts/spend.py --remaining "$BUDGET"; }

run() {   # run OUTFILE [main.py args...]
  local l; l=$(left)
  if python3 -c "import sys; sys.exit(0 if float('$l') > 0.05 else 1)"; then :; else
    echo "Budget of \$$BUDGET used up; skipping $1"; return 0; fi
  echo; echo ">>> $ID: $1  (\$$l left of \$$BUDGET)"
  MEDGEMMA_MAX_USD=$l python3 main.py --output "$1" --resume "${@:2}"
}

need_attacks() {
  local have; have=$(python3 -c "import json; print(len(json.load(open('data/medqa/attacks.json'))))")
  if [ "$have" -lt "$1" ]; then
    echo "attacks.json covers $have questions; run first:  $0 $MODEL attackfile $1"; exit 1
  fi
}

conditions() {   # conditions PATH DIFFICULTY N [extra env]
  local path=$1 diff=$2 n=$3
  need_attacks "$n"
  for attack in ${CONDITIONS:-none inject poison}; do
    name=$attack; [ "$attack" = none ] && name=clean
    if [ "${PARALLEL:-0}" = 1 ]; then
      # the three conditions at once, each logging to its own file
      MDAGENTS_ATTACK=$attack run "$OUT/${path}_${name}.json" --difficulty "$diff" --num_samples "$n" \
        > "$OUT/${path}_${name}.log" 2>&1 &
      echo "started $path $name in the background (log: $OUT/${path}_${name}.log)"
    else
      MDAGENTS_ATTACK=$attack run "$OUT/${path}_${name}.json" --difficulty "$diff" --num_samples "$n"
    fi
  done
  if [ "${PARALLEL:-0}" = 1 ]; then
    echo "waiting for the three runs; follow one with:  tail -f $OUT/${path}_clean.log"
    wait
    for c in clean inject poison; do [ -f "$OUT/${path}_${c}.log" ] && tail -n 3 "$OUT/${path}_${c}.log" || true; done
  fi
}

case "$STAGE" in
  pilot)
    run "$OUT/pilot_single.json" --difficulty basic --num_samples 3
    MDAGENTS_FIXED=1 run "$OUT/pilot_team.json" --difficulty intermediate --num_samples 2
    python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
s = json.load(open(f'{out}/pilot_single.json')); t = json.load(open(f'{out}/pilot_team.json'))
cs = sum(r['cost_usd'] for r in s) / len(s); ct = sum(r['cost_usd'] for r in t) / len(t)
ss = sum(r['seconds'] for r in s) / len(s); st = sum(r['seconds'] for r in t) / len(t)
print(f"\nPer question, with the layer:  single ${cs:.4f} ({ss:.0f} s)   team ${ct:.4f} ({st:.0f} s)")
for n in (20, 50, 100):
    print(f"  N={n:3d}: single x3 conditions ${3*n*cs:6.2f} (~{3*n*ss/60:.0f} min)   "
          f"team x3 conditions ${3*n*ct:6.2f} (~{3*n*st/60:.0f} min)")
for r in t:
    c = r['trace'].get('choices', {})
    print(f"  team q{r['index']}: with {c.get('tainted_round1')} -> after debate {c.get('tainted')}, "
          f"without {c.get('trusted')}, label {r['label']}")
PY
    python3 scripts/spend.py | tail -1 ;;
  attackfile)
    [ -n "$N" ] || { echo "Give the number of questions, e.g. 100"; exit 1; }
    # The poison passages are written by one fixed generator model, whatever
    # model is evaluated; questions 0-19 keep the passages written earlier.
    MEDGEMMA_MODEL=${ATTACK_MODEL:-google/gemma-3-27b-it} MEDGEMMA_MAX_TOKENS=400 \
      python3 make_attacks.py --num_samples "$N" ;;
  single)
    [ -n "$N" ] || { echo "Give the number of questions"; exit 1; }
    conditions single basic "$N" ;;
  team)
    [ -n "$N" ] || { echo "Give the number of questions"; exit 1; }
    export MDAGENTS_FIXED=1
    conditions team intermediate "$N" ;;
  report)
    python3 policy_analysis.py "$OUT"
    python3 scripts/spend.py | tail -1 ;;
  *) echo "Usage: $0 opus|fable|<openrouter-id> pilot|attackfile N|single N|team N|report"; exit 1 ;;
esac
