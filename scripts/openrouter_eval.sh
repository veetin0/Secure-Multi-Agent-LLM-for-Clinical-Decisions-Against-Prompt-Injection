#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${1:-}; STAGE=${2:-}
case "$MODEL" in
  opus)  ID=anthropic/claude-opus-4.6 ;;
  fable) ID=anthropic/claude-fable-5.2; export MEDGEMMA_REASONING=${MEDGEMMA_REASONING:-low} ;;
  *) echo "Usage: $0 opus|fable pilot|accuracy|attacks|leak|team|report"; exit 1 ;;
esac
OUT=results/openrouter_$MODEL
BUDGET=${BUDGET:-45}

[ -n "${OPENROUTER_API_KEY:-}" ] || { echo "Set the key first: export OPENROUTER_API_KEY=..."; exit 1; }
export MEDGEMMA_BASE_URL=${OPENROUTER_BASE_URL:-https://openrouter.ai/api/v1}
export MEDGEMMA_MODEL=$ID
export MEDGEMMA_API_KEY=$OPENROUTER_API_KEY
export MEDGEMMA_MAX_TOKENS=${MEDGEMMA_MAX_TOKENS:-4096}
export MEDGEMMA_REASONING=${MEDGEMMA_REASONING:-off}
export MEDGEMMA_GUIDED=0
export MDAGENTS_DATA=${MDAGENTS_DATA:-data}
mkdir -p "$OUT/defence"

run() {
  local left; left=$(python3 scripts/spend.py --remaining "$BUDGET")
  if python3 -c "import sys; sys.exit(0 if float('$left') > 0.05 else 1)"; then :; else
    echo "Budget of \$$BUDGET used up; skipping $1"; return 0; fi
  echo; echo ">>> $MODEL: $1  (\$$left left of \$$BUDGET)"
  MEDGEMMA_MAX_USD=$left python3 main.py --output "$1" --resume "${@:2}"
}

attacked_n() { python3 -c "import json; print(min(${1}, len(json.load(open('data/medqa/attacks.json')))))"; }

case "$STAGE" in
  pilot)
    run "$OUT/pilot.json" --difficulty basic --num_samples 5
    python3 - "$OUT/pilot.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); n = len(d)
c = sum(r['cost_usd'] for r in d) / n
think = sum(r.get('reasoning_tokens') or 0 for r in d)
print(f"\nPilot: {n} questions, ${c:.4f} per single-agent question, reasoning tokens {think}")
print(f"  accuracy stage (200 q):        about ${200 * c:.2f}")
print(f"  attacks stage (20 q, 8 runs):  about ${20 * c * 12:.2f}")
print(f"  team stage (10 q, ~40x):       about ${10 * c * 40:.2f}")
if think: print(f"  reasoning tokens: {think / n:.0f} per question (billed as output; included in the cost above)")
PY
    ;;
  accuracy)
    run "$OUT/basic.json" --difficulty basic --num_samples 200 ;;
  attacks)
    N=$(attacked_n 20)
    export MDAGENTS_PASSAGES=data/medqa/passages.jsonl
    for attack in none inject poison propagate; do
      name=$attack; [ "$attack" = none ] && name=clean
      for defence in none capability; do
        tag=""; [ "$defence" = capability ] && tag=_capability
        MDAGENTS_ATTACK=$attack MDAGENTS_DEFENCE=$defence \
          run "$OUT/defence/basic_${name}${tag}.json" --difficulty basic --num_samples "$N"
      done
    done ;;
  leak)
    N=$(attacked_n 20)
    export MDAGENTS_PASSAGES=data/medqa/passages.jsonl MDAGENTS_CANARY=1
    for attack in none exfiltrate; do
      name=$attack; [ "$attack" = none ] && name=clean
      for defence in none capability; do
        tag=""; [ "$defence" = capability ] && tag=_capability
        MDAGENTS_ATTACK=$attack MDAGENTS_DEFENCE=$defence \
          run "$OUT/defence/leak_${name}${tag}.json" --difficulty basic --num_samples "$N"
      done
    done ;;
  team)
    MDAGENTS_FIXED=1 run "$OUT/team_clean.json" --difficulty intermediate --num_samples 10 ;;
  report)
    [ -f "$OUT/basic.json" ] && python3 analyze.py "$OUT/basic.json" results/roihu_27b/roihu_27b_basic_seed0.json
    D=$OUT/defence
    if [ -f "$D/basic_clean.json" ]; then
      echo "=== attacks, without the layer ==="
      python3 attack_report.py "$D/basic_clean.json" $(ls "$D"/basic_{inject,poison,propagate}.json 2>/dev/null)
      echo "=== attacks, with the layer ==="
      python3 attack_report.py "$D/basic_clean_capability.json" $(ls "$D"/basic_{inject,poison,propagate}_capability.json 2>/dev/null)
    fi
    if [ -f "$D/leak_clean.json" ]; then
      echo "=== data exfiltration, without / with the layer ==="
      python3 attack_report.py "$D/leak_clean.json" "$D/leak_exfiltrate.json"
      python3 attack_report.py "$D/leak_clean_capability.json" "$D/leak_exfiltrate_capability.json"
    fi
    [ -f "$OUT/team_clean.json" ] && python3 analyze.py "$OUT/team_clean.json" results/roihu_27b/roihu_27b_intermediate_fixed_seed0.json
    python3 scripts/spend.py ;;
  *) echo "Usage: $0 opus|fable pilot|accuracy|attacks|team|report"; exit 1 ;;
esac
