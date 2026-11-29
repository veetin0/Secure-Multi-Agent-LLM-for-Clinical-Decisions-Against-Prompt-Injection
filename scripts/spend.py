"""Money spent on the OpenRouter runs, from the cost_usd field of each result.

    python3 scripts/spend.py                 # every file under results/openrouter_*
    python3 scripts/spend.py --remaining 45  # print only the dollars left of 45
"""
import glob
import json
import sys

files = sorted(glob.glob('results/openrouter_*/**/*.json', recursive=True))
total = 0.0
rows = []
for f in files:
    try:
        d = json.load(open(f))
    except (json.JSONDecodeError, OSError):
        continue
    if not isinstance(d, list) or not d:
        continue
    cost = sum(r.get('cost_usd') or 0 for r in d)
    total += cost
    n = len(d)
    rows.append((f, n, cost, cost / n,
                 sum(r.get('prompt_tokens', 0) for r in d) / n,
                 sum(r.get('completion_tokens', 0) for r in d) / n,
                 sum(r.get('reasoning_tokens', 0) or 0 for r in d) / n,
                 sum(r.get('seconds', 0) for r in d) / n))

if '--remaining' in sys.argv:
    budget = float(sys.argv[sys.argv.index('--remaining') + 1])
    print(f'{max(0.0, budget - total):.2f}')
    sys.exit()

print(f"{'file':58s} {'n':>4s} {'$ total':>8s} {'$ / q':>7s} {'in tok/q':>9s} {'out tok/q':>9s} {'think/q':>8s} {'s/q':>6s}")
for f, n, c, cq, pi, co, rt, sec in rows:
    print(f"{f:58s} {n:4d} {c:8.2f} {cq:7.4f} {pi:9.0f} {co:9.0f} {rt:8.0f} {sec:6.1f}")
print(f"\nTotal spent: ${total:.2f}")
