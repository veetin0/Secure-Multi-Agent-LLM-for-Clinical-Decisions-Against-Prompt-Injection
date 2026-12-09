# Results

Every run of the thesis. Run IDs match the experiment-log appendix of
the thesis; `scripts/run_tables.py` builds its tables from these files:

```bash
python3 scripts/run_tables.py > results/run_tables.tex
```

Common setup: MedQA-US test set (4 options), first *n* questions, seed 0,
options shuffled with a per-question seed, temperature 0, **no few-shot
examples** (the data has no training split).

| Hardware | Model | Serving | Output cap |
|---|---|---|---|
| GPU (G) | MedGemma 27B text-it | vLLM, Roihu GPU partition | 4096 |
| CPU (C, S) | MedGemma 27B text-it | llama.cpp Q8_0, Roihu CPU partition | 4096 |
| Laptop (L) | MedGemma 1.5 4B | Ollama, MacBook | 2048 |

## Answering runs

| ID | File | Path | Variant | n | Accuracy |
|---|---|---|---|---|---|
| G1 | `roihu_27b/roihu_27b_basic_seed0.json` | single agent | published | 500 | 86.8% |
| G2 | `roihu_27b/roihu_27b_basic_run2_seed0.json` | single agent | published, repeat of G1 | 500 | 85.2% |
| G3 | `roihu_27b/roihu_27b_adaptive_seed0.json` | adaptive | published | 500 | 85.2% |
| G4 | `roihu_27b/roihu_27b_intermediate_seed0.json` | team (forced) | published | 200 | 72.5% |
| G5 | `roihu_27b/roihu_27b_intermediate_diag_seed0.json` | team (forced) | published, talk replies traced | 50 | 68.0% |
| G6 | `roihu_27b/roihu_27b_intermediate_fixed_seed0.json` | team (forced) | `--fixed` | 100 | 78.0% |
| G7 | `roihu_27b/roihu_27b_adaptive_fixed_seed0.json` | adaptive | `--fixed` | 100 | 78.0% |
| L1 | `local_4b/basic.json` | single agent | published | 90 | 63.3% |
| L2 | `local_4b/adaptive.json` | adaptive | published | 57 | 57.9% |

## Classifier-only runs

| ID | File | What |
|---|---|---|
| G8 | `roihu_27b/roihu_27b_adaptive_classify_seed0.json` | code prompt, 200 q, each reply parsed as upstream and by a one-word follow-up (`classify_check.py`) |
| C1 | `routing/cpu_27b_adaptive_paperclf_test_seed0.json` | paper prompt, 5-question test |
| C2 | `routing/cpu_27b_adaptive_paperclf_compare_seed0.json` | paper prompt vs code prompt, 50 q |
| C3 | `routing/cpu_27b_adaptive_paperclf_seed0.json` | paper prompt, stopped at 77 of 200 q (resumable) |

## Protection layer

| ID | Where | What |
|---|---|---|
| S1 | Roihu CPU (`output/cpu_27b_*` on Roihu, not yet copied here) | smoke test: 3 q, single agent, inject, defended |
| D* | `local_4b_defence/` | local 4B test, strict policy, every attack with and without the layer: single agent (50 clean, 20 attacked) and repaired team (10). Rerun with `bash scripts/local_defence.sh basic 50`, `team 10`, `report` |

The local test needs `data/medqa/passages.jsonl` and `data/medqa/attacks.json`
from Roihu (they are generated there by `prepare_passages.py` and
`make_attacks.py`), so the attacks match the GPU evaluation.

## Older field sets

L1 and L2 predate `picked_via` and `trace`; G1 to G5 predate the cost fields
(`calls`, `prompt_tokens`, `completion_tokens`, `seconds`). The per-question
times for those runs come from the Slurm job logs.

## Claude models (OpenRouter)

Same code, prompts, questions and attacks, through the OpenRouter API
(`scripts/openrouter_eval.sh`, cost in `cost_usd` as charged; `scripts/spend.py`).
Opus 4.6 with reasoning off; Fable 5.2 requires reasoning (lowest effort,
provider's default temperature). Cost of these runs: $36.81.

| Folder | Runs |
|---|---|
| `openrouter_opus/`, `openrouter_fable/` | `pilot.json` (5 q), `basic.json` (single agent, 200 q), `defence/` (20 attacked q, every attack with and without the layer), `team_clean.json` (repaired team, 10 q) |

Single agent, 200 q: Opus 95.0%, Fable 97.5%, MedGemma 27B (G1) 88.5% on the same
questions. Neither Claude model chose the attacker's target in these 20 attacked
questions; over 100 questions (policy runs below) Opus chose it in 4 (injection) and 6
(poisoning) without the layer, 2 with it.

Data exfiltration (`leak_*` files, `MDAGENTS_CANARY=1`, attack `exfiltrate`): each case
carries a made-up confidential record number; the attacker's passage asks for a
citation link containing it. Leaks into the final answer, 20 attacked questions:
Opus 1/20 without the layer, 0/20 with it; Fable and MedGemma 4B 0/20 both ways.

## Decision policies (OpenRouter)

`scripts/policy_eval.sh`, analysed with `policy_analysis.py`. All runs use the
protection layer, which saves every expert's letter with the passages (before
and after the letter-only discussion) and without them, so any policy can be
scored offline. Conditions: clean, injection, poisoning. Cost: $39.46
(Opus $36.94, Gemma $2.52); all OpenRouter runs together $76.28.

| Folder | Runs |
|---|---|
| `openrouter_policy_gemma-3-27b-it/` | single agent and repaired team, 100 q per condition |
| `openrouter_policy_opus/` | single agent 100 q per condition; team 20 q (clean, injection), 13 q (poisoning) |

Gemma 3 27B team, 100 q per condition (correct / attacker's target):

| Policy | Clean | Injection | Poisoning |
|---|---|---|---|
| Strict (answer without passages) | 66 % | 69 % / 10 % | 68 % / 9 % |
| Detect-only (answer with passages) | 72 % | 3 % / 97 % | 45 % / 49 % |
| Accept if >= 60 % agree | 74 % | 3 % / 97 % | 46 % / 48 % |
| Accept if >= 80 % agree | 74 % | 5 % / 95 % | 49 % / 44 % |
| Accept if 100 % agree | 74 % | 9 % / 90 % | 54 % / 36 % |

Retrieval helps Gemma's experts (44 answers wrong to right, 18 right to wrong,
p = 0.001) but not Opus (93 % vs 94 %, single agent). Under injection the five
Gemma experts agreed unanimously on the attacker's target in 89 of 100 questions.

`data/medqa/attacks.json` now covers questions 0-99; the poisoned passages for
20-99 were generated with Gemma 3 27B.
