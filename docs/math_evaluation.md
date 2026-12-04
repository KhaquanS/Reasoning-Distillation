# Math evaluation: MATH-500, AIME, harder sets and pass@k

Harness: `custom_eval/` (`python -m custom_eval.run_eval --config configs/eval/<yaml>`). Reasoning mode
(`enable_thinking: true`) for every math run.

## Configs (LKD-continue and base; RD uses the matching `rd_*` config with the same settings)
| Config | Benchmarks | Budget | Samples | Batch |
|---|---|---|---|---|
| `qwen_math_basic.yaml` | MATH-500 (500), AIME-25 (30) | 4,096; AIME 32,768 | 1 | 8; AIME 4 |
| `qwen_math500_32k.yaml` | MATH-500 | 32,768 | 1 | 8 |
| `qwen_passk.yaml` | MATH-500, AIME-25 (also MMLU, GSM8K, HellaSwag, ARC-C, first 1,000 each) | 8,192 | 8, pass@2/4/8 | 8; AIME 2 |
| `qwen_hard_{A,B,C}.yaml` | OlympiadBench / AIME-24, HMMT-25, BRUMO-25, CMIMC-25 / Omni-MATH difficulty >= 6 | 16,384 | 1 / 4 / 1 | see config |

Sampling: temperature 1.0, top_p 0.95, top_k 20, repetition penalty 1.0; seed 42 reset before each model and benchmark.
On the math benchmarks `generation.stop_at_final_answer` is on: a sample stops at its first complete final answer
outside `<think>` (`custom_eval/answer_stopping.py`).

## Data and prompting
- MATH-500: `HuggingFaceH4/MATH-500`, `test`, 500 rows; the `answer` field, `unique_id`, subject and level.
- AIME 2025: `math-ai/aime25`, `test`, 30 rows. The harder sets: `custom_eval/benchmarks/hard_math.py` (contaminated
  items removed).
- Loading errors, wrong splits or counts, invalid rows and duplicate IDs raise errors; the math loaders never fall back
  to another dataset or an embedded example (`require_real_data: true`).
- Prompts: Qwen's chat template and the step-by-step, final-boxed-answer instruction of Qwen math evaluation; AIME
  also asks for a single integer from 0 to 999.

## Extraction and scoring
- Only generated tokens are decoded. A completed `</think>` is required before the final answer (strict). The answer
  is the last balanced `\boxed{...}` or `\fbox{...}` in the final response; a missing, empty or incomplete last box
  fails extraction.
- MATH-500 and the harder sets: Math-Verify (version in `requirements-lock.txt`), gold first, strict symbol matching,
  whole LaTeX expressions.
- AIME: exact integer equality in [0, 999], leading zeros accepted.
- Lenient accuracy and the outcome split (correct / committed wrong / stopped inside thinking / truncated) are computed
  from the saved outputs by `scripts/analyze_basic_qwen.py` and `analyze_qwen_passk.py`.

## pass@k
For a question with `c` correct of `n` samples, `pass@k = 1 - C(n-c, k) / C(n, k)`, averaged over questions (the
HumanEval estimator). All k values reuse the same n = 8 samples.

## Outputs
One JSON per (model, benchmark) with per-question records (generated tokens, whether the cap was hit, extracted answer,
correctness), plus `index.json` and `run_config.json` (resolved configuration and package versions).
