# GSM8K, MMLU, ARC-C, HellaSwag

The general benchmarks of the paper, with thinking on and off.

- Configs: `configs/eval/qwen_september_{think,no_think}.yaml` (LKD-continue and base Qwen3.5-2B) and
  `configs/eval/rd_mod_september_{think,no_think}.yaml` (RD, same settings). Launcher for LKD and base:
  `scripts/run_september_eval.sh [all|think|no_think]`.
- Benchmarks: GSM8K, MMLU (all subjects), ARC-Challenge, HellaSwag (validation); first 1,000 examples each.
- Generation: 4,096 new tokens, temperature 1.0, top_p 0.95, top_k 20, batch 32, seed 42. No answer-stopper: models
  keep writing after their answer until EOS or the cap, so the harness's per-question score is the measure, not
  truncation.
- Outputs: LKD and base in `eval_outputs/september/20260922T180514Z-1112953/{think,no_think}`, RD in
  `eval_outputs/rd_newsae/eval_mod/september/{think,no_think}`.
- Analysis: `scripts/analyze_september_qwen.py` (RD vs LKD and vs base, paired per question, bootstrap CI and sign
  test) -> `eval_outputs/rd_newsae/eval_mod/september/analysis.txt`.
