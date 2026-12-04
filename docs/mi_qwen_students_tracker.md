# Qwen student MI suite: run tracker

Every experiment reported in docs/mi_qwen_students.md: what ran, where its code, outputs and logs are, and its status.
Results and verdicts are in docs/mi_qwen_students.md.

## Experiments

| # | Experiment | Script (phases) | Launcher | Outputs | Log | Status |
|---|---|---|---|---|---|---|
| 1 | Shared dictionaries: crosscoder + pooled SAE at hs[13], reflection latents | `mi_qwen_crosscoder.py` (train, eval, label, transfer) | `run_mi_qwen_students.sh`, `logs/mi_qwen_students/queue_rest.sh` | `eval_outputs/mi_qwen_students/crosscoder/`; weights `checkpoints/mi_qwen_crosscoder/` (3.2 GB) | `logs/mi_qwen_students/crosscoder.log` | done |
| 3 | P_R by model; activation patching RD_mod -> LKD-continue, every layer | `mi_qwen_patching.py` (gap, patch, analyze) | `run_mi_qwen_students.sh` | `eval_outputs/mi_qwen_students/patching/` | `logs/mi_qwen_students/patching.log` | done |
| 4 | Weight updates vs LKD epoch 1 | `mi_qwen_diffs.py` (weights, analyze) | `run_mi_qwen_students.sh` | `eval_outputs/mi_qwen_students/diffs/` | `logs/mi_qwen_students/diffs.log` | done |
| 5 | Teacher-feature transfer | `mi_qwen_crosscoder.py transfer` | as Exp 1 | `eval_outputs/mi_qwen_students/crosscoder/transfer.json` | as Exp 1 | done |

Shared code: `scripts/mi_qwen_students_common.py` (models, traces, step boundaries, P_R, hooks).
Inputs reused: step-labelled traces `eval_outputs/rd_newsae/eval_mod/bonds/steps.json`, benchmark traces listed in
`scripts/eval_reflection_benchmarks.py`, probe texts / targets `eval_outputs/rd_newsae/student_probe/`, `checkpoints/rd_newsae_probe/targets.pt`.

## Not in git (large)
`checkpoints/mi_qwen_crosscoder/` (3.2 GB) and the raw per-question outputs next to each `analysis.txt`.
