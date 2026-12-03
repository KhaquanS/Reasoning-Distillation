# Qwen student MI suite: run tracker

Every experiment reported in docs/mi_qwen_students.md: what ran, where its code, outputs and logs are, and its status.
Results and verdicts are in docs/mi_qwen_students.md.

## Experiments

| # | Experiment | Script (phases) | Launcher | Outputs | Log | Status |
|---|---|---|---|---|---|---|
| 1 | Shared dictionaries: crosscoder + pooled SAE at hs[13], reflection latents | `mi_qwen_crosscoder.py` (train, eval, label, transfer) | `run_mi_qwen_students.sh`, `logs/mi_qwen_students/queue_rest.sh` | `eval_outputs/mi_qwen_students/crosscoder/`; weights `checkpoints/mi_qwen_crosscoder/` (3.2 GB) | `logs/mi_qwen_students/crosscoder.log` | done |
| 3 | P_R by model | `mi_qwen_patching.py` (gap, analyze) | `run_mi_qwen_students.sh` | `eval_outputs/mi_qwen_students/patching/` | `logs/mi_qwen_students/patching.log` | done |
| 4 | Weight updates vs LKD epoch 1 | `mi_qwen_diffs.py` (weights, analyze) | `run_mi_qwen_students.sh` | `eval_outputs/mi_qwen_students/diffs/` | `logs/mi_qwen_students/diffs.log` | done |
| 5 | Teacher-feature transfer | `mi_qwen_crosscoder.py transfer` | as Exp 1 | `eval_outputs/mi_qwen_students/crosscoder/transfer.json` | as Exp 1 | done |
| A0 | alpha = 0 ablation run + alpha 0.05 rerun (Vast RTX A6000) | trainer at a25867d; configs `configs/train/rd_newsae_{zero,lowrerun}_vast.yaml` | `scripts/train.py` at a25867d | checkpoints `checkpoints/rd_newsae_{zero,lowrerun}/final_step_94` (not in git) | `logs/rd_newsae_zero`, `logs/rd_newsae_lowrerun`, `logs/rd_newsae/vast_runlogs_zero/` | done (checkpoints sha256-verified) |
| A1 | P_R + weight cosines with rd_zero / rd_low_rr (computed on the training GPU) | `mi_qwen_alpha0.py` (pr, weights, analyze, analyze_vast) | on the training GPU | `eval_outputs/mi_qwen_students/alpha0/{gap_vast.jsonl,weights_vast.json,analysis_vast.txt}` | `logs/rd_newsae/vast_runlogs_zero/` | done |
| A2 | Properties of every student (Exp 1 enrichment, Exp 5 transfer, probe R^2) vs rd_zero / lkd | `mi_qwen_alpha0_props.py` (model NAME, scale_check, compare); probe `mi_qwen_student_probe.py` | `run_mi_qwen_alpha0_props.sh` | `eval_outputs/mi_qwen_students/alpha0/{props_*.pt,properties.txt}`; probes `checkpoints/rd_newsae_probe/probe_rd_zero.pt` | `logs/mi_qwen_students/alpha0_props.log` | done (rd_zero, rd_low_rr) |
| C1 | Activation patching rd_high <-> rd_zero, all layers, all / boundary positions | `mi_qwen_alpha_causal.py patch` | `run_mi_qwen_alpha_causal.sh` | `eval_outputs/mi_qwen_students/alpha_causal/patch.jsonl` | `logs/mi_qwen_students/alpha_causal.log` | done 2026-11-25 |
| C2 | Weight graft rd_high layers -> rd_zero (bands, single layers 9-12, reverse); P_R, enrichment, probe R^2 | `mi_qwen_alpha_causal.py graft` | as C1 | `alpha_causal/graft.json`; probes `checkpoints/rd_newsae_probe/probe_graft_*.pt` | as C1 | done |
| C4 | P_R on OlympiadBench, MMLU-think, HellaSwag-think, MATH-500 2nd samples, every model | `mi_qwen_alpha_causal.py bench` | as C1 | `alpha_causal/{bench_traces.json,bench.jsonl}` | as C1 | done (incl. rd_low_rr) |
| | Summary of C1, C2, C4 | `mi_qwen_alpha_causal.py analyze` | as C1 | `alpha_causal/analysis.txt` | | done |
| M1 | Probe R^2 of the teacher's RD features at every student layer, every model vs rd_zero (existing probe files) | `mi_qwen_alpha_mech.py analyze` | `run_mi_qwen_alpha_mech.sh` | `eval_outputs/mi_qwen_students/alpha_mech/analysis.txt` | `logs/mi_qwen_students/alpha_mech.log` | done 2026-11-26 |
| X1 | Reflection placement vs the teacher (per-boundary log-odds correlation) | `mi_qwen_alpha_ext.py teacher, students` | `run_mi_qwen_alpha_ext.sh` | `eval_outputs/mi_qwen_students/alpha_ext/{x1_lo.jsonl,analysis.txt}` | `logs/mi_qwen_students/alpha_ext.log` | done 2026-11-27 (kept) |
| X2 | Weight arithmetic rd_zero + k (rd_high - rd_zero), norm-matched run-to-run control; P_R, loss, M1 probe | `mi_qwen_alpha_ext.py arith` | as X1 | `alpha_ext/x2_arith.json`; probes `checkpoints/rd_newsae_probe/probe_x2_*.pt` | as X1 | done 2026-11-27 (kept) |
| X4 | SVD shape and subspace overlap of the weight change | `mi_qwen_alpha_ext.py svd` | as X1 | `alpha_ext/x4_svd.json` | as X1 | done 2026-11-27 (kept) |
| X5 | M1 probe off math (natural_reasoning rows, MMLU/HellaSwag traces), auto and fixed lambda | `mi_qwen_alpha_ext.py teacher, students, x5fix` | as X1 | `alpha_ext/x5_*`; targets `checkpoints/rd_newsae_probe/ext/x5*_targets.pt`; probes `probe_x5*.pt` | as X1 | done 2026-11-27 (kept) |

Shared code: `scripts/mi_qwen_students_common.py` (models incl. rd_zero / rd_low_rr, traces, step boundaries, P_R, hooks).
Inputs reused: step-labelled traces `eval_outputs/rd_newsae/eval_mod/bonds/steps.json`, benchmark traces listed in
`scripts/eval_reflection_benchmarks.py`, probe texts / targets `eval_outputs/rd_newsae/student_probe/`, `checkpoints/rd_newsae_probe/targets.pt`.

## Not in git (large)
`checkpoints/mi_qwen_crosscoder/` (3.2 GB), `checkpoints/rd_newsae_{zero,lowrerun}/` (3.8 GB each),
`checkpoints/rd_newsae_probe/probe_{rd_zero,graft_*,x2_*,x5*}.pt` (75 MB each), `checkpoints/rd_newsae_probe/ext/` (X5 teacher
targets, ~1 GB), and the raw per-question outputs next to each `analysis.txt`.
