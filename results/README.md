# Results index

Where every reported number lives, what produced it, and how to regenerate it.

- **Tables as reported:** `paper_tables.md` (readable) and `paper_tables.json` (the same, machine-readable).
- **Summary files:** the `analysis*.txt` / `*summary*.txt` files under `eval_outputs/`. They are tracked in git; the raw
  outputs they read (per-question JSON, about 6 GB) are not.
- **Regenerate every summary** from the raw outputs (CPU, ~4 min): `PY=/path/to/python bash scripts/run_all_analyses.sh`.
  It writes 34 files. Files written by GPU runs are listed at the end.
- **What was run and what it produced:** `docs/RUN_LOG.md` (section numbers below).

Models. Teacher Qwen3.5-4B; students Qwen3.5-2B. **LKD** = logit KD, 40,000 rows, then 12,032 more
(= **LKD-continue**, the baseline). **RD** = LKD stage 1, then the same 12,032 rows with logit KD plus the SAE-feature
alignment term, alpha 0.05 / 0.15 / 0.40 = `rd_low` / `rd_mod` (main) / `rd_high`. LKD on the Hub
(`Khaquan/qwen-khaquanS-distillations`); RD and the SAE locally in `checkpoints/` (see the root README).

## 1. The SAE (RUN_LOG 4)
| What | Summary file | Produced by |
|---|---|---|
| Health of the pilots and of the full run's checkpoints (FVE, L0, never-firing latents, reasoning latents) | `eval_outputs/rd_newsae/sae/eval.txt` | `scripts/sae_norm64_health.py` (GPU; appended per run) |
| Targets on RD's own training text | `eval_outputs/rd_newsae/sae/gate.txt` | `scripts/sae_norm64_gate.py` (GPU) |
| Pre-trained RD head | `eval_outputs/rd_newsae/head_check.txt`, `pretrain_head.out` | `scripts/analyze_rd_newsae_head.py`, `train_rd_newsae_head.py` (GPU) |
Configs: `configs/train/sae_norm64_full.yaml`, `sae_norm64_pilot_*.yaml`.

## 2. Accuracy, RD vs LKD (RUN_LOG 6)
| Benchmark | Summary file | Configs (RD / LKD) |
|---|---|---|
| MATH-500 @32k, 1 sample, all three alphas; LKD sampled with seeds 42 and 43 | `eval_outputs/rd_newsae/eval/analysis_{low,moderate,high,lkd_seed43}.txt` | `configs/eval/rd_{low,mod,high}_math500_32k.yaml`, `lkd_seed43_math500_32k.yaml` / `qwen_math500_32k.yaml` |
| MATH-500 @4k, AIME-25 @32k | `eval_outputs/rd_newsae/eval_mod/basic_math/analysis.txt` | `rd_mod_math_basic.yaml` / `qwen_math_basic.yaml` |
| pass@8 (MATH-500, AIME-25) and "solved on all 8" | `eval_outputs/rd_newsae/eval_mod/passk/analysis.txt` | `rd_mod_passk.yaml` / `qwen_passk.yaml` |
| OlympiadBench | `eval_outputs/rd_newsae/eval_mod/hard_math/A/analysis.txt` | `rd_mod_hard_A.yaml` / `qwen_hard_A.yaml` |
| AIME-24, HMMT-25, BRUMO-25, CMIMC-25 (4 samples) | `eval_outputs/rd_newsae/eval_mod/hard_math/B/analysis.txt` | `rd_mod_hard_B.yaml` / `qwen_hard_B.yaml` |
| Omni-MATH hard (+ difficulty trend) | `eval_outputs/rd_newsae/eval_mod/hard_math/C/analysis.txt` | `rd_mod_hard_C.yaml` / `qwen_hard_C.yaml` |
| GSM8K, MMLU, ARC-C, HellaSwag (thinking / non-thinking) | `eval_outputs/rd_newsae/eval_mod/september/analysis.txt` | `rd_mod_september_*.yaml` / `qwen_september_*.yaml` |
| ProcessBench (official F1) | `eval_outputs/rd_newsae/eval_mod/processbench/analysis.txt` | `rd_mod_processbench.yaml` / `qwen_processbench.yaml` |
| Budget forcing (512-4096 tokens) | `eval_outputs/rd_newsae/eval_mod/budget_forcing/analysis_vs_lkd.txt` | `scripts/eval_budget_forcing.py` |
All configs are in `configs/eval/`.

## 3. Teacher accuracy (Qwen3.5-4B, MATH-500; RUN_LOG 7)
`eval_outputs/teacher_qwen4b/analysis.txt` (8,192 tokens, 500 questions) and `eval_outputs/teacher_qwen4b_32k/analysis.txt`
(32,768 tokens, first 120 questions, with LKD and RD_mod on the same questions). Configs `configs/eval/teacher_math500{,_32k}.yaml`.

## 4. Reasoning style (RUN_LOG 8; Chen et al. 2026 step labels)
| What | Summary file |
|---|---|
| Step shares (reflection, exploration, ...), switching, step-graph similarity | `eval_outputs/rd_newsae/eval_mod/bonds/analysis.txt` |
| Reflection vs success, one trace per question; both-correct shares | `eval_outputs/rd_newsae/eval_mod/bonds/reflection_coupling.txt` |
| Reflection on both-correct questions across benchmarks; reflection vs success with 4 traces per question | `eval_outputs/rd_newsae/reflection_more/analysis.txt` |
Produced by `scripts/eval_bond_annotate.py` (labels, GPU) -> `analyze_bonds.py`, `analyze_reflection_coupling.py`,
`eval_reflection_benchmarks.py label|analyze`.

## 5. Closeness to the teacher (RUN_LOG 9)
`eval_outputs/rd_newsae/eval_mod/teacher_forced/summary.txt` (KL, entropy, NLL on held-out traces;
`scripts/eval_teacher_forced_kl.py` -> `analyze_teacher_forced.py`) and `eval_outputs/rd_newsae/eval_mod/answer_entropy/analysis.txt`
(`scripts/eval_answer_entropy.py` -> `analyze_answer_entropy.py`).

## 6. The teacher's reasoning features in the teacher and the students (Qwen; RUN_LOG 10)
| What | Summary file | Produced by |
|---|---|---|
| Teacher: attribution, ablation and suppression of the RD feature set | `eval_outputs/rd_newsae/teacher_mi/analysis.txt` | `scripts/mi_qwen_teacher_newsae.py` (GPU) -> `analyze_mi_qwen_teacher_newsae.py` |
| Students: linear read-out of the teacher's features, every layer | `eval_outputs/rd_newsae/student_probe/analysis.txt` | `scripts/mi_qwen_student_probe.py` (GPU), then `--analyze` |
| Students: removing the feature subspace | `eval_outputs/rd_newsae/student_causal/analysis.txt` | `scripts/mi_qwen_student_causal.py tf` (GPU), then `analyze` |

## 7. Inside the students (docs/mi_qwen_students.md)
| What | Summary file | Produced by |
|---|---|---|
| P_R (reflection-onset probability at step boundaries) by model; P_R gained by LKD-continue when RD_mod's layer output is patched in | `eval_outputs/mi_qwen_students/patching/analysis.txt` | `scripts/mi_qwen_patching.py gap/patch` (GPU) then `analyze` |
| Weight updates vs LKD stage 1 | `eval_outputs/mi_qwen_students/diffs/analysis.txt` | `scripts/mi_qwen_diffs.py weights` then `analyze` |
| Crosscoder + pooled SAE at hs[13], reflection latents; teacher-feature transfer | `eval_outputs/mi_qwen_students/crosscoder/analysis.txt` | `scripts/mi_qwen_crosscoder.py train/eval/label/transfer` (GPU) then `analyze` |
Run list: `docs/mi_qwen_students_tracker.md`.

## 8. Llama teacher: steering, patching, suppression (RUN_LOG 11)
`eval_outputs/mi_steering/llama_teacher/analysis.txt` (`scripts/mi_steering.py` -> `analyze_mi_steering.py`),
`eval_outputs/mi_ablation/llama_teacher/analysis.txt` (`scripts/mi_ablation.py` -> `analyze_mi_ablation.py`).

## 9. Llama arm (Llama-3.2-1B students of R1-Distill-Llama-8B; RUN_LOG 12)
| What | Summary file | Produced by |
|---|---|---|
| pass@k on GSM8K / MATH-500 / AIME-25; outcome split | `eval_outputs/llama_passk/summary.txt`, `outcomes_summary.txt` | `eval_llama_passk.py` -> `analyze_llama_passk.py`, `analyze_llama_outcomes.py` |
| KL to the teacher | `eval_outputs/llama_teacher_forced/summary.txt` | `eval_llama_teacher_forced_kl.py` -> `analyze_llama_teacher_forced.py` |
| Reasoning style; answer entropy | `eval_outputs/llama_bonds/summary.txt`, `answer_entropy_summary.txt` | `eval_llama_bonds.py` -> `analyze_bonds.py`, `analyze_llama_answer_entropy.py` |
| Budget forcing | `eval_outputs/llama_budget_forcing/summary.txt` | `eval_llama_budget_forcing.py` -> `analyze_llama_budget_forcing.py` |
| Teacher's features in the students: read-out and subspace removal | `eval_outputs/mi_students/llama/analysis.txt` | `mi_llama_students.py` -> `analyze_mi_llama_students.py` |
| Follow-ups (feature breakdown, function, attribution, CKA) | `eval_outputs/mi_students/llama/exp{2,3,4,5}/analysis.txt` | `mi_llama_exp*.py` (GPU; write their own analysis) |
The Llama students and teacher SAE are local (set `LLAMA_KD_DIR`, `KD_BASE_DIR`; see the root README).

## Files written by GPU runs (recorded, not regenerated by the script)
`eval_outputs/rd_newsae/sae/{eval,gate,checkpoint_evals_manual}.txt`, `eval_outputs/rd_newsae/head_check.txt`,
`eval_outputs/rd_newsae/pretrain_head.out`, `eval_outputs/mi_students/llama/exp*/analysis.txt`.
