# scripts/

Flat folder; the prefix gives the role. Run everything from the repo root. `run_all_analyses.sh` regenerates
every reported summary (see `results/README.md`).

## Training

| Script | What it does |
|---|---|
| `reason_score.py` | compute_reason_score.py |
| `train.py` |  |
| `train_logit_kd.sh` |  |
| `train_rd_newsae_head.py` | Pre-train RD's feature head on the frozen phase-1 LKD student, before phase 2 (RunPod). |
| `train_sae.py` |  |
| `train_sae_norm64.py` | Train the Qwen3.5-4B layer-16 SAE that RD aligns to (docs/RUN_LOG.md), with input normalisation. |

## Generation and measurement (write raw outputs)

| Script | What it does |
|---|---|
| `eval_answer_entropy.py` | Teacher-forced entropy on the pass@8 MATH-500 traces: answer tokens and full trace. |
| `eval_bond_annotate.py` | Label reasoning steps with the bond types of Chen et al. |
| `eval_budget_forcing.py` | Budget forcing on MATH-500: what does each model believe after B thinking tokens? |
| `eval_llama_bonds.py` | CoT bond structure (Chen et al. |
| `eval_llama_budget_forcing.py` | Budget forcing for the Llama arm: what does each model believe after B tokens? |
| `eval_llama_passk.py` | pass@k for the Llama arm (Llama-3.2-1B students of DeepSeek-R1-Distill-Llama-8B). |
| `eval_llama_teacher_forced_kl.py` | Teacher-forced KL for the Llama arm (Llama students). |
| `eval_reflection_benchmarks.py` | Reflection vs success with more traces, and reflection on more benchmarks: RD (alpha 0.15) vs LKD. |
| `eval_teacher_forced_kl.py` | Teacher-forced comparison of teacher and students on held-out AM-DeepSeek traces. |

## SAE checks

| Script | What it does |
|---|---|
| `sae_norm64_gate.py` | Are the SAE's top-512 ReasonScore features live on RD's own training text, read exactly as the RD trainer reads them? |
| `sae_norm64_gate_perfeature.py` |  |
| `sae_norm64_health.py` | Health check for SAE checkpoints (pilots and the full run). |
| `sae_norm64_reason_score.py` | Runs the repo's scripts/reason_score.py unchanged, with the cached-arrow dataset reader from train_sae_norm64.py (the repo loader's offline cache lookup fails here). |

## Mechanistic interpretability

| Script | What it does |
|---|---|
| `mi_ablation.py` | SAE feature patching and suppression with matched controls. |
| `mi_llama_exp2_feature_breakdown.py` | Exp 2 · Feature breakdown: which of the 196 RD features did RD's student gain on, and what are they? |
| `mi_llama_exp3_feature_function.py` | Exp 3 · Feature function transfer: does a feature do the same job in the student as in the teacher? |
| `mi_llama_exp4_student_attribution.py` | Exp 4 · Student attribution overlap: do the students route reasoning-word prediction through the same teacher features as the teacher does? |
| `mi_llama_exp5_cka.py` | Exp 5 · Layer similarity (CKA): is RD's student more teacher-like overall, or only on the RD features? |
| `mi_llama_students.py` | Llama students: do they carry the teacher's ReasonScore SAE features? |
| `mi_qwen_crosscoder.py` | Exp 1 + Exp 5 (docs/mi_qwen_students.md): one shared feature dictionary for the students, read off per model. |
| `mi_qwen_diffs.py` | Exp 4 (docs/mi_qwen_students.md): where did RD's extra training change the network, relative to LKD-continue? |
| `mi_qwen_patching.py` | Exp 3 (docs/mi_qwen_students.md): P_R by model and activation patching RD_mod -> LKD-continue, teacher-forced. |
| `mi_qwen_student_causal.py` | Qwen students: do they use the teacher's RD-feature directions? |
| `mi_qwen_student_probe.py` | How well can each Qwen student linearly read out the teacher's RD features? |
| `mi_qwen_students_common.py` | Shared pieces of the Qwen student MI suite (docs/mi_qwen_students.md): models, traces, step boundaries, metric. |
| `mi_qwen_teacher_newsae.py` | Does the SAE's ReasonScore feature set matter to the Qwen teacher? |
| `mi_steering.py` | SAE feature steering with matched controls. |

## Analyses (print the summaries behind reported numbers)

| Script | What it does |
|---|---|
| `analyze_answer_entropy.py` | Answer-token entropy, RD vs LKD, self- and cross-scored. |
| `analyze_basic_qwen.py` | Basic Qwen evals (1 sample per question): RD vs LKD (and base), paired. |
| `analyze_bonds.py` | CoT bond structure, geometry and entropy dynamics (step labels: Chen et al. |
| `analyze_budget_forcing.py` | Summarise scripts/eval_budget_forcing.py: RD vs LKD at each budget, paired per question. |
| `analyze_difficulty_trend.py` | Accuracy difference by Omni-MATH difficulty level, and its linear trend. |
| `analyze_hard_B.py` | AIME 2024, HMMT Feb 2025, BRUMO 2025, CMIMC 2025; 4 samples, 16k. |
| `analyze_llama_answer_entropy.py` | Llama arm: answer-token entropy on GSM8K finished traces, RD - LKD paired per question. |
| `analyze_llama_budget_forcing.py` | Analysis of scripts/eval_llama_budget_forcing.py (Llama arm). |
| `analyze_llama_outcomes.py` | Llama pass@8 outputs re-read with the outcome split (committed wrong / stopped in thinking / truncated) and by MATH level. |
| `analyze_llama_passk.py` | Summarise scripts/eval_llama_passk.py: LKD vs RD on the Llama arm, paired per question. |
| `analyze_llama_teacher_forced.py` | Analysis of scripts/eval_llama_teacher_forced_kl.py (Llama arm). |
| `analyze_mi_ablation.py` | Analysis of scripts/mi_ablation.py. |
| `analyze_mi_llama_students.py` | Analysis of scripts/mi_llama_students.py (probe phase). |
| `analyze_mi_qwen_teacher_newsae.py` | Analysis of mi_qwen_teacher_newsae.py: the repo's analyze_mi_ablation (patch + sfull) pointed at this folder, plus reflection in the sfull generations (reasoning-marker words per 1k words of thinking, paired per question |
| `analyze_mi_steering.py` | Analysis of scripts/mi_steering.py (feature steering with matched random controls). |
| `analyze_processbench.py` | ProcessBench: RD (alpha 0.15) vs LKD, earliest-error identification. |
| `analyze_qwen_passk.py` | Qwen pass@8 (MATH-500, AIME-25): RD vs LKD, paired per question. |
| `analyze_rd_newsae_head.py` | Does the pre-trained RD head carry signal, or did it settle on "everything off"? |
| `analyze_reflection_coupling.py` | Is RD's extra reflection linked to success? |
| `analyze_september_qwen.py` | GSM8K, MMLU, ARC-C, HellaSwag (thinking and non-thinking): RD (alpha 0.15) vs LKD and base. |
| `analyze_teacher_forced.py` | Summarise scripts/eval_teacher_forced_kl.py output: per-region means and paired tests. |

## Launchers

| Script | What it does |
|---|---|
| `run_all_analyses.sh` | Regenerates every summary behind a number reported in the paper, from the raw outputs in eval_outputs/. |
| `run_hard_math.sh` | Harder benchmarks A -> B -> C, in venv_fla. |
| `run_mi_llama_exp3_5.sh` | Chains Exp 5 -> 3 -> 4 (Llama students). |
| `run_mi_qwen_students.sh` | Qwen student MI suite (docs/mi_qwen_students.md). |
| `run_rd_newsae_after_suite.sh` | After run_rd_newsae_suite.sh finishes: LKD-continue MATH-500 @32k with seed 43 (sampling-noise check). |
| `run_rd_newsae_characteristics.sh` | Characteristics for RD moderate (after its pass@8): step labels + embeddings, then answer-token entropy, for LKD and RD moderate together. |
| `run_rd_newsae_math500.sh` | MATH-500 @32k for RD high then moderate (run from repo root). |
| `run_rd_newsae_math500_low.sh` | Queued after run_rd_newsae_math500.sh: waits for the moderate eval to end, then MATH-500 @32k for low. |
| `run_rd_newsae_suite.sh` | Full eval suite for RD moderate (final_step_94), same settings as each LKD-continue run. |
| `run_sae_norm64_full.sh` | Full run (weights-only saves) + health check of each checkpoint as it appears. |
| `run_sae_norm64_gate.sh` |  |
| `run_sae_norm64_pilots.sh` | 5 pilots x 10M tokens: train (weights only) -> health check -> delete weights (disk). |
| `run_sae_norm64_teacher_checks.sh` | Teacher and student checks of the RD feature set, in GPU order: calibration -> teacher ablation and attribution -> student read-out -> teacher generation with the features removed. |
| `run_september_eval.sh` |  |
