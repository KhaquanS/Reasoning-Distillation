# Run log

What was run for the paper, how, and what it produced. Every number below comes from a tracked summary file under
`eval_outputs/`; `bash scripts/run_all_analyses.sh` regenerates them from the raw outputs, and `results/README.md` maps
each paper section to its files.

Hardware: local RTX 4090 (24 GB) unless stated; RD training on a Vast RTX A6000. Environment: Python 3.12.3,
torch 2.9.1+cu128, transformers 5.8.0, datasets 4.4.1, math-verify 0.9.0 (`requirements-lock.txt`); long-context runs
(harder benchmarks, ProcessBench, SAE training, mechanistic interpretability) in `venv_fla` (flash-linear-attention
0.5.2 + fla-core 0.5.2 + einops 0.8.2 on top of the same environment).

## 1. Models and data
- Teacher Qwen3.5-4B (8-bit when it supplies training targets). Students Qwen3.5-2B.
- Training data: AM-DeepSeek R1 traces, `user\nassistant` text, 2,048 tokens. Rows 0-40,000 for stage 1, rows
  40,000-52,031 for stage 2. Held-out text for every teacher-forced measurement comes from rows 531,000+.
- Second family (section 12): Llama-3.2-1B students of DeepSeek-R1-Distill-Llama-8B, epoch 2 of LKD and RD.

## 2. Evaluation harness (`custom_eval/`)
- Math scoring (`docs/math_evaluation.md`): **strict** = the final `\boxed{}` after `</think>`; **lenient** also
  credits the last box of a trace that stopped inside thinking. A clipped box, an empty box or a box inside thinking
  is never the parsed answer.
- On the math benchmarks generation stops per sample at the first complete final answer outside `<think>`
  (`custom_eval/answer_stopping.py`, `generation.stop_at_final_answer`). The GSM8K / MMLU / ARC-C / HellaSwag set runs
  without it and uses the harness's per-question score (`docs/september_eval.md`).
- Each sample ends as one of: correct, committed wrong, stopped inside thinking (EOS before `</think>`), truncated at
  the cap.
- Qwen sampling: T 1.0, top_p 0.95, top_k 20, seed 42 (reset per model and benchmark).
- RD vs LKD is always paired on the same questions: bootstrap CI over questions and exact sign tests on discordant
  questions. Analyses: `scripts/analyze_basic_qwen.py` (1 sample), `analyze_qwen_passk.py` (8 samples).

## 3. Logit KD (LKD)
- Stage 1: rows 0-40,000 from the base model (`configs/train/qwen_logit_kd.yaml`).
- Stage 2, **LKD-continue**: rows 40,000-52,031 from stage 1 (`configs/train/qwen_logit_kd_continue.yaml`). Same
  settings as RD's training (section 5) apart from the alignment term; `tests/test_logit_kd.py` checks this.
- Checkpoints on the Hub, `Khaquan/qwen-khaquanS-distillations` (`qwen-logitKD-final/qwen_logit_kd{,_continue}/epoch_1`).
  LKD-continue is the baseline in every Qwen comparison below.

## 4. The SAE
- Site: teacher output of layer 16 (`hidden_states[17]`), each activation rescaled to norm 64 (as RD's alignment
  loss reads it). 40,960 latents (16 x 2,560). Training: `scripts/train_sae_norm64.py` (the repo's SAE code with the
  norm-64 input and an LR schedule from the measured tokens per step), `configs/train/sae_norm64_*.yaml`.
- Health check on held-out text (40 rows, `scripts/sae_norm64_health.py`, `eval_outputs/rd_newsae/sae/eval.txt`):
  fraction of variance explained (FVE), active latents per token (L0), latents that never fire, and reasoning latents
  (>= 20 tokens, > 50% of activation mass on reasoning-vocabulary tokens).
- Sparsity pilots, 10M tokens each:

  | input | L1 | FVE | L0 | never fire | reasoning latents |
  |---|---|---|---|---|---|
  | norm 64 | 5.0 | -0.66 | 0.1 | 0.92 | 0 |
  | raw | 0.0015 | -0.63 | 39.9 | 0.01 | 0 |
  | norm 64 | 0.0005 | +0.67 | 4104 | 0.00 | 34 |
  | norm 64 | 0.0015 | +0.37 | 788 | 0.00 | 41 |
  | norm 64 | 0.005 | -0.44 | 29 | 0.03 | 0 |

- Full run: norm 64, L1 0.003, 150M tokens, 6 h (`checkpoints/qwen_sae_norm64/full_l1_003/final/sae.pt`): FVE +0.544,
  L0 77, 84% of latents never fire on held-out text, 43 reasoning latents.
- ReasonScore ranking of the latents on 10,000 rows (`scripts/sae_norm64_reason_score.py`). RD uses the top 196.
- Targets on RD's own training text, read exactly as the RD trainer reads them (`scripts/sae_norm64_gate.py`,
  `eval_outputs/rd_newsae/sae/gate.txt`, 62,871 tokens): top-512 density 1.53e-2, 512/512 features on for >= 20 tokens,
  12% of target mass on reasoning-vocabulary tokens (0.017 of the text). Llama SAE for reference: 3.7e-3, 191/196.

## 5. ReasonDistill (RD) training
- Starts from LKD stage 1 plus a pre-trained alignment head (`checkpoints/rd_newsae_student_init`); trains on rows
  40,000-52,031, 94 optimizer steps (batch 1 x accumulation 128).
- Loss: logit KD (T 4, weight 0.30) + cross-entropy (0.75) + alpha x alignment. Alignment: student layer-12 output
  (`hidden_states[13]`) -> head (LayerNorm + linear) -> the teacher's 196 SAE feature values; MSE + presence (0.30) +
  rank (0.15).
- alpha 0.05 / 0.15 / 0.40 = `configs/train/rd_newsae_{low,moderate,high}.yaml` (RD_low / RD_mod / RD_high). RD_mod is
  the RD of the paper; all three are reported for MATH-500 and the mechanism measures.
- Code: commit `a25867d` (branch `awesomeReasonDistill`), run from this repo's root (README "Models and checkpoints").
- Head pre-training (`scripts/train_rd_newsae_head.py`, 1,000 rows from 30,000-39,000, head only;
  `eval_outputs/rd_newsae/head_check.txt`, held-out): loss 0.069 (constant head 0.213, untrained head 1.99),
  R^2 0.554, AUC 0.902 for "feature on".

## 6. Accuracy: RD vs LKD-continue
MATH-500, 32,768 tokens, 1 sample (`eval_outputs/rd_newsae/eval/analysis_*.txt`): LKD-continue 0.780.

| | strict | RD - LKD (95% CI) | p |
|---|---|---|---|
| RD_low | 0.756 | -2.4 pp [-6.6, +1.6] | 0.27 |
| RD_mod | 0.746 | -3.4 pp [-7.8, +1.0] | 0.14 |
| RD_high | 0.742 | -3.8 pp [-8.0, +0.4] | 0.085 |

LKD-continue sampled again with seed 43: 0.770 (-1.0 pp vs seed 42 [-5.2, +3.2]; RD_low / mod / high are -1.4 / -2.4 /
-2.8 pp from it, all n.s.).

RD_mod on the other benchmarks (`eval_outputs/rd_newsae/eval_mod/*/analysis.txt`):

| benchmark | setting | LKD | RD | RD - LKD |
|---|---|---|---|---|
| MATH-500 | 4,096 tokens, 1 sample | 0.540 | 0.522 | -1.8 pp [-5.8, +2.2] |
| AIME-25 | 32,768 tokens, 1 sample | 0.167 | 0.200 | +3.3 pp [-10.0, +16.7] |
| MATH-500 | 8 samples, 8,192: pass@1 / pass@8 | 0.628 / 0.858 | 0.633 / 0.846 | +0.5 pp / RD-only 9 vs LKD-only 15 questions |
| MATH-500 | solved on all 8 samples | 128 | 154 | RD-only 78 vs LKD-only 52, sign p=0.028 |
| AIME-25 | 8 samples: pass@1 / pass@8 | 0.104 / 0.233 | 0.108 / 0.233 | +0.4 pp / tie |
| OlympiadBench (658) | 16,384, 1 sample | 0.363 | 0.380 | +1.7 pp [-1.7, +5.0] |
| AIME-24, HMMT-25, BRUMO-25, CMIMC-25 (130) | 16,384, 4 samples | 0.083 | 0.088 | +0.6 pp [-1.9, +3.3]; pass@4 0.192 both |
| Omni-MATH, difficulty >= 6 (500) | 16,384, 1 sample | 0.074 | 0.060 | -1.4 pp [-4.0, +1.2] |
| GSM8K / MMLU / ARC-C / HellaSwag | thinking, 1,000 each | 0.809 / 0.683 / 0.840 / 0.462 | 0.791 / 0.701 / 0.817 / 0.475 | -1.8 / +1.8 / -2.3 / +1.3 pp, all n.s. |
| GSM8K / MMLU / ARC-C / HellaSwag | no thinking | 0.768 / 0.539 / 0.664 / 0.370 | 0.763 / 0.546 / 0.675 / 0.373 | -0.5 / +0.7 / +1.1 / +0.3 pp, all n.s. |
| ProcessBench (1,600) | official F1, 1 sample | 0.460 | 0.459 | no split differs (p >= 0.53) |

Base Qwen3.5-2B on the same 1,000-question sets, thinking: 0.379 / 0.619 / 0.815 / 0.456.

Budget forcing (`scripts/eval_budget_forcing.py`; MATH-500, 4 samples; at budget B every unfinished sample is closed and
its answer read greedily; `eval_outputs/rd_newsae/eval_mod/budget_forcing/analysis_vs_lkd.txt`). Strict accuracy LKD /
RD: B 512 0.058 / 0.035 (-2.3 pp, p=0.0001), 1024 0.217 / 0.202 (n.s.), 2048 0.395 / 0.387 (n.s.), 4096 0.529 / 0.528
(n.s.). Forced accuracy: no significant difference at any budget.

## 7. Teacher accuracy (Qwen3.5-4B, MATH-500)
8,192 tokens, 500 questions: strict 0.432 (56.6% truncated). 32,768 tokens, first 120 questions: 0.725 (26.7%
truncated); on the same 120, LKD-continue 0.783, RD_mod 0.725 (`eval_outputs/teacher_qwen4b{,_32k}/analysis.txt`).

## 8. Reasoning style
- Steps labelled with the Chen et al. 2026 prompt (normal operation, deep reasoning, self-reflection, exploration),
  Qwen3.5-4B annotator (`scripts/eval_bond_annotate.py`), on finished traces from the existing evaluation outputs.
- MATH-500, one finished pass@8 trace per question (426 questions; `eval_outputs/rd_newsae/eval_mod/bonds/analysis.txt`):
  reflection share LKD 16.99% / RD 18.91%, exploration 4.33% / 4.81%, normal operation 78.33% / 75.86%.
- Questions both models answer correctly (`eval_outputs/rd_newsae/reflection_more/analysis.txt`), RD - LKD in
  reflection share: MATH-500 +2.05 pp [+1.15, +2.96] (342 questions, up to 4 traces each), OlympiadBench +2.23 pp
  [+0.98, +3.45] (178), MMLU with thinking +1.54 pp [+0.57, +2.53] (528), HellaSwag with thinking +1.36 pp [+0.06, +2.61]
  (309). The AIME sets have too few both-correct questions.
- Reflection vs success: on MATH-500, within a question, the reflection share of correct minus wrong traces is
  -0.09 pp for LKD and -0.18 pp for RD (difference -0.08 pp [-1.75, +1.56]); no benchmark shows a difference between
  the models (same file; one-trace version in `bonds/reflection_coupling.txt`).

## 9. Closeness to the teacher
- Teacher-forced on 1,000 held-out math traces, 2,048 tokens, teacher 8-bit (`scripts/eval_teacher_forced_kl.py`,
  `eval_outputs/rd_newsae/eval_mod/teacher_forced/summary.txt`), thinking tokens: KL(teacher || student) LKD 0.1950 /
  RD 0.1934 (paired -0.0018, p=0.0001); entropy 0.542 / 0.545 (teacher 0.420); NLL of the trace 0.537 / 0.538.
  At the position where thinking ends (508 traces): KL 2.24 / 2.05 (-0.195, p=0.0001).
- Answer-token entropy on each model's own pass@8 MATH-500 traces (`eval_outputs/rd_newsae/eval_mod/answer_entropy/analysis.txt`):
  first answer token 0.042 / 0.055 (+0.0135, p=0.0002), mean over answer tokens 0.024 / 0.029 (+0.0048, p=0.0018).

## 10. Teacher's reasoning features in the teacher and the students (Qwen)
- **Teacher** (`scripts/mi_qwen_teacher_newsae.py`, `eval_outputs/rd_newsae/teacher_mi/analysis.txt`). Controls:
  density-matched random SAE features (rand, 5 seeds), a random direction of the same size (randdir), and the top
  features by attribution on a separate split (attr).
  - Attribution of log P(reasoning word): 60 of the 196 RD features are in the top 200 of 40,960 (random sets 2-4);
    23 of the attribution top 50 are RD features.
  - Ablating the 196 features where a reasoning word comes next: log p(word) -0.081 vs rand [-0.095, -0.070];
    randdir -0.002; attr -0.57.
  - Ablating them during generation (200 MATH-500 questions x 2 samples, 4,096 tokens): 28% of samples loop,
    483 fewer tokens than with rand ablated, strict +8.5 pp vs rand (only 24% of unablated samples finish within the cap).
    Top 50 only: strict +5.2 pp vs rand, reasoning-marker words -0.33 per 1,000 (p=0.04). attr top 50: -1.11 per 1,000.
- **Students: linear read-out** (`scripts/mi_qwen_student_probe.py`, `eval_outputs/rd_newsae/student_probe/analysis.txt`).
  Ridge R^2 from student `hidden_states[13]` to the teacher's 196 features, 400 held-out texts: base 0.416, LKD 0.422,
  RD_low / mod / high 0.429 / 0.441 / 0.464 (+0.0069 / +0.0190 / +0.0415 over LKD; on 196 random features +0.0003 /
  +0.0007 / +0.0018); the same read-out from the teacher's own state 0.469.
- **Students: removing the feature subspace** (`scripts/mi_qwen_student_causal.py`, `eval_outputs/rd_newsae/student_causal/analysis.txt`).
  Mean-ablation of the top-k read-out directions at `hidden_states[13]`, teacher-forced, 199 texts, 4,323 reasoning-word
  positions; effect E = change in P(reasoning word) for the RD subspace minus a random-feature subspace. k=32:
  E(LKD) -1.33 pp; RD minus LKD +0.12 (RD_low, p=0.06), +0.27 (RD_mod), +0.35 pp (RD_high); base +0.69 pp. k=128:
  E(LKD) -10.28 pp.
- **Inside the students**: `docs/mi_qwen_students.md` (reflection propensity by model and by patched layer, weight
  updates, shared feature dictionaries, teacher-feature transfer).

## 11. Llama teacher: steering, patching and suppression of the RD features
DeepSeek-R1-Distill-Llama-8B, layer 19, its SAE (65,536 latents) and the 196 ReasonScore features RD-Llama aligned to.
Controls as in section 10. `scripts/mi_steering.py`, `scripts/mi_ablation.py`; `eval_outputs/mi_steering/llama_teacher/`,
`eval_outputs/mi_ablation/llama_teacher/`.
- Steering (push = fraction r of the residual norm along the summed feature directions; 200 MATH-500 x 2, T 0.6,
  4,096 tokens, k 15): base strict 0.682; RD features r +0.2 0.565, random features 0.600, random direction 0.660
  (RD features vs random features -3.5 pp [-8.2, +1.0]); r -0.2: 0.677 / 0.723 / 0.662.
- Ablating the set where a reasoning word comes next: P(word) -3.6 pp with all 177 active features (rd - rand -2.7 pp,
  p<0.001); attribution-selected features of the same count -26.3 pp. Inserting the set's activations at other
  positions: +0.17 pp.
- Ablating the whole set during generation: strict 0.735 vs base 0.682 (+5.2 pp [+1.0, +9.5]), tokens -227, cap
  0.25 vs 0.31; random 177 features 0.693; attribution top 50 0.735.

## 12. Llama arm: LKD vs RD students
Llama-3.2-1B students of DeepSeek-R1-Distill-Llama-8B, epoch 2. Native prompt `{q}\n<think>`, T 0.7, top_p 0.95, loop
detector (`llama_eval/`, `scripts/eval_llama_*.py`).
- Accuracy, 8 samples (`eval_outputs/llama_passk/summary.txt`, `outcomes_summary.txt`), LKD / RD: GSM8K (4,096)
  per-sample 0.114 / 0.116, pass@8 0.389 / 0.396; MATH-500 (8,192) 0.015 / 0.018, pass@8 0.084 / 0.094; AIME-25 0 / 0.
  Truncated: GSM8K 38.4% / 39.9% (+1.5 pp, p=0.013), MATH-500 71.5% / 74.1% (+2.6 pp, p=0.003).
- KL to the teacher on held-out text, thinking tokens < 512 (`eval_outputs/llama_teacher_forced/summary.txt`):
  0.4750 / 0.4735 (-0.0015, p=0.0001).
- Reasoning style on GSM8K, one finished trace per question, 1,260 questions (`eval_outputs/llama_bonds/summary.txt`):
  reflection 15.6% / 15.3% (p=0.15); no category differs after Holm correction. Answer-token entropy: no difference
  (`answer_entropy_summary.txt`).
- Budget forcing (`eval_outputs/llama_budget_forcing/summary.txt`), GSM8K 256-2048 and MATH levels 1-2 512-4096:
  forced RD - LKD between -2.3 and +1.6 pp; only GSM8K at 2,048 is significant (+1.6 pp, p=0.005; Holm 0.042).
- Teacher's features in the students (`eval_outputs/mi_students/llama/analysis.txt`): ridge R^2 at the aligned layer
  (`h[11]`) LKD 0.493, RD 0.514 (+0.0208; random features +0.0010); LKD over base +0.0439. Mean-ablating the
  read-out subspace, change in P(reasoning word), RD subspace minus random: k32 LKD -4.5 pp, RD -4.9 pp; RD minus LKD,
  measured against a random direction: -0.8 pp (k32), -1.1 pp (k128). GSM8K generation with the subspace removed
  (k32): 237-315 fewer tokens, accuracy unchanged.
- Follow-ups (`eval_outputs/mi_students/llama/exp{2,3,4,5}/analysis.txt`): 109 of 191 live RD features gain read-out
  R^2 in RD (top 25 carry 64% of the gain, mostly dense discourse features); feature-function transfer RD - LKD +0.003
  (p=0.09); attribution overlap with the teacher RD - LKD -0.007 (p=0.30); CKA with the teacher at `h[11]` +0.0015.
