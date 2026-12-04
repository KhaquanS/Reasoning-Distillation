# Qwen student mechanistic interpretability: what the RD alignment term does inside the student

Started 2026-11-23. Scripts `scripts/mi_qwen_*` (shared code in `mi_qwen_students_common.py`), launcher
`scripts/run_mi_qwen_students.sh`, outputs `eval_outputs/mi_qwen_students/{diffs,patching,crosscoder}/`,
dictionaries in `checkpoints/mi_qwen_crosscoder/` (not in git).

Behaviour this explains: on questions both models solve, RD_mod's thinking has +2.0 pp more self-reflection steps
than LKD-continue (RUN_LOG 8ai; replicated on OlympiadBench, MMLU-think, HellaSwag-think). Already established, not
repeated here: RD encodes the teacher's RD features slightly better at hs[13] (probe R^2 0.422 -> 0.441), but ablating
that subspace hurts RD *less* than LKD (RUN_LOG 8ah, pre-registered, failed).

## Models and the dose contrast
anc = LKD epoch 1 (start of every run below), lkd = LKD-continue, rd_low / rd_mod / rd_high = new-SAE RD with
alpha 0.05 / 0.15 / 0.40. All see the same 12,032 rows.

First result (Exp 4 weights, before any other phase ran): the three RD runs' weight updates agree with each other
(cosine 0.95-0.995 per layer) and partly with LKD-continue's (0.64-0.75); the part that grows with alpha is
concentrated in layers 9-12, peaking at layer 12, whose output is what RD's head reads. Contrasts reported for every
test below: **rd_mod vs lkd** = what the paper compares; **rd_high vs rd_low** = the alpha dose (same run settings).

## Metric
P_R = probability the model gives to starting a reflection step, at step boundaries of fixed text
(`mi_qwen_students_common.py`): the step-labelled MATH-500 traces of RUN_LOG 8n (one finished trace per question from
LKD and from RD_mod, 426 questions), every model run on both trace sets. Reflection-onset tokens fixed on the fit half
(even question index): first tokens of steps that are >= 50% self-reflection with >= 100 occurrences
(`reflection_tokens.json`). Test = odd questions. Statistics: per-question means, bootstrap over questions.

## Pre-registered expectations (written before any result except Exp 4 weights)
**Exp 4 - weight diffs** (`mi_qwen_diffs.py weights`). Descriptive.

**Exp 3 - P_R by model and activation patching** (`mi_qwen_patching.py`).
- Prerequisite: P_R(rd_mod) - P_R(lkd) > 0, CI above 0. If not, the teacher-forced metric does not see the behaviour
  and Exp 3 is reported as such.
- Attribution: rd_high - rd_low > 0 (CI above 0) = the RD term raises P_R; otherwise the gap belongs to the run.
- Patching (descriptive): the layer at which patching RD's full residual stream into LKD first recovers half the gap,
  and the boundary-only profile. Expectation: recovery rises through layers 9-13.

**Exp 1 - shared dictionaries** (`mi_qwen_crosscoder.py`; crosscoder + pooled SAE, hs[13], 32,768 latents, BatchTopK k=64).
- Few or no model-exclusive latents (relative decoder norm < 0.1 or > 0.9) between lkd and rd_mod; more skew for
  lkd -> rd_low (run) than for rd_low -> rd_high (term).
- Reflection-enriched latents (pooled SAE) are more active on reflection tokens in rd_mod than in lkd on the same
  text ("RD amplifies existing reflection features"); prediction for the dose pair: rd_high > rd_low.

**Exp 5 - teacher-feature transfer** (same script, `transfer`). Best correlation of each teacher RD feature with a
student latent: rd_mod > lkd and rd_high > rd_low on the rd set, larger than the same differences on the
density-matched random set.

## Results
(filled in as phases finish; analysis files under `eval_outputs/mi_qwen_students/*/analysis.txt`)

**Exp 3 - P_R by model** (213 test questions x 2 trace sets). anc 0.0963, lkd 0.0969, rd_low 0.1080, rd_mod 0.1081,
rd_high 0.1082. rd_mod - lkd +0.0112 [+0.0105, +0.0119]: the teacher-forced metric sees the behaviour (prerequisite met).
Dose rd_high - rd_low +0.0002 [+0.0001, +0.0003] p=0.003: CI above 0, so by the pre-registered attribution rule the
RD term raises P_R.

**Exp 3 - activation patching** (100 test questions x 2 trace sets; LKD 0.0919, RD_mod 0.1027, gap +0.0108). LKD-continue
run with RD_mod's layer-L output at every position; P_R gained by LKD (share of the gap): layers 0-11 below +0.001
(< 0.08), layer 12 +0.0015 (0.14), 13 +0.0028 (0.26), 14 +0.0044 (0.41), 15 +0.0058 (0.54), 16 +0.0069 (0.64),
21 +0.0090 (0.84), 23 +0.0119 (1.10). The gain builds up across layers 12-23, fastest in 12-16; half the gap is
reached at layer 15 (expected by layer 13: not met). No single layer carries it.

**Exp 1 - shared dictionaries** (held-out 1.54M tokens per model; FVE crosscoder 0.755-0.765, pooled SAE 0.754-0.762,
L0 ~68, dead 30 / 0 of 32,768). No model-exclusive latents in any pair: all 32,768 crosscoder latents have relative
decoder norm in 0.3-0.7 (sd 0.002-0.005); decoder cosine lkd vs rd_mod median 0.997. Pooled SAE firing rates on identical
text: 29 of 29,594 live latents change by more than 2x between lkd and rd_mod. RD does not add features; it reweights
existing ones (prediction met).
Reflection-enriched latents (top 512 by reflection/other activation, 17.5x enriched), mean activation on reflection
tokens, paired over traces: rd_mod vs lkd +4.4% [+4.3, +4.6]; rd_low vs lkd +1.3%; rd_high vs rd_low +9.8%.
Control added after the pre-registration (label_stats.pt, aggregate ratios): random live latents on reflection tokens
rd_mod vs lkd -1.5%, rd_high vs rd_low +4.2%; all latents +0.9% / +6.4%; the reflection latents on other tokens +0.6% /
+6.3%. So rd_mod vs lkd is reflection-specific (~+6% over random), while about half of rd_high vs rd_low is a general
alpha-driven rise in activation on reflection-step tokens. Enrichment of the reflection latents rises monotonically
with alpha: lkd 17.5, rd_low 17.9, rd_mod 18.2, rd_high 18.5. P_R rises with alpha
as well (Exp 3), by a smaller relative amount.

**Exp 5 - teacher-feature transfer** (291,912 tokens). Best correlation with a student latent, teacher RD features:
lkd 0.591, rd_low 0.592, rd_mod 0.594, rd_high 0.598; rd_mod - lkd +0.0035 [+0.0026, +0.0045], rd_high - rd_low
+0.0058 [+0.0046, +0.0071]. Random teacher features: all differences ~0 (p 0.38, 0.69). Prediction met: small, specific
to the RD features, increasing with alpha.

**Verdict.** (1) RD students have a higher propensity to start a reflection step than LKD-continue (P_R +0.011), made
of existing reflection features reweighted (no new features) and built up across layers 12-23. (2) The RD term has an alpha-dependent footprint at the
aligned layer hs[13]: reflection latents become more selective and teacher RD features are tracked better (random
controls flat), and P_R rises with alpha (CI above 0).
