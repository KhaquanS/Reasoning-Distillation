# configs/

Every config here was used for a reported run, with the settings it ran with. Training:
`python scripts/train.py --config configs/train/<yaml>`. Evaluation: `python -m custom_eval.run_eval --config
configs/eval/<yaml>` from the repo root.

## train/
| Config | Run |
|---|---|
| `qwen_logit_kd.yaml`, `qwen_logit_kd_continue.yaml` | LKD: 40,000 rows, then 12,032 more (= LKD-continue, the baseline) |
| `sae_norm64_full.yaml`, `sae_norm64_pilot_*.yaml` | the SAE and its five 10M-token pilots (`scripts/train_sae_norm64.py`) |
| `rd_newsae_{low,moderate,high}.yaml` | RD, alpha 0.05 / 0.15 / 0.40 (code: commit a25867d, see the root README) |

## eval/
| Prefix | Models |
|---|---|
| `qwen_*` | LKD-continue (and base Qwen3.5-2B in `qwen_math_basic`, `qwen_passk`, `qwen_september_*`) |
| `rd_mod_*`, `rd_{low,mod,high}_math500_32k` | RD (local checkpoints in `checkpoints/rd_newsae_*`), same settings as the matching `qwen_*` config |
| `lkd_seed43_math500_32k` | LKD-continue sampled again with seed 43 (sampling-noise check) |
| `teacher_*` | the teacher, Qwen3.5-4B |
Suffixes: `math_basic` = MATH-500 @4,096 + AIME-25 @32,768; `math500_32k`; `passk` = 8 samples @8,192; `hard_A` =
OlympiadBench, `hard_B` = AIME-24 / HMMT-25 / BRUMO-25 / CMIMC-25, `hard_C` = Omni-MATH hard;
`september_{think,no_think}` = GSM8K, MMLU, ARC-C, HellaSwag; `processbench`. The `hard_*` and `processbench` runs used
`venv_fla` (see the root README).
