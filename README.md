# Reasoning Distillation: ReasonDistill vs Logit KD

Distilling a reasoning teacher (Qwen3.5-4B) into a 2B student (Qwen3.5-2B) on AM-DeepSeek R1 traces, comparing plain
logit distillation (**LKD**) with **ReasonDistill (RD)**: LKD plus a loss that makes a student layer predict the
teacher's reasoning features, read from a sparse autoencoder (SAE) on the teacher. A second arm repeats the comparison
with Llama-3.2-1B students of DeepSeek-R1-Distill-Llama-8B.

## Start here
| | |
|---|---|
| `results/paper_tables.md` | every table of the paper, as numbers, with the file each came from |
| `results/README.md` | each paper section -> summary files -> the configs and scripts behind them |
| `docs/RUN_LOG.md` | what was run, how, and what it produced |
| `docs/mi_qwen_students.md` | inside the Qwen students (reflection propensity, patching, weights, shared features) |

## Layout
```
configs/        train/  eval/                     every config used for a reported run (configs/README.md)
scripts/        train_* eval_* sae_* mi_* analyze_* run_*   flat, prefix = role (scripts/README.md)
custom_eval/    evaluation harness (Qwen): benchmarks, prompts, generation, scoring, pass@k
llama_eval/     the Llama arm's evaluation harness (batched_evals)
training/ losses/ models/ data_loaders/ utils/   training code
tests/          unit tests: python -m unittest discover -s tests
docs/           run log, Qwen student analysis, LKD and harness notes
results/        paper tables and the results index
eval_outputs/   summaries (tracked) and raw per-question outputs (not tracked)
checkpoints/ logs/ cache/   local only (gitignored)
```

## Setup
- Main environment, Python 3.12: `pip install -r requirements-lock.txt`, the exact package set that produced every
  reported result (torch 2.9.1, transformers 5.8.0). `requirements.txt` / `requirements-eval.txt` are newer pins;
  results may shift slightly under them. CUDA GPU for training and generation; analyses run on CPU. Launchers use `PY`
  (default `python`): `export PY=/path/to/venv/bin/python`.
- Long-context runs (harder benchmarks, ProcessBench, SAE training, mechanistic interpretability): a second environment
  with flash-linear-attention 0.5.2 + fla-core 0.5.2 + einops 0.8.2 on top of the main one; launchers use `PYF`
  (default `venv_fla/bin/python`).
- Machine-specific locations are settings (with local defaults): `LLAMA_KD_DIR` (Llama students), `KD_BASE_DIR`
  (Llama teacher SAE + ReasonScore), `RD_TRAIN_REPO` (see below), and the usual `HF_HOME` / `HF_HUB_CACHE`.

## Models and checkpoints
- Hub, `Khaquan/qwen-khaquanS-distillations`: LKD stage 1 and LKD-continue (`qwen-logitKD-final/qwen_logit_kd{,_continue}/epoch_1`).
- Local (`checkpoints/`, not in git): the SAE `qwen_sae_norm64/full_l1_003/final/`, RD's copy of it `rd_newsae_sae/`,
  the RD students `rd_newsae_{low,moderate,high}/final_step_94/`, their start point `rd_newsae_student_init/`, probe
  tensors `rd_newsae_probe/`.
- RD was trained with the RD code at commit `a25867d` (branch `awesomeReasonDistill`), not this branch's trainer.
  To retrain or rerun the head scripts: `git worktree add ../rd_train_a25867d a25867d`, then run that checkout's
  `scripts/train.py` with `configs/train/rd_newsae_*.yaml` from this repo's root (or set `RD_TRAIN_REPO`).

## Reproduce
```bash
bash scripts/run_all_analyses.sh          # every reported summary from the raw outputs (CPU, ~4 min)
bash scripts/train_logit_kd.sh            # LKD (GPU)
bash scripts/run_sae_norm64_full.sh       # the SAE + health checks (GPU)
bash scripts/run_rd_newsae_suite.sh       # full evaluation suite for RD alpha 0.15 (GPU)
python -m custom_eval.run_eval --config configs/eval/<config>.yaml   # any single evaluation
```
The raw outputs that the analyses read (`eval_outputs/**/*.json`, about 6 GB) are not in git. Without them, the
tracked summaries are the record.
