# ttf-ternary: agent notes

Trainer for ternary ({-1, 0, +1}) language models with two-timescale threshold
flips (TTF): the weights stay packed at 1.6 bits and the optimizer state is a
low-rank accumulator, so large models train on one consumer GPU. The paper
(PDF and LaTeX) is in `paper/`; every result behind it is a record in
`results/runs.jsonl`.

## Setup and checks

- Training and the GPU tests need Linux with an NVIDIA GPU (CUDA, Triton).
  macOS and Windows cannot train; the CPU test suite runs anywhere.
- Install for development: `pip install -e ".[data,test]"`
  (add `[qwen]` for Qwen3.5/3.8 models; `[export]` for the `.ttf` writer).
- CPU checks: `pytest -q -m "not gpu"` — this is what CI runs.
- Full checks on a CUDA machine: `pytest -q` (tests marked `gpu` included).
- First run: prepare data, then the three demo modes from `recipes/demo-15m.toml`
  (see the README quickstart). `python scripts/seed_demo.py` writes fake runs in
  the real formats so the results commands can be tried with no GPU and no data.

## Layout

- `ttf/` — the package. `train.py` is the entry point
  (`python -m ttf.train --recipe NAME --out-dir DIR`, all flags in `args.py`,
  presets and defaults in `config.py`); `results.py` is the results database;
  `eval.py` is the training-time validation loss; `q38/` is the Qwen3.8
  Flash-Next MoE trainer; `export/` writes `.ttf` files for ttf-home.
- `scripts/` — `results.py` (the database CLI: `table`, `diff`, `curves`,
  `show`, `ingest`), `seed_demo.py`, `data/` (dataset preparation),
  `eval/` (fixed-window final eval, generation benchmarks and scoring),
  `infer/` (packed inference and `.ttf` export), `analysis/` (checkpoint and
  spectrum inspection, including `inspect_ckpt.py`), `prof/` (step profilers).
- `recipes/` — ready-made configs (`demo-15m`, `scratch-110m`, `continue-27b`).
- `results/runs.jsonl` — the database; `docs/` — formulas and option history.

## Rules that matter

- Records are append-only. Never rewrite a line in a records file; a correction
  is a new record whose `supersedes` names the old id (`ttf/results.py`).
- Each run writes `<out-dir>/records.jsonl`, `<out-dir>/metrics.jsonl` (one line
  per step plus eval lines), and atomically saved `ckpt.pt` blobs
  (`model`/`opt`/`cfg`/`step`/`mode` keys). Inspect any checkpoint with
  `python scripts/analysis/inspect_ckpt.py CKPT [--hist]`.
- Compare runs through the database, not by eye: `diff RUN_A RUN_B` shows the
  config keys that differ and each run's result metrics; `curves DIR... --metric
  M` aligns a metric from each run's `metrics.jsonl` by step.
- Validation numbers are only comparable on the same fixed windows
  (`scripts/eval/final_eval.py`, `scripts/eval/compare.py`); keep new evals on
  that footing and record the script in the result's `eval` field.
- Converted checkpoints enter training with `--init-ckpt` (fresh weights, new
  optimizer) or `--resume` (same run continued); do not mix the two.
