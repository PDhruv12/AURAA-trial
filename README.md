# AURAA-trial

Asynchronous, Unified, Reliability Aware Attention: a small (~1.8M-parameter) testbed comparing a **decoupled Perceiver with learned reliability masking and logarithmic temporal ALiBi** against a parameter-matched **early-fusion Transformer baseline**, on paired waveforms (ECG, PPG, arterial pressure) plus sparse EHR. The design is in `Spec.md`; the build log, every requested deviation from it and the experiments are in `PROGRESS.md`.

Data: [VitalDB](https://vitaldb.net) (open access, surgical recordings), 3,000 cases split by patient. Tasks: hypotension onset within 5 / 10 / 15 min (`hypo5/10/15`) and post-operative acute kidney injury (`aki`).

## Results

- `reports/vitaldb_v2/report.md`: the final run (all tasks, 3 seeds, both models): clean, noise, missing-channel,
  hidden-EHR, attention and reliability tables, with paired novel − baseline tests.
- `reports/vitaldb_v2/ablate_r_hypo10.txt`: hypo10 with the reliability score replaced by `r` = 1 (no bias) or a perfect detector (`scripts/ablate_r.py`).
- `checkpoints/vitaldb_v2/`: the fine-tuned hypo10 models behind these numbers (novel + baseline, seeds 0–2).

The fix experiments before the final run (arms 2–5a) and the other analysis scripts' outputs are described in `PROGRESS.md` but not included.

## Setup

Python 3.10–3.12, [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com) (the checkpoints are LFS files).

```bash
git lfs install                       # once, before cloning; or run `git lfs pull` after cloning
git clone https://github.com/PDhruv12/AURAA-trial.git && cd AURAA-trial
uv sync --extra cpu --extra vitaldb   # GPU: --extra cuda instead of --extra cpu
uv run pytest -q                      # ~2 min on CPU
```

## Check the shipped models (CPU, ~10 min, no GPU)

Re-scores the six shipped checkpoints on 20 patients from the final run's test split (22 VitalDB cases, ~130 MB downloaded from VitalDB, so it needs internet access):

```bash
C="configs/base.yaml configs/exp/vitaldb.yaml configs/exp/vitaldb_sample.yaml"
uv run auraa data --config $C && uv run auraa eval --config $C && uv run auraa report --config $C
diff ../dataset_private/vitaldb_sample/reports/vitaldb_v2/summary.md reports/sample_check_hypo10/report.md
```

CPU runs reproduce the tables exactly. With 17 positive windows, the sample's AUROCs differ from the full test set's; it checks the pipeline and the models' behaviour. The sample inputs are scaled with the full run's training statistics (`configs/sample/meta.json`); `scripts/prepare_sample_check.py` picked the patients and exported the checkpoints.

## Retrain from scratch (GPU, hours)

```bash
uv sync --extra cuda --extra vitaldb
uv run auraa suite --config configs/base.yaml configs/exp/vitaldb.yaml        # download, train, evaluate, report
uv run auraa suite --config configs/base.yaml configs/exp/vitaldb.yaml configs/exp/vitaldb_dry.yaml   # 20-case CPU dry run
```

`suite` runs `data` → `train` (pre-training, then fine-tuning per model / seed / task) → `eval` → `report`. Every stage is resumable: after an interruption, rerun the same command. Configs merge left to right; `--set key=value` overrides one setting. `configs/exp/vitaldb_spec.yaml` reproduces the first, spec-literal run. Data and outputs go to `../dataset_private/` (a sibling of the repo).

A MIMIC-III adapter (`configs/exp/mimic3.yaml`, `src/auraa/data/mimic3.py`) is written and tested on fake data but has not been run on the real data.

## Layout

```
src/auraa/   cli.py (commands), config.py (every setting), train.py, evaluate.py, metrics.py, report.py, losses.py
  data/      vitaldb.py, mimic3.py, store.py (on-disk store), dataset.py, noise.py, synthetic.py (tests only)
  models/    novel.py, baseline.py, layers.py (attention, CT-RoPE, Log T-ALiBi), base.py
scripts/     evaluation-only analyses (ablate_r, real_artifacts, real_noise, ...) and prepare_sample_check.py
configs/     base.yaml + exp/ (vitaldb, vitaldb_sample, vitaldb_dry, vitaldb_spec, mimic3, smoke)
tests/       one file per area
```
