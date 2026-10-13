# AURAA-trial

Asynchronous, Unified, Reliability Aware Attention model.

This is a testbed comparing a **Decoupled Perceiver with Active Reliability Masking and Logarithmic Temporal ALiBi** against a parameter-matched **early-fusion Transformer baseline**. It uses paired ECG/PPG/ABP waveforms plus sparse, irregular EHR data. See `Spec.md` for the design.

## Setup (identical on laptop and GPU box)

```bash
python3 -m pip install --user uv          # once, if uv isn't installed
uv sync --extra cpu --extra mimic         # laptop / CPU
uv sync --extra cuda --extra mimic        # GPU box (CUDA 12.8 wheels; change the index in pyproject.toml if needed)
uv run pytest                             # full test suite (~1 min on CPU)
```

`uv.lock` pins every dependency, so `uv sync` on the ssh box reproduces this environment exactly. Only the torch flavour differs between the two machines.

## Running

Everything goes through one CLI. Configs are deep-merged left to right, and `--set` applies dotted overrides.

```bash
M=configs/exp/mimic3.yaml
uv run auraa suite  --config configs/base.yaml $M                        # the real experiment (GPU box)
uv run auraa train  --config configs/base.yaml $M --kind novel --seed 0 --task ihm
uv run auraa eval   --config configs/base.yaml $M
uv run auraa report --config configs/base.yaml $M                        # -> reports/<run_name>/summary.md
uv run auraa parity --config configs/base.yaml $M                        # parameter counts
uv run auraa suite  --config configs/base.yaml configs/exp/smoke.yaml    # CPU pipeline smoke test (synthetic)
```

Pipeline: `data` (build the MIMIC-III store) → `train` (pretraining, then fine-tuning, per model / seed / task) → `eval` → `report`.

Evaluation cells, all on the test split, for each task / seed / model:

| cell | what | samples |
|---|---|---|
| `clean` | no perturbation | `all`, `paired`, `ehr_only` and `wave_only`, reported separately |
| `noise` | fraction ρ of waveform tokens corrupted, per noise type | samples with a waveform |
| `channel` | waveform channels removed | samples with a waveform |
| `gap` | long-gap stress: EHR events from the last *h* hours hidden | all |
| `attention` | token drowning: attention mass flowing to EHR vs its share of tokens | paired |
| `reliability` | novel model only: does r flag the injected corruption? | samples with a waveform |

Metrics are AUROC/AUPRC (macro over labels for phenotyping) with patient-level bootstrap 95% CIs.

Hypotension tasks also get a no-model reference row in `clean`: **`current_map`**. Its score is −(mean arterial pressure over the last 60 s of the input window), so lower pressure means higher risk. It shows how much the models add beyond the current blood-pressure level.

**Synthetic data is for testing only.** It is generated on the fly from (seed, subject, window), and nothing is written to disk. It exists so the tests and the smoke run can exercise every code path. No real results come from it.

### Pre-training objective

`L = L_wave + ehr_weight · L_ehr + λ · L_consistency`. Each batch draws one waveform masking strategy and one EHR masking strategy (`train.mask` in the config):

| | strategy | hides | target |
|---|---|---|---|
| wave | `random` | `wave_ratio` of all (channel, patch) tokens | clean raw patches (MSE) |
| wave | `channel` | one whole channel per sample | ″ |
| wave | `block` | a contiguous `block_s` span on all channels | ″ |
| EHR | `random` | `ehr_ratio` of the valid events (≥1, never all) | code (CE), lab value (MSE), note embedding (cosine) |
| EHR | `anchor` | every event in the last `anchor_horizon_h` | one of them (an abnormal lab if present, else the most recent event), predicted from older history |

Both masks are applied in one encoder pass. To reproduce the spec-literal objective, set `wave_strategies: [random]`, `wave_probs: [1.0]` and `ehr_weight: 0`.

## Checkpointing & resuming

Every stage is resumable. **After any interruption, rerun the same command.**

| Layer | Mechanism |
|---|---|
| Data | The MIMIC-III store is written as one part per subject, in parallel (`data.mimic3.workers`). Finished parts are skipped on rerun, and `_COMPLETE` marks the whole store. Filtered clinical tables and the vocab are cached. |
| Training | `runs/<run>/<model>/seed<k>/<stage>/ckpt/`: `last.pt` after every epoch, `best.pt` by validation score. Saves are atomic. Resume happens at epoch granularity and is exact (bit-identical to an uninterrupted run on the same device). A run is refused if its data/model config differs from the saved one, unless you pass `--force`; train-loop settings such as `epochs` may change. Finished runs write `DONE.json` and are skipped. |
| Evaluation | `results/<run>/<exp>/<model>/*.json`, one file per cell, keyed by params + seed + checkpoint SHA256 + eval config. Cached cells are skipped; `--overwrite` recomputes them. |
| Progress | `PROGRESS.md` holds the human-readable build log and resume point. |

On the GPU box, run long jobs in tmux or with nohup:

```bash
tmux new -s auraa 'uv run auraa suite --config configs/base.yaml configs/exp/mimic3.yaml 2>&1 | tee -a ../dataset_private/auraa/mimic3.log'
```

## MIMIC-III (data, tasks, labels)

Tasks, labels and the train/val/test split come from the **MIMIC-III benchmark** (Harutyunyan et al., [mimic3-benchmarks](https://github.com/YerevaNN/mimic3-benchmarks)). We don't define labels ourselves.

| task | label | prediction time t\* |
|---|---|---|
| `ihm` | in-hospital mortality | 48 h after ICU admission |
| `decomp` | death within the next 24 h | hourly; every `decomp_stride_h`-th hour is kept |
| `pheno` | 25 acute-care phenotypes (multi-label) | end of the ICU stay |

For each sample, the inputs are:
- **Waveform:** the 5 minutes ending at t\*, taken from the MIMIC-III Waveform Database Matched Subset (ECG II, PLETH, ABP; resampled to 100 Hz). If no record covers t\*, the sample is **EHR-only**.
- **EHR:**
  - the benchmark's 17 clinical variables (numeric values, charttime as in the benchmark);
  - medications (INPUTEVENTS_MV/CV);
  - optional note embeddings (no discharge summaries).

  Medications and notes are included only if `STORETIME` ≤ t\*.

Samples missing one modality are kept, and evaluation reports them separately.

```bash
# prerequisites: MIMIC-III v1.4 CSVs, mimic3wdb-matched, mimic3-benchmarks run through split_train_val
# 1. edit paths in configs/exp/mimic3.yaml
uv sync --extra cuda --extra mimic --extra text
uv run auraa embed-notes --config configs/base.yaml configs/exp/mimic3.yaml   # optional
uv run auraa data        --config configs/base.yaml configs/exp/mimic3.yaml   # -> data_store/mimic3
uv run auraa suite       --config configs/base.yaml configs/exp/mimic3.yaml
```

**Data use agreement:** on a shared machine, keep everything MIMIC-derived in one directory only you can read (`umask 077`, `chmod 700`; check with `ls -ld` and `getfacl`). That covers raw files, benchmark output, the store, checkpoints, per-sample predictions (which include subject IDs) and logs. That directory is `../dataset_private`, a sibling of the repo; the config's paths are relative to the repo root, so run commands from there. Permissions don't stop administrators (root); if your agreement doesn't allow that, use a machine only you control. `.gitignore` also blocks data file types as a safety net. Only aggregate reports should leave the private directory.

The adapter is tested on a fake benchmark, waveform and clinical layout (`tests/test_mimic3.py`). It has not yet been run on the real data.

## VitalDB (prototype data: open access, intra-operative)

This is the data for the small prototype. MIMIC-III stays for the final model. Tasks and label definitions (`data/vitaldb.py`):

| task | label | prediction time t\* |
|---|---|---|
| `hypo5` / `hypo10` / `hypo15` | hypotension **onset**: MAP < 65 mmHg for ≥ 60 s starting within the next 5/10/15 min. No label if MAP was already < 65 in the 60 s before t\*, or if MAP is mostly missing. MAP is a 2-s mean of the arterial waveform; implausible values are ignored for labelling only. | every 5 min during surgery (cases with an arterial line) |
| `aki` | post-op AKI (KDIGO creatinine): rise ≥ 0.3 mg/dL within 48 h, or ≥ 1.5× baseline within 7 days. Baseline is the last pre-op creatinine. No label without a post-op value. | end of surgery |

**Inputs:**
- **Waveform:** the 5 minutes of ECG II / PLETH / arterial pressure ending at t\*, at 100 Hz.
- **EHR:** labs known by t\* (lookback 14 days), plus drug infusion rates as numeric events (start, stop, or a rate change ≥ 50%). Up to 256 events per sample (`max_M`), because 64 would drop the pre-op creatinine.

**Cohort and split:**
- A fixed subset of 3,000 cases (`max_cases`), sampled by patient and saved as a list.
- Train/val/test split by patient.
- Each case is **downloaded once** into `cache_dir/raw/`. Changing horizons, stride or labels rebuilds the store without network.

```bash
uv sync --extra cuda --extra mimic --extra vitaldb
uv run auraa suite --config configs/base.yaml configs/exp/vitaldb.yaml                          # GPU box: 3,000 cases
uv run auraa suite --config configs/base.yaml configs/exp/vitaldb.yaml configs/exp/vitaldb_dry.yaml   # laptop: 20 cases
```
Everything is written under `../dataset_private/vitaldb` (`vitaldb_dry` for the dry run).

## Layout

```
src/auraa/
  cli.py            commands: data / train / eval / report / suite / parity / embed-notes
  config.py         every setting (dataclasses + YAML)
  data/
    store.py        shared data contract + on-disk store (one part per subject)
    mimic3.py       MIMIC-III benchmark + matched waveforms -> store
    vitaldb.py      VitalDB (hypotension onset, post-op AKI) -> store; per-case download cache
    synthetic.py    test-only synthetic source (in memory)
    dataset.py      PyTorch dataset: subsets, noise, channel/EHR drops, collate
    noise.py        waveform corruption (motion / flatline / drift)
  models/
    layers.py       attention, CT-RoPE, Log T-ALiBi, time embeddings, tokenizers
    base.py         shared model API + pre-training decoders
    novel.py        Decoupled Perceiver (reliability masking, Log T-ALiBi)
    baseline.py     early-fusion Transformer
    __init__.py     build_model + parameter-parity sizing
  losses.py         task loss, masking strategies, pre-training objective
  train.py          resumable trainer + pretrain -> finetune orchestration
  evaluate.py       experiment cells, diagnostics, result cache
  metrics.py        predict, AUROC/AUPRC, patient-level bootstrap
  report.py         tables + plots from the result cache
  utils.py          seeding, atomic writes, device, CSV log
configs/            base.yaml (spec-size), exp/{mimic3,vitaldb,vitaldb_dry,smoke}.yaml
tests/              one file per area (data, layers, models, masking, train, eval, mimic3, vitaldb)
```
