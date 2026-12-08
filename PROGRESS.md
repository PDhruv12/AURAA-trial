# AURAA build progress

**New session? Read `HANDOVER.md` first** (working agreements, current state, in-flight runs, backlog).

Resume point for any session (local or GPU box). Plan: `Spec.md` → phases below.
Update this file at the end of every phase: status, what exists, deviations, how to verify.

| Phase | Status | Verify |
|---|---|---|
| 0. Env + scaffolding | ✅ done | `uv sync --extra cpu --extra mimic && uv run python -c "import auraa"` |
| 1. Data pipeline (synthetic, store, splits, noise, dataset) | ✅ done | `uv run pytest tests/test_data.py` |
| 2. Shared blocks (tokenizers, attention, CT-RoPE, Log T-ALiBi) | ✅ done | `uv run pytest tests/test_blocks.py` |
| 3. Novel model | ✅ done | `uv run pytest tests/test_models.py` |
| 4. Baseline + parameter parity | ✅ done | `uv run pytest tests/test_models.py` |
| 5. Training + checkpointing | ✅ done | `uv run pytest tests/test_train.py` |
| 6. Eval suite + result cache + report | ✅ done | `uv run pytest tests/test_eval.py` |
| 7. End-to-end smoke + GPU handoff | ✅ done | `uv run auraa suite --config configs/base.yaml configs/exp/smoke.yaml` (synthetic, in-memory) |
| 8. MIMIC-IV adapter (fixture-tested) | ✅ done | `uv run pytest tests/test_mimic4.py` |
| R1. Synthetic in-memory, masking strategies, infra trim | ✅ done | `uv run pytest` |
| R2. MIMIC-III benchmark data layer, missing-modality samples, simpler layout | ✅ done | `uv run pytest` |
| R3. CT-RoPE in the naive pass (requested deviation) | ✅ done | `uv run pytest` (93 tests) |
| R4. Review fixes: masking, config checks, evaluation statistics | ✅ done | `uv run pytest` (99 tests) |
| R5. Follow-ups to the R4 review | ✅ done | `uv run pytest` |
| R7. VitalDB prototype data (hypotension onset, post-op AKI) | ✅ done | `uv run pytest` (116 tests) + 20-case dry run |
| R8. Robust normalisation (median / central-98% range, clip ±20) | ✅ done | `uv run pytest` |
| R9. Noise-robustness options + arms 2/2a/2b/3/4 configs + `scripts/diagnose_noise.py` + `scripts/compare_arms.py` | ✅ GPU runs done (`reports/exp/`); default + simplification to be decided with the user | `uv run pytest` (127 tests) + dry arms |
| R10. Arm 5a as the default, arm 5 context features removed; full all-task run `vitaldb_v2` | ✅ GPU run done (`reports/exp/summary_v2_full_run.md`, FINDINGS.md Finding 8) | `uv run pytest` (133 tests) |

> The phase logs below are history; file names in them predate the R2 restructure (mapping in Revision 2).
> **Current state = Revision 9.** Phase 8 (MIMIC-IV) is superseded: the real data is MIMIC-III.

## Spec deviations (user-requested)

| Date | Deviation from Spec.md | Requested change | How to get the spec-literal behaviour |
|---|---|---|---|
| 2026-10-15 | **Arm 5a is now the default training setup** (all datasets): `train.r_weight` 1.0 (B), `train.finetune_rho_max` 0.5 (A, both models), `train.freeze_reliability` true, `train.noise_types` [flatline, motion, step] (drift and wander held out); `eval.noise_types` adds `step` and `wander`. `configs/exp/vitaldb.yaml` now uses `run_name: vitaldb_v2`, so the spec-literal `vitaldb` runs are never reused by mistake (`compat_diff` checks data/model keys only). **Removed** `model.rel_context_stats` (arm 5) with `NOVEL_ONLY_KEYS` / `_parity_config`: no gain (FINDINGS.md Finding 7). | "make 5a baseline, remove the features, then lets do a full pretrain on all tasks" (after FINDINGS.md Findings 6–7) | `configs/exp/vitaldb_spec.yaml` (run `vitaldb`), or set `r_weight: 0`, `finetune_rho_max: 0`, `freeze_reliability: false`, `noise_types: [motion, flatline, drift]`, `eval.noise_types: [motion, flatline, drift, mixed]` |
| 2026-10-14 | **Arm 5 options (off by default):**<br>• `model.rel_context_stats`: 5 extra reliability-predictor inputs from neighbouring patches and the other channels (level vs ±1/±2 patches, edge jump, spread vs ±2, other channels' level change); +650 novel parameters (0.04%). The baseline is sized against the novel model with this option off, so it never changes the baseline.<br>• Noise types `step` (constant 2–4 × scale offset over 2–8 consecutive patches, one channel) and `wander` (continuous Hann-tapered 0.05–0.3 Hz sine over 4–12 patches). Arms 5/5a train with `step`; `drift` and `wander` are held out. Spec §2.3 lists motion / flatline / drift only. | "arm 5 makes sense. so does 5a! and wander as well" (after `reports/exp/FINDINGS.md` Findings 4–5) | `model.rel_context_stats: false` (default); `train.noise_types` / `eval.noise_types` without `step` / `wander` (defaults) |
| 2026-10-13 | **Noise-robustness training options (all off by default):**<br>• **A** `finetune_rho_max`: corrupted windows during fine-tuning, both models<br>• **B** `r_weight`: BCE of `r` against the injected-noise mask in pre-training; real-artifact tokens (clipped / flat) get no "clean" target<br>• `freeze_reliability`: naive pass + reliability predictor frozen in fine-tuning<br>• **C** `finetune_lam`: consistency term in fine-tuning<br>• `noise_types`: corruption types used in training, so some can be held out<br>Spec §3.2.2 gives `r` no direct training signal and §3.5 uses consistency only in pre-training. | "A, B, C make sense" / "Option 1 seems logical" / "do that" (arms 2 + 3 with a baseline+A reference) | Defaults (`r_weight 0`, `finetune_rho_max 0`, `freeze_reliability false`, `finetune_lam 0`, all noise types) |
| 2026-10-13 | **Extra evaluation reference (beyond the spec's novel-vs-baseline comparison):** for hypotension tasks, a no-model `current_map` row in `clean` with score = −(MAP over the last 60 s of the input window), the same test samples and the same patient bootstrap. It shows whether the models add more than the current blood-pressure level. | "add MAP" | Ignore the `current_map` rows |
| 2026-10-12 | **Naive pass (§3.2.1) uses CT-RoPE instead of a linear temporal embedding.** Naive queries sit at the same equidistant anchor times as Pass 2; `LinearTimeEmbedding` is removed. Reason: with a linear time term, attention logits are ~linear in t, so a naive latent can't focus on its own neighbourhood and the reliability predictor's "temporally nearest Z_naive latent" (§3.2.2) was effectively a global summary. | "Lets do B and remove LinearTimeEmbedding" | No switch kept (removed on request) |
| 2026-10-12 | Pre-training masking. §3.5 has MAE on (waveform) tokens only. Added waveform `channel` and `block` masking, plus EHR `random` (15%) and `anchor` masking with an EHR reconstruction loss. | "I want the diff masking strategies" | `train.mask.wave_strategies=[random] train.mask.wave_probs=[1.0] train.mask.ehr_weight=0` |

## Assumptions where Spec.md is silent (not deviations)
- Clinical queries get fixed anchor times, log-spaced over [−lookback, window].
- Log T-ALiBi slopes are fixed, log-spaced 1 → 1/8 over heads.
- Reliability "local channel statistics": per-patch log-std, HF energy, |mean|, deviation from the channel median, and two cross-channel variances.
- r is initialised near 1.
- 5 fusion layers (≈1.8M params; the spec targets ≈2M).
- The baseline's learned time embedding uses signed-log time buckets.
- Both models get the same pre-training (spec §5 "identical conditions").
- **VitalDB tasks** (spec §2.4: tasks configurable by dataset):
  - `hypo5`/`hypo10`/`hypo15` = hypotension **onset**: MAP < 65 for ≥ 60 s, excluding already-hypotensive prediction times;
  - `aki` = KDIGO creatinine criteria.
  - Labels are ours, with these fixed definitions. Mortality was left out (57 deaths in 6,388 cases), and MINS too (VitalDB has no troponin).
  - Lab `dt` is taken as the time the result was available.
- Drug infusion rates are numeric EHR events (start, stop, rate change ≥ 50%), using the same value path as labs. Target-controlled pumps change rate continuously, so every change would flood the event limit.
- The anchor masking "significant event" rule is label-agnostic: the most recent lab with |z| ≥ 2 in the last `anchor_horizon_h` before t*, else the most recent event. The horizon is measured from t* (= `window_s` on the `ehr_t` axis). A sample with no older event to predict from falls back to random EHR masking, so anchor never hides the whole EHR.
- Tasks are the MIMIC-III benchmark's (spec §2.4 lists "24-hour decompensation/mortality" and "phenotyping / multi-label" as configurable examples).
- **Long-gap stress on real data:** hide EHR events from the last *h* hours (`eval.gap_hours`), so the prediction must rely on older history.
- Missing modalities: a sample's waveform is the 5 min ending at t\*, absent if no record covers ≥50% of it on any channel. Samples with only one modality are trained on and reported separately.
- Patient-level bootstrap 95% CIs on every metric. Several samples per stay are correlated.
- EHR availability: medications and notes are included if `STORETIME` ≤ t\*. The benchmark's 17 variables use charttime, as the benchmark does; MIMIC-III labs have no STORETIME.


## Log

### Phase 0: env + scaffolding
- uv-managed env. `pyproject.toml` and `uv.lock` are committed-ready. The torch flavour is chosen by an extra: `--extra cpu` or `--extra cuda` (cu128 wheel index; edit `[[tool.uv.index]] pytorch-cuda` if the GPU box needs another CUDA version).
- uv was installed locally with `python3 -m pip install --user uv`. Binary: `~/.local/bin/uv`.
- `src/auraa/config.py` holds dataclass configs, YAML deep-merge, dotted CLI overrides and `config_hash`.
- `src/auraa/utils/` holds seeding plus RNG-state capture, atomic writes (tmp + fsync + `os.replace`), device auto-select, and a CSV/TensorBoard logger.
- Deviation: configs are flattened to `configs/base.yaml` plus `configs/exp/*.yaml` instead of separate `data/` and `model/` subfolders.

### Phase 1: data pipeline
- `data/store.py`: one on-disk format for every source. Waves are float16 `.npy` shards, memory-mapped. EHR is ragged `.npz`, there is an `index.parquet`, and `meta.json` holds normalisation stats computed on train subjects only. Writing `_COMPLETE` last marks the store as finished, so generation is skipped if the store already exists.
- `data/synthetic.py`: ECG/PPG/ABP waveforms with planted structure.
  - `y_task1 = z_wave AND z_ehr`, where z_ehr is a single sparse "lactate" lab placed 1–48 h in the past (24–72 h in long-gap mode).
  - `y_hypo` is a MAP slide in the ABP. `y_arrhythmia` is AF-like RR irregularity without P-waves.
- `data/noise.py`: motion / flatline / drift / mixed corruption on exactly `round(rho·C·P)` cells. Deterministic per (seed, sample, rho, type). Returns a ground-truth mask.
- `data/dataset.py`:
  - Noise modes: fixed eval noise, per-epoch training noise, and clean+noisy pairs for consistency.
  - Channel drop is done through `wave_valid`; a missing EHR modality gives an M=0 tensor with no placeholder tokens.
  - EHR is truncated to the most recent `max_M` events.
  - `collate` is in the same file; there is no separate `collate.py`.

### Phase 2: shared blocks
- `models/attention.py`: a single MHA with an additive bias and a validity mask, using SDPA or a manual path that returns weights.
  - Query rows with no valid key are temporarily unmasked and then zeroed, so there's no NaN in forward or backward. Nk=0 short-circuits.
  - Pre-LN cross-attention and self-attention blocks.
- `models/positional.py`:
  - CT-RoPE: periods are log-spaced from 5 s to 3 days. Angles are computed in **float64**, because float32 broke shift invariance at day-scale offsets.
  - Log T-ALiBi: fixed slopes log-spaced 1 → 1/8, with a β cap.
  - Linear time embedding for the naive pass.
  - Signed-log bucketed learned time embedding for the baseline.
- `models/tokenizers.py`: grouped Conv1d patcher plus channel embedding; EHR is code embedding + type embedding + gated MLP(value) + gated text projection. Both models share these.

### Phase 3: novel model (`models/novel.py`)
- Naive pass → reliability MLP over [token ‖ nearest naive latent ‖ 6 local stats incl. cross-channel variances] → `r ∈ [eps, 1]`, `log r` bias → robust pass with CT-RoPE.
- The clinical bottleneck uses Log T-ALiBi. **Assumption:** clinical queries sit at fixed signed-log-spaced anchors over [−lookback, window].
- Fusion uses global Log T-ALiBi over T_global. The head mean-pools.
- The reliability output bias is initialised so that r≈1 at the start.
- `models/common.py`: the shared `EncoderModel` API (`encode` → `Encoded`, `classify`) and an `MAEDecoder` used by both models, so the pretraining budget is fair.
- `losses.py`: task BCE; MAE over hidden clean patches (hidden tokens are fully removed from attention); consistency MSE on `Z_wearable` (clean target under stop-grad, configurable).

### Phase 4: baseline + parity
- `models/baseline.py`: early concat, learned time embedding, N self-attention layers with key masks, mean pool.
- `models/param_match.py`: picks the baseline's depth and FFN width automatically. With the defaults (5 fusion layers) the novel model has ~1.81M encoder params and the baseline 8 layers × FFN 536, a +0.14% difference. The decoder is excluded from the count.

### Phase 5: training + checkpointing (`train/`)
- `CheckpointManager`:
  - `last.pt` is saved every `ckpt_every_steps`, at each epoch end, and on SIGINT/SIGTERM.
  - A rolling `step_*.pt` history keeps `keep_last` files; `best.pt` tracks the best checkpoint.
  - Writes are atomic. If `last.pt` is corrupt, loading falls back to the newest intact history file.
- Each checkpoint holds: model, optimizer, scheduler, GradScaler, all RNG states, trainer counters (epoch, batch_in_epoch, step, best, patience), config, config hash and git SHA.
- `Trainer.fit()`:
  - Resumes automatically.
  - Refuses to resume on a config-hash mismatch unless forced.
  - Skips runs that are already complete (`DONE.json`).
  - Supports mid-epoch resume through a deterministic `EpochSampler`.
- **Exact resume is verified bit-for-bit** (novel and baseline fine-tuning, novel pretraining, and with dropout).
  - Bug found and fixed along the way: each new DataLoader iterator drew a seed from the global torch RNG. Every loader now gets a private seeded generator.
- AMP uses bf16 where the GPU supports it, otherwise fp16 + GradScaler. It's CUDA only.

### Phase 6: eval suite + result cache + report
- `pipeline.py`: `ensure_data` → `train_all` (checks parity first; pretraining is shared across tasks) → `evaluate_all`. Every stage skips completed work.
- Cells per (task, seed, model):
  - `clean`
  - `noise` (ρ × type)
  - `channel` (drop sets)
  - `longgap` (long-gap store, with and without EHR)
  - `attention` (base and long-gap stores)
  - `reliability` (novel only)
- `eval/cache.py`: one JSON per cell under `results/<run>/<exp>/<model>/`. The key hashes params, seed, **checkpoint SHA256** and the eval-config hash, so a retrained checkpoint invalidates its old cells automatically. Writes are atomic.
- `eval/attention_analysis.py` reports:
  - EHR attention mass per layer vs. the EHR token share
  - attention mass on the planted anchor event
  - the reliability-detection AUROC of (1−r) against the true corruption mask
- `eval/report.py` writes `reports/<run>/summary.md`, `all_cells.csv`, and PNGs (noise curves, channel ablation, EHR attention by layer).
- `config_hash` is now stage-aware: fine-tune-only fields don't invalidate a pretrain resume, and bookkeeping fields (ckpt freq, workers) are ignored.
- CLI: `uv run auraa {data,parity,train,eval,report,suite,mimic4} --config ... --set k=v`.
  - Deviation: this replaces the separate `scripts/*.py` from the plan.
  - Configs: `configs/base.yaml` (full spec size) and `configs/exp/smoke.yaml`.

### Phase 7: end-to-end smoke (CPU) + GPU handoff (2026-10-12)
- `uv run auraa suite --config configs/base.yaml configs/exp/smoke.yaml` completed in about 10 min on CPU: data, pretraining, fine-tuning for both models, 36 eval cells, and the report (`reports/smoke/`).
  - The config is a small one: 60 s windows, d=64, 3 pretrain + 8 fine-tune epochs, 1 seed, task1.
- Rerunning the same command takes 4.6 s: data is skipped, training is skipped (`DONE.json`), 0 new eval cells.
- Real kill test: SIGTERM at step 45, which isn't a periodic save step, so the signal handler wrote `last.pt`. The rerun resumed at epoch 1 / batch 10, and its val metrics matched the uninterrupted run digit for digit.
- Smoke results are under-trained and single-seed, so they are **not conclusive**:
  - clean AUROC: novel 0.788, baseline 0.749
  - ρ=0.5 mixed noise: novel 0.733, baseline 0.683
  - ρ=0.75 flatline: novel 0.649, baseline 0.658
- The plan's sanity check called for AUROC > 0.75 for both models at ρ=0. The novel model passes; the baseline (0.749) misses it narrowly at this training budget.
- GPU handoff instructions are in the README: `uv sync --extra cuda --extra mimic`, then `auraa suite --config configs/base.yaml`, run under tmux.

### Phase 8: MIMIC-IV adapter (`data/mimic4.py`)
- Pipeline: WFDB records (multi-frequency aware, resampled to 100 Hz) → subject split before windowing → chunked filtering of hosp/icu tables, cached as parquet in `<store>_cache/` → vocab (top labs + vitals, top inputevents + "other") built from train subjects → windows that meet `min_valid_frac` → shared store.
- Labels:
  - Death within 24 h of window end.
  - Next-window MAP < 65 for ≥ 60 s. NaN if there's no next window or no ABP.
  - Heart Rhythm AF/flutter/VT/SVT within ±1 h. NaN if rhythm wasn't charted.
  - `WindowDataset(task=...)` drops windows with NaN labels for that task.
- Text uses radiology notes only (discharge notes would leak the outcome). Embeddings come from the offline `auraa embed-notes` command (MiniLM, `--extra text`).
- `tests/test_mimic4.py` builds a fake database with the real directory layout and table schemas: 8 subjects, a WFDB record each, plus admissions, patients, labevents, chartevents and inputevents. It checks gaps, all three labels, subject filtering, the cache, and that both models run.
- **Not yet run on real MIMIC-IV.** Expect to adjust `channel_names` aliases, itemids and paths once on the GPU box.

## Open issues / next steps
1. **Run the full config on the GPU box** (3 seeds × 2 tasks). The smoke results above can't support claims about either hypothesis.
2. In the smoke run, the reliability predictor isn't yet discriminative:
   - detection AUROC 0.56 (mixed) / 0.68 (flatline)
   - mean r ≈ 0.16–0.25 even on clean tokens
   - Nothing supervises r directly; it only gets signal through the task and consistency losses.
   - Possible fixes (these would be spec deviations): a small calibration/regulariser term on r, or longer pretraining.
3. At smoke scale neither model latches onto the sparse EHR anchor:
   - the novel model's anchor attention mass is about uniform
   - dropping EHR costs only about 0.03–0.05 AUROC
   - Watch this at full scale. If it persists, tune `tau` / `beta` and the clinical query anchors.
4. Not yet implemented:
   - supervised training-time noise augmentation is off (`train.train_rho_max=0`) for both models, so robustness comes only from architecture and pretraining
   - only the MIMIC-IV radiology note path exists

## Revision 1 (2026-10-12)

**Synthetic data is test-only and in-memory.**
- `SyntheticSource` (`data/synthetic.py`) generates windows on demand from (seed, subject, window) behind the same reader interface as the MIMIC-IV `StoreReader` (`meta`, `index`, `get`). Nothing touches the disk.
- Labels come from their own RNG stream, so the base and long-gap variants share subjects, labels and waveforms and differ only in EHR timing.
- `build_synthetic_store`, the synthetic `data_store/`, and the "full synthetic experiment" config are gone.
- `configs/base.yaml` now holds spec-size defaults with `source: mimic4`. `configs/exp/smoke.yaml` is the only synthetic config, and it's a pipeline test.
- The long-gap and anchor-attention cells run only on synthetic data; they have no MIMIC-IV counterpart yet.
- `auraa data` builds the MIMIC-IV store. The separate `auraa mimic4` command was removed.

**Masking strategies (user-requested, see "Spec deviations").**
- `losses.py`: one wave strategy (`random` / `channel` / `block`) and one EHR strategy (`random` / `anchor`) are drawn per batch, and both masks go into a single encoder pass.
- New `EHRDecoder` (code CE + lab value MSE + note embedding cosine) next to the waveform decoder. Both share `DecoderCore` (cross-attention with CT-RoPE).
- Encoders take `hide_ehr`; hidden events are removed from attention. A test checks that their content can't influence the encoder.
- `tests/test_masking.py` (21 tests).

**Brought back in line with the spec.**
- The consistency loss is now the literal `||Z_w(X) − Z_w(X_noisy)||²` with gradients through both branches. It was stop-grad on the clean side, which I had added unasked.
- Removed the fine-tune noise augmentation (`train_rho_max`), which wasn't in the spec.

**Infrastructure trimmed.** Removed:
- rolling `step_*.pt` history, `keep_last`, and the corrupt-checkpoint fallback (`train/checkpoint.py` deleted)
- mid-epoch resume: the `EpochSampler` start offset, `batch_in_epoch`, `ckpt_every_steps`, and the SIGINT/SIGTERM handler. Resume is now at epoch granularity and still bit-exact (tested).
- the stage-aware config hash. It's replaced by `compat_diff`, which refuses a resume or reuse only when the `data`/`model`/`seed` config differs (`--force` overrides). Train-loop settings may change.
- the TensorBoard mirror and dependency (CSV log only), the MPS device path, and the fp16 GradScaler path (AMP is bf16 if the GPU supports it, otherwise fp32)
- the toggles `consistency_stopgrad` and `pretrain_baseline`, plus dead code (`WindowDataset(max_items)`, `load_weights`)
- the hand-written per-experiment report sections. `report.py` now does a generic mean ± std table per experiment, plus the noise-sweep and EHR-attention plots.

**Fixed.** The anchor-attention metric is now only computed for synthetic data. On MIMIC, code 0 is just the most frequent lab, so the metric meant nothing there.

## Revision 2 (2026-10-12): MIMIC-III benchmark, missing modalities, simpler layout

**User decisions:**
- Real data and evaluation use the **MIMIC-III benchmark** tasks (ihm, decomp, pheno) on the **MIMIC-III Waveform Matched Subset**.
- **MC-MED** is planned as external validation; its adapter isn't built yet.
- Results are reported for paired, EHR-only and waveform-only samples (MedFuse-style).
- No extra baselines (MedFuse and Raindrop rejected).
- Artifacts stay in the input and aren't flagged.
- MIMIC-IV was dropped as the main dataset: its waveform DB has only 200 records.

**Data layer.**
- `data/mimic3.py` reads the benchmark label lists, so we no longer derive any labels ourselves. For each sample it builds:
  - the waveform window ending at t\*, read from multi-segment WFDB records with gaps, with a 1 s margin around the resampling;
  - the EHR known at t\*.
- Preprocessing is parallel over subjects (fork pool) and resumable per subject.
- Store redesign (`data/store.py`): one part per subject; samples without a waveform store none; a reader cache keeps at most 32 parts open; `meta["tasks"]` maps task name to label columns, and heads are sized from it.
- Bugs found by the fixture tests and fixed:
  - an EHR-only first record crashed `write_part`;
  - per-task splits were merged instead of concatenated;
  - resampling edge ringing at window starts.
- Removed: the MIMIC-IV adapter and its config, our own label definitions, sliding windows, the window cap, the synthetic long-gap generator mode, and the anchor-attention metric.

**Evaluation (`evaluate.py`, `metrics.py`):**
- `clean` cells per modality subset;
- `noise`, `channel` and `reliability` on samples with a waveform;
- `gap` long-gap stress;
- `attention` on paired samples;
- patient-level bootstrap CIs everywhere.

`report.py` shows mean ± std over seeds, or the bootstrap CI for a single seed.

**Layout simplified**, from 31 to 20 source files:

| was | now |
|---|---|
| `models/{positional,attention,tokenizers}.py` | `models/layers.py` |
| `models/common.py`, `models/param_match.py` | `models/base.py`, `models/__init__.py` |
| `data/{schema,splits,store}.py` | `data/store.py` (+ splitter in `synthetic.py`) |
| `utils/{seed,io,device,logging}.py` | `utils.py` |
| `train/trainer.py` + training half of `pipeline.py` | `train.py` |
| `eval/{cache,attention_analysis}.py` + eval half of `pipeline.py` | `evaluate.py` |
| `eval/metrics.py` | `metrics.py` |
| `eval/report.py` | `report.py` |
| `data/mimic4.py` | `data/mimic3.py` |

**Tests:** 92 pass. `test_blocks.py` was renamed `test_layers.py`. `test_mimic3.py` is new and uses a fake benchmark, waveform and clinical layout: 8 subjects, variable-layout WFDB records with a gap and a segment without ABP.

**Next:**
- run on the real MIMIC-III data on the GPU box (expect path/alias fixes);
- MC-MED adapter for external validation.

## Revision 4 (2026-10-12): review fixes (masking, config checks, evaluation)

**Masking (`losses.py`).**
- EHR `anchor` horizon is measured from t* (`ehr_t >= window_s - anchor_horizon_h`), not from the window onset.
- `anchor` is used only if a sample has a recent event AND older history; otherwise it falls back to `random`, so the whole EHR is never hidden.

**Config checks (`train.py`, `evaluate.py`).**
- Reusing a finished pretrain/finetune run and evaluating a checkpoint now both run `compat_diff` against the checkpoint's saved config. A mismatch is refused unless `--force`.
- Before this, a changed `model.tau`/`beta`, RoPE periods or anchor times (non-persistent buffers) was silently applied to old checkpoints.

**Evaluation.**
- `metrics.py`: AUROC/AUPRC are now computed in numpy (identical to sklearn, ties included, tested), about 8× faster, because the bootstraps call them thousands of times.
- `eval.n_boot` default 200 → 1000.
- Paired comparison: each cell's per-sample predictions are cached (`.npz` next to the JSON). `compare_task` runs a paired patient-level bootstrap of macro AUROC(novel) − AUROC(baseline), averaged over seeds, and caches it under `_paired/`. The report adds a "Paired comparison" table (Δ, 95% CI, one-sided P(Δ ≤ 0), seed std) under each experiment.
- Attention: `ehr_mass_ratio_*` = EHR attention mass / EHR share of the sequence, per sample (1 = uniform). The raw mass is not comparable across models: the novel model's share is fixed at 1/3 by design. The attention cell now analyses a fixed-seed random sample of patients instead of the first subjects of the sorted test set. The report plots the ratio.
- `eval_hash` includes `eval.batch_size` (it changes which samples the attention cell sees); version bumped, so old cached cells are recomputed.

## Revision 5 (2026-10-12): follow-ups to the R4 review
- **Locations are not configuration.** `config.LOCATION_KEYS` (`data.store_dir`, `data.mimic3.*`) are ignored by `compat_diff` and left out of `eval_hash`. Moving the store or copying `runs/` to another machine no longer refuses checkpoints or recomputes cells.
- **Cheap config checks.** `DONE.json` now records the training config. `train.run_config` reads it (older runs fall back to the checkpoint), so checking finished runs and evaluating fully cached runs no longer loads every checkpoint. `evaluate_all` loads a checkpoint only when a cell needs computing.
- **Multiple comparisons.** The paired table adds Holm-adjusted p-values (`p_holm`), computed over all paired cells of a task, next to the per-cell one-sided p. A bootstrap p of 0 is shown as `< 1/n_boot`.
- Removed the raw per-layer `ehr_mass_L*` attention values. Only the per-layer ratio and the overall means are reported.


## Revision 6 (2026-10-12): GPU resume fix
- First run on the GPU box: every resume failed with `TypeError: RNG state must be a torch.ByteTensor`. `last.pt` was loaded with `map_location=<cuda>`, which moved the saved RNG states to the GPU. The fix is to load resume checkpoints on CPU (model and optimizer state still go to the model's device via `load_state_dict`) and to force CPU in `utils.set_rng_state`.
- The tests now run on CPU (`device=cpu` in `tiny_config`), because the exact-resume tests compare weights bit for bit and CUDA kernels aren't guaranteed deterministic.

## Revision 7 (2026-10-13): VitalDB prototype data
- **Why:** this ~2M-parameter model only tests ideas. VitalDB is open access (no credential wait) and has the inputs in our form. MIMIC-III and MC-MED stay for the final model.
- **`data/vitaldb.py`:**
  - The public cases, labs and track tables are cached as parquet.
  - A fixed subset of `max_cases` (3,000) is sampled by patient with a seed. The list is saved, and changing the size or seed is refused.
  - **Each case is downloaded once** (`.vital` file opened once through the `vitaldb` package) into `cache_dir/raw/<caseid>.npz`: 100 Hz float16 waveforms plus sparse drug events. Store rebuilds are offline.
  - The store is built per patient, in parallel and resumable (as for MIMIC-III). The split is by patient.
- **Checked against the real API before building:**
  - track names and counts (ECG II 6,355, PLETH 6,157, ART 3,645 cases);
  - signal row 0 = case-table time 0;
  - 34 lab names, no troponin;
  - KDIGO AKI 290/4,270 (6.8%).
- **Wiring:**
  - `VitaldbCfg`; source `vitaldb` in `data/__init__.py`;
  - `configs/exp/vitaldb.yaml` (3,000 cases, `ehr_lookback_h: 336`, CT-RoPE max period 14 days);
  - `configs/exp/vitaldb_dry.yaml` (laptop: 20 cases, tiny model, separate paths);
  - extra `vitaldb`.
- `assign_subject_splits` moved to `data/store.py`. `eval_hash` now keeps every data setting except paths (`config.without_paths`), so label-definition changes invalidate cached cells.
- **Tests:** `tests/test_vitaldb.py` (13), no network:
  - hypotension onset, horizon, too-short dips, already-low, missing MAP;
  - both KDIGO rules, the 48 h / 7 d limits, baseline fallback;
  - EHR cut at t\*, a lab arriving mid-surgery, drug start/jitter/change/stop;
  - a case without an arterial line;
  - split by patient;
  - **zero downloads on rebuild**;
  - resume; parallel = sequential; fixed subset;
  - models on every task.
- **Laptop dry run on the real API** (20 cases, `vitaldb_dry.yaml`): data → pretrain → finetune (hypo10, aki) → 46 evaluation cells → report, exit 0.
  - Prevalence: hypo5 2.8%, hypo10 4.3%, hypo15 7.4%; AKI 0/15 (expected 6.8%, too few cases to see it).
  - All samples have both modalities, and ABP is present in hypotension windows.
  - Raw cache is **~1.3 MB per case** (≈ 4 GB for 3,000; earlier estimate 15 GB). Store is ~176 KB per window.
- **Finding 1: `max_M` 64 → 256 for VitalDB.** Samples have a median of ~85 and a maximum of ~240 EHR events, mostly intra-op blood gases plus drug changes. Keeping the 64 most recent **dropped the pre-op creatinine (the AKI baseline) in 6 of 11 AKI samples.** `max_M` is configurable in the spec (§2.2).
- **Finding 2: memory.** With a 360 + 256 token sequence, one training step needs ~1 GB per 8 samples on CPU (dry-size model), so batch 32 was killed (out of memory) on the 7 GB laptop. `vitaldb_dry.yaml` uses batch 8. On the GPU box (spec-size model, batch 32) expect a few GB of GPU memory. If the GPU has < 16 GB and runs out, use `--set train.batch_size=16`.
- **Current-MAP reference** (`evaluate.current_map_cells`; user-requested, logged under "Spec deviations"): hypotension tasks only, cached as `clean` cells with model `current_map`. It runs on the 20-case dry store; with 7 test windows from one patient the numbers aren't meaningful. Test: `test_current_map_reference`.
- **Why labels and not the raw value:** the hypotension label *is* the future MAP, thresholded the standard way (event = MAP < 65 for ≥ 1 min). Regressing MAP would be a different, spec-changing task, dominated by normal-range minutes. AKI is defined relative to baseline creatinine (KDIGO). Possible later: future MAP as an auxiliary regression target.

- **GPU-box fix (pandas):** `uv.lock` had resolved two pandas versions, 2.3.3 and 3.0.6, depending on which extras were synced. On pandas 3, `Series.to_numpy()` can return a read-only array, and `vitaldb.map_1hz` wrote into it ("assignment destination is read-only"). Fixed in two places:
  - `to_numpy(copy=True)` in `map_1hz`;
  - `pandas>=2.1,<3` in `pyproject.toml`, so every machine and extra combination now gets the same tested 2.3.3.
- **Normalisation bug (found from `wave_recon = 0.0045` on the GPU box):**
  - **Cause:** mean/std scaling over all train samples was dominated by device glitches. ~0.15% of PPG/ABP samples sit up to 25,680 / 64,224, and ECG spikes reach 642. Stored stds were ECG 21.8, PPG 933, ABP 2,195, against a real spread of ~0.3 / 10 / 23. Every normal signal became nearly constant, so reconstruction was trivially easy.
  - **Fix (`data/store.py: NormStats`):**
    - centre = median, scale = (p99 − p1) / 4.653 (equals the std for clean signal), from a bounded seeded subsample of train values per channel and per lab feature; parts store samples and `finalize_store` merges them;
    - the IQR was tried first and rejected: ECG is mostly flat baseline, so the IQR (0.095 mV) pushed normal QRS peaks to z ≈ 16–20, and 8% of ECG patches hit the clip;
    - normalised waveforms are clipped to ±`data.wave_clip` (20), so artifacts stay visible (saturated) without dominating.
  - **Dry store after the fix:** scales ECG 0.325 / PPG 10.5 / ABP 23.4; only ~0.2% of patches hit the clip (the real glitch rate); train `wave_recon` ≈ 1.6 at step 20.
  - **Tests:** `test_norm_stats_robust_to_artifacts` (0.2% glitches don't change the scale; merged parts = direct), `test_waveform_normalisation_is_clipped`.
  - **Effect on existing stores:** `stats.npz` and `meta.json` must be rebuilt. For VitalDB that's offline from the raw cache.
- Open: on the 20-case dry run, validation `wave_recon` was ~12 after one epoch, with a single validation patient (no ABP) whose signal power matches train. That's not diagnosable at this size; check validation `wave_recon` on the 3,000-case run (it should be order 1 and falling).

## Revision 9 (2026-10-13): why the novel model failed under noise, and the fixes
**Findings** (full VitalDB run + `scripts/diagnose_noise.py` on hypo10, 3 seeds):
1. **Flatlined ABP is read as hypotension.** The novel model's predicted risk on no-event windows rises +0.074 (≈3.4× its clean mean); the baseline's rises +0.019. Motion noise barely moves either; AKI is unaffected.
2. **Fine-tuning destroys pre-training's noise invariance.** Relative change of `Z_wearable` under noise: pretrained 0.07–0.14 vs fine-tuned 0.32–0.94.
3. **`r` is broken by design.** ln r is a softmax shift, so a uniform `r` is a no-op and its level gets no gradient. One seed saturated at `r` = 0 (eps) for every token, and that is the seed that collapsed. Detection AUROC is ≈ 0.5 except weakly for flatline.
- Training itself was healthy: validation AUROC for the novel model was ≥ the baseline's on every task.

**Fixes** (user-requested, off by default; see "Spec deviations"):
- `losses.reliability_targets` / `reliability_loss` (B), with real-artifact tokens excluded from the clean targets (option 1).
- `losses.finetune_loss` (C).
- Dataset `augment_rho`, `return_clean`, `noise_types` (A, held-out types).
- `Trainer` freezes `naive`, `reliability` and `q_naive` when `freeze_reliability` is on.
- `train.source_run`: `pretrain_from` (reuse pre-training) and `kind_from` (reuse a whole model kind). A reused kind skips pre-training lookup, because its source may itself have borrowed pre-training (regression test for exactly that chain).
- **Configs:**
  - `configs/exp/vitaldb_fix_arm2.yaml`: baseline (existing pre-training) + A; novel new pre-training with B, fine-tuned with A and frozen `r`; training noise = flatline + motion (drift held out); hypo10 only.
  - `configs/exp/vitaldb_fix_arm3.yaml`: arm 2 + C, reusing arm 2's novel pre-training and its whole baseline.
  - Each arm has its own `run_name`, so runs, results and reports never overwrite each other.
- **Tests:** `tests/test_robustness.py` (8): training noise types, augmentation determinism and clean val, `r` targets skipping real artifacts, the B loss reaching `r`, C for the novel model only, frozen params unchanged, run reuse and the reuse chain.
- **Dry arms** (20 cases, laptop) ran end to end. The diagnostic resolves reused runs.

- **Frozen reliability path, two follow-ups (2026-10-13):**
  - **Known gap, kept on purpose: the shared `patcher` is NOT frozen.**
    - `freeze_reliability` freezes `naive`, `reliability` and `q_naive`. But the reliability predictor reads the patch tokens `x` from the shared `WavePatcher`, directly and through `z_naive`.
    - The patcher keeps training through the robust pass, so `r`'s token inputs can shift during fine-tuning. The patch statistics are computed from raw signal and don't shift.
    - **Measured on the 20-case dry arm 2:** the patcher moved 6% (relative), mean |Δr| = 0.007, correlation 1.000, flatline detection AUROC 0.769 → 0.775. Negligible, but that fine-tuning was only 2 small epochs.
    - **Decision:** keep it for now and check on the GPU run (compare `diagnose_noise.py` table 3 for arm 2 against its pretrained `r`).
    - **If it matters:** give the reliability path a frozen snapshot of the pretrained patcher, stored as buffers (not parameters, so parity is unaffected), while the robust pass keeps the trainable patcher. Freezing the patcher outright would also stop task adaptation of the waveform tokens.
  - **Frozen modules stay in eval mode:** `Trainer` re-applies `.eval()` to them after every `model.train()`, so dropout in the naive pass no longer adds noise to `z_naive` / `r` during fine-tuning. `test_frozen_reliability_path_does_not_change` covers both the unchanged weights and the deterministic `r` in train mode.
- **Ablation arms so each fix can be attributed** (user: "2a and 2b makes sense, so we can track what actually helps"). Arm 2 bundles several changes for the novel model: new pre-training with B, consistency pre-training without drift, A, and freezing. A gain there can't be attributed. All arms below are hypo10, 3 seeds, fine-tuning only (no new pre-training), and all reuse **arm 2's baseline** (baseline + A):

  | Arm | Config | Novel pre-training | Novel fine-tuning | Isolates |
  |---|---|---|---|---|
  | 2a | `vitaldb_fix_arm2a.yaml` | original run `vitaldb` (no B) | A only | effect of A on the novel model (vs run `vitaldb`) |
  | 2 | `vitaldb_fix_arm2.yaml` | new: B, no drift | A + frozen `r` | (bundle) |
  | 2b | `vitaldb_fix_arm2b.yaml` | arm 2's | A, `r` not frozen | effect of freezing (vs 2) |
  | 3 | `vitaldb_fix_arm3.yaml` | arm 2's | A + frozen `r` + C | effect of C (vs 2) |
  | 4 | `vitaldb_fix_arm4.yaml` | arm 2's | A + C, `r` not frozen | effect of freezing with C on (vs 3); added by the user. Trained its own baseline (no `kind_from`), so its Δ column is against a re-trained baseline |

  - **Remaining confound:** B and "pre-training without drift" come from the same new pre-training. Separating them needs one more novel pre-training (B off, drift held out); only worth it if B turns out to matter.
  - Arms 2a/2b/3 need arm 2 finished first, because they reuse its baseline and/or pre-training.
- **`scripts/ablate_r.py` (2026-10-14; user: "I want to test if r bias helps or no"):** eval-only, changes no model or training code. It re-scores a run's novel fine-tuned checkpoints on the report's noise cells with `r` replaced by: `learned` (normal), `ones` (ln r = 0, so no reliability bias), or `oracle` (eps on injected-corrupt tokens, 1 elsewhere, i.e. the ceiling for the bias). It prints AUROC per mode, the baseline for reference, and paired bootstrap Δ (learned − ones, oracle − learned). Aggregate only.
  - **Result, arm 2** (`reports/exp/ablate_r_arm2.text`, hypo10, 3 seeds): the bias carries the flatline robustness. Removing it (`ones`) drops flatline ρ=0.75 from 0.790 to 0.645 (learned − ones +0.145 [+0.110, +0.179]), and `learned` ≈ `oracle`. On drift (held out) the bias adds nothing (+0.003 to +0.006, n.s.): partial detection (`r` ≈ 0.5–0.7 on drifted tokens) barely reweights them. Yet `oracle` restores drift to near clean (ρ=0.75: 0.791 vs learned 0.725, baseline 0.734). So the mechanism works and drift **detection** is the bottleneck, not the softmax or the robust pass. Motion: no effect either way.
- **Write-up of the arm results: `reports/exp/FINDINGS.md`** (user: "I want these results about ablation of r to be stored so I can say that r did help in flatline").
- **Next: drift / motion detection.** Two eval-only checks first (no model change): `ablate_r.py --powers 2 4 8` (sharpened r^K: is drift ranked right but too soft?) and `scripts/r_severity.py` (`r` vs. how large each token's corruption really was). Model changes to the reliability predictor are proposals until the user picks one.
- **Faster evaluation (2026-10-14; user: "is something unnecessary happening" → "all"). No method change; cache keys unchanged, so existing cached cells stay valid:**
  - each distinct test input (`evaluate.cell_data_key`) is built once and every checkpoint (all seeds, both models) is scored on the same batches (`metrics.predict_many`). Cells with identical inputs share that pass: noise ρ = 0 (×4 types) = channel drop "none"; gap 0 h = clean "all"; attention = clean "paired"; reliability = noise at the same ρ/type (+ the `r` hook);
  - per-cell bootstrap CIs only with a single seed (the report shows mean ± std otherwise; the paired bootstrap is unchanged);
  - motion noise: one `sosfilt` call for all motion cells of a window instead of one per cell, same random-draw order, so the noise is bit-identical (2.7× faster at ρ = 0.75).
  - Checked: synthetic and dry VitalDB evals give the same metrics and paired comparisons as before; predictions are bit-identical except a few cells at ≤ 1e-7 (batch order changes when a cell shares the shuffled attention pass). Tests: `test_cells_with_identical_inputs_share_one_pass`, `test_duplicate_cells_get_identical_predictions`.
- **Cleanup (2026-10-14; user: "all 3"):** removed fine-tuning consistency (C: `train.finetune_lam`, the dataset's `return_clean` / `wave_clean`, configs `vitaldb_fix_arm3.yaml` / `vitaldb_fix_arm4.yaml`) because arms 3/4 showed it hurts held-out drift; to reproduce them, check out commit `0712a97` (results stay in `reports/exp/`). Removed the unused dataset option `drop_ehr` (tests now empty the EHR of a batch directly). Deleted local leftovers outside git: `reports/smoke/` and the dry-run arm folders.
- **Arms 5 / 5a (2026-10-14; user: "arm 5 makes sense. so does 5a! and wander as well").** Why: `r` misses moderate ABP level shifts (Finding 5) and sharpening does not help (Finding 4); the predictor has no input comparing a patch with its neighbours, and no training noise ever shifts the level.
  - `data/noise.py`: run types `step` and `wander` (see the deviations table). Existing types keep their old code path and stay bit-identical (golden-sum test `test_existing_noise_types_unchanged`).
  - `models/novel.py`: `context_stats` behind `model.rel_context_stats`. Inputs are already per-channel normalised, so channels are comparable (no raw mV vs mmHg mixing); large values are log-compressed.
  - `config.NOVEL_ONLY_KEYS` / `models._parity_config`: a novel-only option is ignored when checking or reusing a BASELINE run, and the baseline is sized against the novel model with such options at their defaults. `compat_diff` treats a key missing from an older saved config as its default, so existing runs stay valid.
  - `configs/exp/vitaldb_fix_arm5a.yaml` (arm 2 + `step` training noise; trains the baseline with A on the same noise set) and `vitaldb_fix_arm5.yaml` (5a + context features; reuses 5a's baseline). Both evaluate `step` and `wander` as well. `diagnose_noise.py` gained `--types`.
  - Checked: tests (134), and a dry 5a → 5 chain on the 20-case store (reuse of 5a's baseline under the switch, step/wander eval cells, all three diagnostic scripts).
- **Arm 5a → default, arm 5 removed (2026-10-15; user: "make 5a baseline, remove the features").** Results: `reports/exp/FINDINGS.md` Findings 6–7. Step training fixes drift detection (ABP 35–50 mmHg shifts: r 0.81/0.65 → 0.34/0.13) but the baseline, augmented the same way, gains as much on drift; the context features cost a little and gained nothing.
  - Defaults in `config.TrainCfg` / `EvalCfg` = arm 5a (see the deviations table). Earlier arm configs set their training options explicitly, so they still reproduce; they now also evaluate `step` / `wander`.
  - Removed `model.rel_context_stats`, `context_stats`, `NOVEL_ONLY_KEYS`, `_parity_config`, the `kind` argument of the compatibility checks and `configs/exp/vitaldb_fix_arm5.yaml` (code as in commit `d743fd0`; arm 5 runs: check out `b972612`). `compat_diff` ignores saved keys the config no longer has, so arm 5a's saved runs stay valid.
  - `configs/exp/vitaldb.yaml`: `run_name: vitaldb_v2` (new default run, all tasks). `configs/exp/vitaldb_spec.yaml` reproduces the spec-literal `vitaldb` run, whose baseline pre-training the arms reuse.
- **Real-artifact check + SQI competitor (2026-10-15; user agreed to "real artifacts" and "baseline + SQI" tests; MIMIC-III not available yet).** `scripts/real_artifacts.py`, eval only, aggregate output. A rule-based signal-quality index (SQI) flags patches as flat (std < 0.05), clipped (|z| ≥ `wave_clip`) or out of level (|mean| > 4). (1) The clean test set is split by the share of flagged patches; per subset: AUROC of novel / novel with r = 1 / baseline, and agreement of learned r with the flags. (2) "baseline+SQI" and "novel+SQI" (flagged patches marked invalid) vs the novel model, on clean, real-artifact subsets and synthetic noise. The SQI is a proxy, not ground truth. Checked on the 20-case dry store: ~25% of windows contain a flagged patch; the SQI catches 100% of injected flatline and ~10% of injected step patches.
- **External real-noise tests (2026-10-15; user: "Build both!").** Eval only, aggregate output; open-access PhysioNet data downloaded with `wfdb` into `../dataset_private/external/`.
  - `scripts/real_noise.py` (test A): real recorded noise from the MIT-BIH Noise Stress Test Database (`bw` baseline wander, `ma` muscle, `em` electrode motion; 360 Hz → store rate, unit robust scale) added to runs of 2–8 patches of the VitalDB test windows (`--amp` × channel scale, `--channels` to restrict, e.g. ECG only). Scores novel / r = 1 / oracle r / baseline / baseline+SQI and r's detection.
  - `scripts/cinc2015_r.py` (test B): zero-shot r on the PhysioNet/CinC Challenge 2015 ICU false-alarm training set (750 records, 5 min before the alarm, ECG II + PLETH and/or ABP at 250 Hz → store rate; `--norm record` per-record robust scale by default because PLETH units differ). Reports how well 1 − mean r separates false from true alarms (whole window and the last 20 s), next to the rule-based SQI.
  - Checked end to end on the 20-case dry store with NSTDB (`bw`, `em`, `ma`) and 10 CinC records.
- **`scripts/compare_arms.py`:** one table for a task, with a row per evaluation cell (clean "all" / noise / channel / gap). Each arm gets the novel AUROC (mean ± std) and its paired Δ vs the baseline [CI]; there are columns for the chosen baselines. Aggregate only.
- **Report fix:** the p-value metrics `p_le0` / `p_holm` share the `p_` prefix of experiment parameters, so they showed up as stray `le0` / `holm` columns in the paired tables and were included when grouping cells. `report.param_cols` excludes them. A test checks the paired tables.


## Revision 10 (2026-12-07): class submission: shipped checkpoints, CPU sample check, committed reports
User: submit AURAA-trial for the class with a small VitalDB sample anyone can run, the trained models, and the v2 report. No model or training change; not a spec deviation.
- **Store rebuilt and verified on the GPU box** (the original v2 store was gone; `store_small` there belongs to AURAA-small and is incompatible: 47 codes vs the models' 44). Task counts identical to `reports/task_counts.txt`; the hypo10 checkpoints re-scored on CPU give 0.803 ± 0.003 / 0.802 ± 0.011, as reported.
- **Sample option** (`data.vitaldb.only_cases` + `data.vitaldb.norm_meta`, off by default): build exactly the listed cases, every patient in the test split, with the normalisation (and checked vocabulary / channels) of another store's `meta.json`. `only_cases` without `norm_meta` is refused. Test: `test_evaluation_sample_uses_reference_norm`.
- **`scripts/prepare_sample_check.py`** (maintainer only): picks 10 + 10 patients from the full store's TEST split (seeded; 22 cases, 388 hypo10 windows, 17 positive), copies the full store's `meta.json` to `configs/sample/`, and writes the hypo10 fine-tuned checkpoints, stripped to weights + config (7.3 MB each), with their `DONE.json` to `checkpoints/vitaldb_v2/`.
- **`configs/exp/vitaldb_sample.yaml`**: the sample check (CPU, ~130 MB download, ~10 min). Two CPU runs, one on a rebuilt sample store, gave identical reports; the expected output is `reports/sample_check_hypo10/report.md`.
- **Git LFS** for `checkpoints/**/*.pt` (`.gitattributes`); `best_or_last` reports an LFS pointer file clearly ("install git-lfs, then `git lfs pull`"). Test: `test_lfs_pointer_instead_of_weights_is_reported`.
- **Committed reports** (`.gitignore` lets through only these): `reports/vitaldb_v2/report.md` (the v2 suite report), `reports/vitaldb_v2/ablate_r_hypo10.txt`, `reports/sample_check_hypo10/report.md`. Image links removed; tables unchanged.
- README shortened to results / setup / sample check / retraining / layout; the removed detail (evaluation cells, pre-training objective, checkpointing, MIMIC-III setup) is in `Spec.md`, this log and the code's docstrings.
