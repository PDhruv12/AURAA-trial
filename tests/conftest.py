import pytest

from auraa.config import Config, load_config
from auraa.data.synthetic import SyntheticSource


def tiny_config() -> Config:
    """Small but structurally faithful config: 30 s windows, 2.5 s patches, tiny model, synthetic source."""
    return load_config(overrides=[
        "device=cpu",  # deterministic: exact-resume tests compare weights bit for bit (CUDA kernels may not be)
        "data.source=synthetic", "data.window_s=30", "data.synthetic.n_subjects=24",
        "data.synthetic.windows_per_subject=2", "data.max_M=24", "data.synthetic.n_distractors=[2,10]",
        "model.d=32", "model.heads=4", "model.k_wearable=8", "model.k_clinical=4", "model.rel_hidden=32",
        "model.n_fusion_layers=1", "model.dropout=0.0",
        "train.batch_size=8", "train.epochs=2", "train.warmup_steps=2", "train.pretrain_epochs=2",
        "train.mask.block_s=[5,10]",
        "eval.batch_size=16", "eval.seeds=[0]", "eval.rhos=[0.0,0.5]",
        "eval.noise_types=[mixed]", "eval.channel_drops=[[],[ECG]]", "eval.attn_batches=1",
    ])


def without_ehr(batch: dict) -> dict:
    """The batch with an empty EHR sequence (every ``ehr_*`` tensor cut to length 0)."""
    return {k: v[:, :0] if k.startswith("ehr_") else v for k, v in batch.items()}


@pytest.fixture(scope="session")
def tiny_src():
    cfg = tiny_config()
    return cfg, SyntheticSource(cfg.data)
