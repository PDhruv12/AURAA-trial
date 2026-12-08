"""Training: the resumable Trainer and the pretrain -> finetune orchestration.

For every (task, seed, model kind):
  1. pre-train the encoder (self-supervised, task-agnostic; shared by all tasks of that seed/kind)
  2. fine-tune from the pre-trained encoder on the task's labels

Checkpoints (``runs/<run>/<kind>/seed<k>/<stage>/ckpt/``, written atomically):
  last.pt   after every epoch  — model, optimizer, scheduler, RNG states, counters, config
  best.pt   best validation score so far (val AUROC for fine-tuning, -val loss for pre-training)
Resume happens at epoch granularity and is exact: the epoch's shuffle order and the dataset noise are
pure functions of (seed, epoch), and all RNG states are restored. A finished run writes DONE.json and
is skipped (after checking its config). Resuming or reusing a run whose data/model config differs is
refused unless forced.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config, compat_diff, save_config
from .data import open_source, task_names
from .data.dataset import WindowDataset, collate
from .losses import finetune_loss, pretrain_loss
from .metrics import predict, task_metrics, to_device
from .models import build_model, parity_report
from .models.novel import NovelModel
from .utils import (MetricLogger, atomic_json_dump, atomic_torch_save, get_rng_state, git_sha, resolve_device,
                    seed_everything, set_rng_state)

KINDS = ("novel", "baseline")


class Trainer:
    def __init__(self, cfg: Config, model, mode: str, run_dir: str | Path, train_ds: WindowDataset,
                 val_ds: WindowDataset, init_from: str | None = None):
        assert mode in ("pretrain", "finetune")
        self.cfg, self.mode = cfg, mode
        self.run_dir = Path(run_dir)
        self.ckpt_dir = self.run_dir / "ckpt"
        self.device = resolve_device(cfg.device)
        self.model = model.to(self.device)
        self.train_ds, self.val_ds = train_ds, val_ds
        self.init_from = init_from
        tc = cfg.train
        self.epochs = tc.pretrain_epochs if mode == "pretrain" else tc.epochs
        total = max(1, self.epochs * math.ceil(len(train_ds) / tc.batch_size))

        self.frozen: list[torch.nn.Module] = []
        if mode == "finetune" and tc.freeze_reliability and isinstance(self.model, NovelModel):
            # keep the (pre-trained) reliability path fixed so the task loss can't wash out what r learned.
            # Known gap (kept on purpose, see PROGRESS.md R9): the shared patcher still trains, so r's token inputs
            # can shift slightly during fine-tuning.
            self.frozen = [self.model.naive, self.model.reliability]
            for mod in self.frozen:
                mod.requires_grad_(False)
            self.model.q_naive.requires_grad_(False)
        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim < 2 or "emb" in n or n.startswith(("q_", "mod_")) else decay).append(p)
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                                      {"params": no_decay, "weight_decay": 0.0}], lr=tc.lr)

        def lr_lambda(s):  # linear warmup, cosine decay to 5%
            if s < tc.warmup_steps:
                return (s + 1) / tc.warmup_steps
            prog = min(1.0, (s - tc.warmup_steps) / max(1, total - tc.warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog))

        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda)
        cuda = self.device.type == "cuda"
        self.amp = cuda and tc.amp and torch.cuda.is_bf16_supported()
        self.logger = MetricLogger(self.run_dir)
        self.state = {"epoch": 0, "step": 0, "best": -float("inf"), "best_epoch": -1, "bad_epochs": 0,
                      "complete": False}

    # ------------------------------------------------------------------------------------------
    def _save(self, path: Path) -> None:
        atomic_torch_save({"model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                           "scheduler": self.sched.state_dict(), "rng": get_rng_state(),
                           "trainer": dict(self.state), "config": self.cfg.to_dict(), "git_sha": git_sha(),
                           "mode": self.mode}, path)

    def _try_resume(self, force: bool) -> bool:
        last = self.ckpt_dir / "last.pt"
        if not last.exists():
            return False
        # load on CPU: RNG states must stay CPU ByteTensors; load_state_dict moves weights / optimizer state
        # to the model's device
        ck = torch.load(last, map_location="cpu", weights_only=False)
        check_compat(ck["config"], self.cfg, str(self.run_dir), force)
        self.state = dict(ck["trainer"])
        if self.state["complete"]:
            return True
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        self.sched.load_state_dict(ck["scheduler"])
        set_rng_state(ck["rng"])
        print(f"[resume] {last} at epoch {self.state['epoch']} (step {self.state['step']})")
        return True

    def _load_init(self) -> None:
        sd = torch.load(self.init_from, map_location=self.device, weights_only=False)["model"]
        own = self.model.state_dict()
        keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape
                and not k.startswith(("decoder.", "ehr_decoder.", "head.", "head_ln."))}
        self.model.load_state_dict(keep, strict=False)
        print(f"[init] loaded {len(keep)} tensors from {self.init_from}")

    # ------------------------------------------------------------------------------------------
    def _loader(self, ds, shuffle: bool):
        # A private, per-epoch generator: the shuffle order is a pure function of (seed, epoch) and the
        # loader never draws from the global torch RNG (which would desync a resumed run).
        gen = torch.Generator().manual_seed(self.cfg.seed * 7919 + self.state["epoch"])
        bs = self.cfg.train.batch_size if shuffle else self.cfg.eval.batch_size
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, generator=gen, collate_fn=collate,
                          num_workers=self.cfg.train.num_workers, pin_memory=self.device.type == "cuda")

    def _step(self, batch: dict) -> dict[str, float]:
        self.model.train()
        for mod in self.frozen:  # frozen modules stay in eval mode: no dropout noise in z_naive / r
            mod.eval()
        batch = to_device(batch, self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            if self.mode == "pretrain":
                losses = pretrain_loss(self.model, batch, self.cfg)
            else:
                losses = finetune_loss(self.model, batch, self.cfg)
        self.opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)
        self.opt.step()
        self.sched.step()
        out = {k: float(v.detach()) for k, v in losses.items()}
        out["grad_norm"] = float(gn)
        out["lr"] = self.sched.get_last_lr()[0]
        return out

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        self.model.eval()
        if self.mode == "finetune":
            y, p, _, _ = predict(self.model, self._loader(self.val_ds, False), self.device)
            m = task_metrics(y, p)
            m["score"] = m["auroc"]
            return m
        tot, n = {}, 0
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):  # fixed masks across epochs; training RNG untouched
            torch.manual_seed(12345)
            for batch in self._loader(self.val_ds, False):
                for k, v in pretrain_loss(self.model, to_device(batch, self.device), self.cfg).items():
                    tot[k] = tot.get(k, 0.0) + float(v)
                n += 1
        m = {k: v / max(n, 1) for k, v in tot.items()}
        m["score"] = -m["loss"]
        return m

    # ------------------------------------------------------------------------------------------
    def fit(self, resume: bool = True, force: bool = False, max_epochs: int | None = None) -> dict:
        """Train to completion. ``max_epochs`` stops after that many epochs in this call (tests)."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        resumed = resume and self._try_resume(force)
        if self.state["complete"]:
            print(f"[skip] {self.run_dir} already complete (best={self.state['best']:.4f})")
            return self.state
        save_config(self.cfg, self.run_dir / "config.yaml")
        if not resumed:
            seed_everything(self.cfg.seed)
            if self.init_from:
                self._load_init()
        tc, done_now = self.cfg.train, 0
        while self.state["epoch"] < self.epochs:
            if max_epochs is not None and done_now >= max_epochs:
                return self.state
            ep, t0 = self.state["epoch"], time.time()
            self.train_ds.set_epoch(ep)
            for batch in self._loader(self.train_ds, True):
                m = self._step(batch)
                self.state["step"] += 1
                if self.state["step"] % tc.log_every_steps == 0:
                    self.logger.log(self.state["step"], "train", m)
                    print(f"[{self.mode}] ep {ep} step {self.state['step']} " +
                          " ".join(f"{k}={v:.4f}" for k, v in m.items() if k != "lr"), flush=True)
            vm = self.validate()
            self.logger.log(self.state["step"], "val", vm)
            is_best = vm["score"] > self.state["best"]
            if is_best:
                self.state.update(best=vm["score"], best_epoch=ep, bad_epochs=0)
            else:
                self.state["bad_epochs"] += 1
            self.state["epoch"] += 1
            done_now += 1
            print(f"[{self.mode}] epoch {ep} done in {time.time() - t0:.0f}s val " +
                  " ".join(f"{k}={v:.4f}" for k, v in vm.items()) + (" *best*" if is_best else ""), flush=True)
            if self.mode == "finetune" and self.state["bad_epochs"] >= tc.early_stop_patience:
                print(f"[{self.mode}] early stop at epoch {ep}")
                self.state["epoch"] = self.epochs
            if is_best:
                self._save(self.ckpt_dir / "best.pt")
            self._save(self.ckpt_dir / "last.pt")
        self.state["complete"] = True
        self._save(self.ckpt_dir / "last.pt")
        atomic_json_dump({"best": self.state["best"], "best_epoch": self.state["best_epoch"],
                          "steps": self.state["step"], "config": self.cfg.to_dict()}, self.run_dir / "DONE.json")
        return self.state


def best_or_last(run_dir: str | Path) -> Path:
    ck = Path(run_dir) / "ckpt"
    path = ck / "best.pt" if (ck / "best.pt").exists() else ck / "last.pt"
    if path.exists():
        with open(path, "rb") as f:
            if f.read(23) == b"version https://git-lfs":
                raise RuntimeError(f"{path} is a Git LFS pointer, not the weights: install git-lfs, then `git lfs pull`")
    return path


def run_is_complete(run_dir: str | Path) -> bool:
    return (Path(run_dir) / "DONE.json").exists()


def check_compat(ckpt_config: dict, cfg: Config, what: str, force: bool) -> None:
    """Refuse to reuse/evaluate a checkpoint whose data/model config differs from ``cfg`` (unless forced).

    Strict ``load_state_dict`` only catches shape changes; hyper-parameters such as ``model.tau``/``beta``, the
    RoPE periods or the anchor times live in non-persistent buffers / attributes and would silently differ.
    """
    diff = compat_diff(ckpt_config, cfg)
    if diff and not force:
        raise RuntimeError(f"{what} was trained with a different data/model config ({', '.join(diff)}). "
                           "Use a new run_name, or --force to use it anyway.")


def run_config(rdir: str | Path) -> dict:
    """Config a finished run was trained with (from DONE.json; older runs: from the checkpoint)."""
    done = json.loads((Path(rdir) / "DONE.json").read_text())
    if "config" in done:
        return done["config"]
    return torch.load(best_or_last(rdir), map_location="cpu", weights_only=False)["config"]


def check_done_run(rdir: str | Path, cfg: Config, force: bool) -> None:
    check_compat(run_config(rdir), cfg, str(rdir), force)


# ------------------------------------------------------------------------------------------- orchestration
def source_run(cfg: Config, kind: str, stage: str) -> str:
    """run_name whose checkpoints a (kind, stage) uses: ``train.kind_from`` (every stage), then
    ``train.pretrain_from`` (pre-training only), else this run. Lets one run reuse another's finished runs."""
    if kind in cfg.train.kind_from:
        return cfg.train.kind_from[kind]
    if stage == "pretrain" and kind in cfg.train.pretrain_from:
        return cfg.train.pretrain_from[kind]
    return cfg.run_name


def run_dir(cfg: Config, kind: str, seed: int, stage: str) -> Path:
    return Path(cfg.runs_dir) / source_run(cfg, kind, stage) / kind / f"seed{seed}" / stage


def _reused(cfg: Config, kind: str, stage: str, rdir: Path, c: Config, force: bool) -> bool:
    """True if (kind, stage) comes from another run: it must be finished and config-compatible."""
    src = source_run(cfg, kind, stage)
    if src == cfg.run_name:
        return False
    if not run_is_complete(rdir):
        raise RuntimeError(f"{rdir} (reused from run '{src}') is not finished: train run '{src}' first")
    check_done_run(rdir, c, force)
    print(f"[reuse] {kind} {stage} from run '{src}'")
    return True


def with_seed(cfg: Config, seed: int, task: str = "") -> Config:
    c = copy.deepcopy(cfg)
    c.seed, c.train.task = seed, task
    return c


def train_one(cfg: Config, reader, kind: str, seed: int, task: str, force: bool = False) -> Path:
    """Pre-train (if enabled) then fine-tune from the pre-trained encoder. Returns the fine-tune run dir.

    Both models get the same pre-training budget (spec 5: identical conditions)."""
    c = with_seed(cfg, seed, task)
    if kind in cfg.train.kind_from:  # the whole kind comes from another run: only its finished fine-tune matters
        fdir = run_dir(c, kind, seed, f"finetune_{task}")
        _reused(cfg, kind, f"finetune_{task}", fdir, c, force)
        return fdir
    init_from = None
    if c.train.pretrain_epochs > 0:
        pdir = run_dir(c, kind, seed, "pretrain")
        pc = with_seed(cfg, seed)  # pre-training is task-agnostic
        if _reused(cfg, kind, "pretrain", pdir, pc, force):
            pass
        elif run_is_complete(pdir):
            check_done_run(pdir, pc, force)
        else:
            seed_everything(seed)
            m = build_model(pc, reader.meta, kind)
            m.attach_decoders()
            kw = {"pair_rho": pc.train.consistency_rho, "seed": seed, "noise_types": pc.train.noise_types}
            tr = WindowDataset(reader, "train", pc.data, **kw)
            va = WindowDataset(reader, "val", pc.data, **kw)
            Trainer(pc, m, "pretrain", pdir, tr, va).fit(force=force)
        init_from = str(best_or_last(pdir))
    fdir = run_dir(c, kind, seed, f"finetune_{task}")
    if _reused(cfg, kind, f"finetune_{task}", fdir, c, force):
        pass
    elif run_is_complete(fdir):
        check_done_run(fdir, c, force)
    else:
        seed_everything(seed)
        m = build_model(c, reader.meta, kind, task)
        tc = c.train  # option A: augmentation, both models
        tr = WindowDataset(reader, "train", c.data, task=task, seed=seed, augment_rho=tc.finetune_rho_max,
                           noise_types=tc.noise_types)
        va = WindowDataset(reader, "val", c.data, task=task, seed=seed)  # validation stays clean
        Trainer(c, m, "finetune", fdir, tr, va, init_from=init_from).fit(force=force)
    return fdir


def train_all(cfg: Config, kinds=KINDS, force: bool = False) -> None:
    reader = open_source(cfg)
    rep = parity_report(cfg, reader.meta, task_names(cfg, reader.meta)[0])
    print(f"[parity] {json.dumps(rep)}")
    if not rep["within_tol"]:
        raise RuntimeError(f"parameter parity violated: {rep}")
    for task in task_names(cfg, reader.meta):
        for seed in cfg.eval.seeds:
            for kind in kinds:
                print(f"\n=== train {kind} seed={seed} task={task} ===")
                train_one(cfg, reader, kind, seed, task, force)
