"""Training step and loop for the unified model.

`compute_losses` is safe to call anywhere (it only computes losses). `fit` is the real training loop: DO NOT CALL IT
until the user has given permission to train. Nothing in this repository calls it automatically.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import numpy as np

from . import taxonomy as T
from .loss import semantic_loss


EARLY_STOPPING_POLICY = "finite_validation_score_v1"


def instance_hyp():
    """Default Ultralytics hyper-parameters as the instance loss expects them (box, cls, dfl gains, overlap_mask, ...)."""
    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    return get_cfg(DEFAULT_CFG)


def to_device_instance(batch: dict, device) -> dict:
    out = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    out["img"] = out["img"].float() / 255.0
    return out


def compute_losses(model, inst_batch: dict | None, sem_batch: dict | None, device, w_inst: float = 1.0,
                   w_sem: float = 1.0, pos_weight: float | None = None, *, context: dict | None = None):
    """Combined loss L = w_inst * L_instance + w_sem * L_semantic.

    Either batch may be None (that term is then skipped). Both flow through the same backbone and neck.
    Returns (total, parts) where parts holds detached floats for monitoring each task separately.
    """
    parts, total = {}, torch.zeros((), device=device)
    if inst_batch is not None:
        b = to_device_instance(inst_batch, device)
        preds = model.det(b["img"])
        if context is not None:
            training_preds = preds if isinstance(preds, dict) else preds[1]
            training_preds = training_preds.get("one2many", training_preds)
            context["instance_features"] = training_preds.get("feats")
            context["instance_images"] = b["img"]
        loss_sum, items = model.det.loss(b, preds)                   # Ultralytics returns (sum * batch, items)
        l_inst = loss_sum.sum() / b["img"].shape[0]                   # per-image mean
        total = total + w_inst * l_inst
        parts["instance"] = float(l_inst.detach())
        if isinstance(items, dict):                                   # Ultralytics >= 8.4.5x returns a dict of loss terms
            parts["instance_items"] = [float(v.detach().sum()) if hasattr(v, "detach") else float(v) for v in items.values()]
            parts["instance_item_names"] = list(items.keys())
        else:                                                         # older versions return a tensor
            parts["instance_items"] = [float(x) for x in items.detach().cpu().tolist()]
    if sem_batch is not None:
        x = sem_batch["img"].to(device).float() / 255.0
        out = model.forward_semantic(x)
        if context is not None:
            context["semantic_logits"] = out[0] if isinstance(out, tuple) else out
            context["semantic_images"] = x
        l_sem, per_class = semantic_loss(out, sem_batch["sem"].to(device), sem_batch["supervised"].to(device),
                                         pos_weight=pos_weight)
        total = total + w_sem * l_sem
        parts["semantic"] = float(l_sem.detach())
        parts["semantic_per_class"] = {T.SEM_CLASSES[k]: v for k, v in per_class.items()}
    return total, parts


def make_optimizer(model, lr: float = 2e-4, weight_decay: float = 5e-4, trunk_lr_mult: float = 0.1):
    """AdamW with no weight decay on BatchNorm/bias, and a smaller learning rate for the pretrained trunk."""
    trunk, head_decay, head_no_decay, trunk_no_decay = [], [], [], []
    trunk_ids = {id(p) for l in list(model.det.model)[: model.BACKBONE_LAYERS + 12] for p in l.parameters()}
    inst_head_ids = {id(p) for p in model.det.model[-1].parameters()}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = p.ndim <= 1
        is_trunk = id(p) in trunk_ids and id(p) not in inst_head_ids
        (trunk_no_decay if (is_trunk and no_decay) else trunk if is_trunk else head_no_decay if no_decay else head_decay).append(p)
    groups = [
        {"params": trunk, "lr": lr * trunk_lr_mult, "weight_decay": weight_decay},
        {"params": trunk_no_decay, "lr": lr * trunk_lr_mult, "weight_decay": 0.0},
        {"params": head_decay, "lr": lr, "weight_decay": weight_decay},
        {"params": head_no_decay, "lr": lr, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]
    for g in groups:
        g["initial_lr"] = g["lr"]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999))


def lr_factor(step: int, total_steps: int, warmup_steps: int, final: float = 0.05) -> float:
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return final + (1.0 - final) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))


def _rng_state():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": (state[0], torch.tensor(state[1].astype(np.int64)), *state[2:]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(state):
    random.setstate(state["python"])
    ns = state["numpy"]
    np.random.set_state((ns[0], ns[1].cpu().numpy().astype(np.uint32), *ns[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available():
            raise ValueError("a CUDA training checkpoint requires CUDA to resume faithfully")
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def _loader_state(loader):
    state = {"signature": {"batches": len(loader), "batch_size": getattr(loader, "batch_size", None),
                           "workers": getattr(loader, "num_workers", 0),
                           "sampler": type(getattr(loader, "sampler", None)).__qualname__}}
    for key, obj in (("generator", loader), ("sampler_generator", getattr(loader, "sampler", None))):
        gen = getattr(obj, "generator", None)
        if gen is not None:
            state[key] = gen.get_state()
    sampler = getattr(loader, "sampler", None)
    if hasattr(sampler, "state_dict"):
        state["sampler"] = sampler.state_dict()
    return state


def _restore_loader(loader, state):
    if state.get("signature") != _loader_state(loader)["signature"]:
        raise ValueError("resume loader configuration differs from the saved checkpoint")
    for key, obj in (("generator", loader), ("sampler_generator", getattr(loader, "sampler", None))):
        if key in state:
            gen = getattr(obj, "generator", None)
            if gen is None:
                raise ValueError(f"resume loader is missing its saved {key}")
            gen.set_state(state[key].cpu())
    if "sampler" in state:
        loader.sampler.load_state_dict(state["sampler"])


def _set_epoch(dataset, epoch):
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)
    for child in getattr(dataset, "datasets", []):
        _set_epoch(child, epoch)


def save_checkpoint(model, ema, out_dir: Path, tag: str, epoch: int, extra: dict | None = None):
    """Writes (1) a standard Ultralytics-loadable instance checkpoint, (2) the semantic head, (3) a full resume file."""
    import ultralytics
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = ema.ema if ema is not None else model
    det = copy.deepcopy(src.det).half()
    def save(value, name):
        destination = out_dir / name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            torch.save(value, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    save({"epoch": epoch, "model": det, "train_args": {}, "version": ultralytics.__version__}, f"{tag}_instance.pt")
    save({"state_dict": src.sem.state_dict(), "classes": T.SEM_CLASSES, "channels": model.feature_channels},
         f"{tag}_semantic_head.pt")
    save({"checkpoint_version": 2, "epoch": epoch, "model": model.state_dict(),
                "ema": None if ema is None else ema.ema.state_dict(), "ema_updates": 0 if ema is None else ema.updates,
                **(extra or {})}, f"{tag}_resume.pt")


def optimizer_step(model, optimizer, scaler, *, amp_enabled: bool, clip: float) -> bool:
    """Allow AMP overflow backoff, and report whether optimizer/EMA may advance."""
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=not amp_enabled)
    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    # GradScaler lowers its scale when an overflow caused the optimizer step
    # to be skipped. Its normal growth leaves the scale equal or larger.
    return not amp_enabled or scaler.get_scale() >= before


def fit(model, inst_loader, sem_loader, device, epochs: int, steps_per_epoch: int, out_dir: Path,
        lr: float = 2e-4, w_inst: float = 1.0, w_sem: float = 1.0, freeze=None, amp: bool = True,
        warmup_steps: int = 300, resume: Path | None = None, log_every: int = 50, patience: int = 20,
        val_fn=None, pos_weight: float | None = None, clip: float = 10.0, save_every: int = 5,
        time_budget_s: float | None = None, loss_fn=None, loss_signature: dict | None = None):
    """THE TRAINING LOOP. Not called anywhere automatically. Requires explicit permission.

    val_fn(model) -> dict with a scalar 'score' and optional 'eligible'. Only eligible finite scores select best.
    Patience tracks finite score improvement independently of eligibility; quality gates must not stop learning.
    Checkpoints resume at epoch boundaries. Each epoch starts fresh finite data streams (unused batches are discarded).
    """
    from ultralytics.utils.torch_utils import ModelEMA

    if epochs <= 0 or steps_per_epoch <= 0 or patience <= 0 or log_every <= 0:
        raise ValueError("epochs, steps_per_epoch, patience and log_every must be positive")
    if (loss_fn is None) != (loss_signature is None):
        raise ValueError("a custom loss requires its immutable loss_signature, and vice versa")
    if loss_signature is not None:
        if not isinstance(loss_signature, dict) or not loss_signature:
            raise ValueError("loss_signature must be a nonempty JSON object")
        loss_signature = json.loads(json.dumps(loss_signature, sort_keys=True, allow_nan=False))
    objective = compute_losses if loss_fn is None else loss_fn
    model.to(device)
    model.det.args = instance_hyp()
    model.set_freeze(freeze)
    for loader in (inst_loader, sem_loader):
        if len(loader) == 0:
            raise ValueError("training loaders must contain at least one batch")
        if getattr(loader, "persistent_workers", False) or hasattr(loader, "reset"):
            raise ValueError("faithful epoch resume requires finite loaders with persistent_workers=False")
    total_steps = epochs * steps_per_epoch
    start_epoch, best, progress_best, bad = 0, -1e9, -1e9, 0
    config = dict(epochs=epochs, steps_per_epoch=steps_per_epoch, warmup_steps=warmup_steps,
                  w_inst=w_inst, w_sem=w_sem, freeze=freeze, clip=clip, amp=bool(amp and device.type == "cuda"),
                  pos_weight=pos_weight, patience=patience, lr=lr, early_stopping_policy=EARLY_STOPPING_POLICY,
                  loss_signature=loss_signature)
    ck = None
    if resume is not None:
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        required = {"optimizer", "scaler", "ema", "ema_updates", "rng", "loaders", "step", "bad", "config",
                    "progress_best"}
        if ck.get("checkpoint_version") != 2 or not required <= ck.keys():
            raise ValueError("incomplete legacy checkpoint: load its weights for a new run; it cannot faithfully resume")
        if ck["config"] != config:
            raise ValueError("training schedule/config differs from the saved checkpoint; start a new run")
        model.load_state_dict(ck["model"])
        start_epoch = ck["epoch"] + 1
        best = ck.get("best", best)
        progress_best = ck["progress_best"]
        bad = ck["bad"]
    opt = make_optimizer(model, lr=lr)
    ema = ModelEMA(model)
    scaler = torch.amp.GradScaler(enabled=amp and device.type == "cuda")
    if ck is not None:
        opt.load_state_dict(ck["optimizer"])
        ema.ema.load_state_dict(ck["ema"])
        ema.updates = ck["ema_updates"]
        scaler.load_state_dict(ck["scaler"])
        _restore_loader(inst_loader, ck["loaders"]["instance"])
        _restore_loader(sem_loader, ck["loaders"]["semantic"])
        _restore_rng(ck["rng"])

    def nxt(it, loader):
        try:
            return next(it), it
        except StopIteration:
            it = iter(loader)
            return next(it), it

    step = ck["step"] if ck is not None else 0
    if bad >= patience and val_fn is not None:
        print("checkpoint already reached early stopping patience")
        return model
    t_start = time.time()
    for epoch in range(start_epoch, epochs):
        for loader in (inst_loader, sem_loader):
            _set_epoch(getattr(loader, "dataset", None), epoch)
            if hasattr(getattr(loader, "sampler", None), "set_epoch"):
                loader.sampler.set_epoch(epoch)
        inst_it, sem_it = iter(inst_loader), iter(sem_loader)
        model.train()
        model.frozen_to_eval()                                        # frozen BatchNorm must not drift
        t0 = time.time()
        for _ in range(steps_per_epoch):
            ib, inst_it = nxt(inst_it, inst_loader)
            sb, sem_it = nxt(sem_it, sem_loader)
            f = lr_factor(step, total_steps, warmup_steps)
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * f
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                loss, parts = objective(model, ib, sb, device, w_inst, w_sem, pos_weight)
            if not torch.isfinite(loss).all():
                raise FloatingPointError(f"nonfinite training loss at epoch {epoch}, step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            updated = optimizer_step(model, opt, scaler, amp_enabled=config["amp"], clip=clip)
            if updated:
                ema.update(model)
            else:
                parts["amp_optimizer_step_skipped"] = True
            if step % log_every == 0:
                print(f"epoch {epoch} step {step}/{total_steps} loss {float(loss.detach()):.3f} inst {parts.get('instance')} sem {parts.get('semantic')}")
            step += 1
        score, eligible, res = None, True, None
        if val_fn is not None:
            if hasattr(val_fn, "best_score"):
                val_fn.best_score = best
            training_rng = _rng_state()
            try:
                res = val_fn(ema.ema)
            finally:
                _restore_rng(training_rng)
            score = res["score"]
            eligible = res.get("eligible", True)
            summary = {key: value for key, value in res.items() if key != "semantic"}
            print(f"epoch {epoch} val {summary} ({time.time() - t0:.0f}s)")
        improved = score is not None and math.isfinite(score) and eligible and score > best
        if improved:
            best = score
        if val_fn is not None:
            if score is not None and math.isfinite(score) and score > progress_best:
                progress_best, bad = score, 0
            else:
                bad += 1
        # Compute selection/early-stop state BEFORE every save and BEFORE the time-budget exit.
        extra = {"best": best, "progress_best": progress_best, "bad": bad, "step": step, "config": config,
                 "validation": res,
                 "optimizer": opt.state_dict(), "scaler": scaler.state_dict(), "rng": _rng_state(),
                 "loaders": {"instance": _loader_state(inst_loader), "semantic": _loader_state(sem_loader)}}
        if improved:
            save_checkpoint(model, ema, out_dir, "best", epoch, extra)
        save_checkpoint(model, ema, out_dir, "last", epoch, extra)
        if time_budget_s is not None and time.time() - t_start > time_budget_s:
            print(f"time budget of {time_budget_s / 3600:.1f} h used: stopping after epoch {epoch}; resume later from last_resume.pt")
            break
        if save_every and (epoch + 1) % save_every == 0:                 # a kept snapshot every few epochs (stage checkpoints)
            save_checkpoint(model, ema, out_dir, f"epoch{epoch + 1:03d}", epoch, extra)
        if val_fn is not None and bad >= patience:
            print("early stop: no finite validation score improvement for", patience, "epochs")
            break
    return model
