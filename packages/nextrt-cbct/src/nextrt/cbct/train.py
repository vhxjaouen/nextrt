"""Training loop for the 2D RRDB (NEC objective: GAN + NGF + L1-MS-SSIM).

Modern plumbing the notebooks never had: bf16 autocast, EMA of the generator, an
optional cosine schedule, gradient clipping, resumable checkpoints and a JSONL
run log.  The *loss recipe* itself is unchanged so results stay comparable with
the published checkpoints.
"""

from __future__ import annotations

import dataclasses
import math
import os
import sys
import time
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from nextrt.cbct.config import Config
from nextrt.cbct.data.dataset import (PatchPairDataset25D, PatchPairDataset3D,
                                 SlicePairDataset2D)
from nextrt.cbct.data.prepare import load_index
from nextrt.cbct.losses import LossBundle
from nextrt.cbct.models.registry import build_discriminator, build_generator, is_3d_model
from nextrt.cbct.utils import (EMA, RunLog, git_sha, load_checkpoint, resolve_device,
                          save_checkpoint, set_seed)


def _warmup_losses(cfg: Config) -> LossBundle:
    """Autoencoding warmup: target is the input, only L1 active.

    Every structural/adversarial term is suppressed (GAN, NGF, GF, Sobel,
    identity, both MS-SSIM variants, perceptual) so the generator first learns
    the identity map under a strong L1. (L1+MSSIM at full scale is NOT what we
    want here: after the warmup the configured recipe takes over.)
    """
    loss = dataclasses.replace(
        cfg.loss, lambda_ngf=0.0, lambda_ngf_target=0.0, lambda_gf=0.0, lambda_gan=0.0,
        lambda_sobel=0.0, lambda_identity=0.0,
        lambda_l1_msssim=0.0, lambda_ms_ssim=0.0, lambda_perceptual=0.0,
        perceptual_ae="", lambda_charb=0.0, lambda_soft_l1=0.0, lambda_soft_sobel=0.0,
        use_triplet_loss=False,
        lambda_l1=cfg.train.warmup_lambda_l1)
    return LossBundle(loss)


def _lr_at(base_lr: float, epoch: int, total: int, schedule: str,
           ratio: float) -> float:
    if schedule != "cosine" or total <= 1:
        return base_lr
    prog = min(max((epoch - 1) / (total - 1.0), 0.0), 1.0)
    return base_lr * (ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _ema_weights(gen: torch.nn.Module, ema: EMA):
    """Temporarily install EMA weights; returns a restorer callable."""
    backup = {k: v.detach().clone() for k, v in gen.state_dict().items()}
    merged = {k: ema.shadow[k].to(v.dtype) if k in ema.shadow else v
              for k, v in backup.items()}
    gen.load_state_dict(merged)

    def restore():
        gen.load_state_dict(backup)

    return restore


def _maybe_compile(module: torch.nn.Module, cfg: Config) -> torch.nn.Module:
    """Wrap ``module`` with torch.compile (same underlying parameters).

    The returned wrapper shares the module's parameter *storage* with the
    source ``module``: optimizers/EMA still operate on the plain module (e.g.
    in-place Adam update), so the compiled graph stays in sync automatically.
    Validation loads EMA weights into the *plain* module (never the compiled
    wrapper) to avoid the "params replaced after compile" staleness trap.
    """
    t = cfg.train
    if not (t.compile and torch.cuda.is_available()):
        return module
    try:
        mode = getattr(t, "compile_mode", "default")
        if mode == "reduce-overhead":
            # The generator's output (fake) is consumed by the discriminator in
            # the *next* step; without cloning it the CUDA-graph run may
            # overwrite it (RuntimeError: accessing tensor output of CUDAGraphs
            # that has been overwritten by a subsequent run).
            torch._inductor.config.triton.cudagraph_trees_generation_cloning = "user_visible"
        compiled = torch.compile(
            module,
            mode=mode,
            fullgraph=bool(t.compile_fullgraph),
            dynamic=bool(t.compile_dynamic))
        print(f"  torch.compile -> {module.__class__.__name__}"
              f" (mode={mode}, fullgraph={t.compile_fullgraph})")
        return compiled
    except Exception as exc:
        print(f"  torch.compile unavailable ({exc}); running eager")
        return module


def _expand_center_channels(old: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Place an odd-count kernel block into the centre slots of a wider stack.

    1 -> N (2D -> 2.5D warm start) or 5 -> 9 (widening the 2.5D context) both
    work: the old channels keep their relative order around the centre and the
    new outer channels are zero, so the model starts numerically identical to
    the narrower one.
    """
    if old.dim() != 4 or target.dim() != 4:
        return old
    ci, ct = old.shape[1], target.shape[1]
    if ci % 2 != 1 or ct % 2 != 1 or ci > ct:
        return old
    if old.shape[0] != target.shape[0] or old.shape[2:] != target.shape[2:]:
        return old
    new = target.new_zeros(target.shape)
    off = (ct - ci) // 2
    new[:, off:off + ci] = old
    return new


def train(cfg: Config, workers: Optional[int] = None, resume: Optional[str] = None,
          device_name: str = "auto", validate_fn=None) -> str:
    set_seed(cfg.data.seed)
    device = resolve_device(device_name)
    if device.type == "cuda":
        # Allow TF32 on Ampere/Blackwell TensorCores when training in fp32:
        # 2-3x faster convs while keeping fp32 residual accumulation.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    index = load_index(cfg)

    run_dir = os.path.join(cfg.train.out_dir, cfg.train.experiment)
    os.makedirs(run_dir, exist_ok=True)
    cfg.save_yaml(os.path.join(run_dir, "config.yaml"))
    with open(os.path.join(run_dir, "ENV"), "w") as fh:
        gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        fh.write(f"torch={torch.__version__} cuda={torch.version.cuda} "
                 f"device={gpu} sha={git_sha()}\n")
    log = RunLog(os.path.join(run_dir, "log.jsonl"))

    model_is_3d = is_3d_model(cfg)
    n_2d5 = (cfg.model.in_channels if (not model_is_3d
                                      and cfg.model.in_channels > 1
                                      and cfg.model.in_channels % 2 == 1) else 0)
    if model_is_3d:
        train_ds = PatchPairDataset3D(
            index, split="train", patch=cfg.train.patch,
            patch_z=cfg.model.patch_z,
            augment=(cfg.data.flip_prob > 0), flip_prob=cfg.data.flip_prob,
            min_body_frac=cfg.data.min_body_frac, seed=cfg.data.seed,
            anatomies=cfg.data.anatomies,
            load_orig=bool(cfg.loss.use_triplet_loss))
    elif n_2d5:
        train_ds = PatchPairDataset25D(
            index, split="train", patch=cfg.train.patch, n_slices=n_2d5,
            augment=(cfg.data.flip_prob > 0), flip_prob=cfg.data.flip_prob,
            min_body_frac=cfg.data.min_body_frac, seed=cfg.data.seed,
            anatomies=cfg.data.anatomies)
    else:
        train_ds = SlicePairDataset2D(
            index, split="train", patch=cfg.train.patch,
            augment=(cfg.data.flip_prob > 0), flip_prob=cfg.data.flip_prob,
            min_body_frac=cfg.data.min_body_frac, seed=cfg.data.seed,
            anatomies=cfg.data.anatomies)
    nw = cfg.train.num_workers if workers is None else int(workers)
    loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                        num_workers=nw, pin_memory=(device.type == "cuda"),
                        drop_last=True, persistent_workers=(nw > 0))

    gen = build_generator(cfg).to(device)
    disc = build_discriminator(cfg).to(device)
    use_cl = bool(cfg.train.channels_last and device.type == "cuda" and not model_is_3d)
    mem_fmt = torch.channels_last if use_cl else torch.contiguous_format
    if use_cl:
        gen.to(memory_format=mem_fmt)
        disc.to(memory_format=mem_fmt)
    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg.train.lr_g,
                             betas=tuple(cfg.train.betas))
    opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.train.lr_d,
                             betas=tuple(cfg.train.betas))
    ema = EMA(gen, cfg.train.ema_decay) if cfg.train.ema_decay > 0 else None
    normal_losses = LossBundle(cfg.loss)
    warm_losses = _warmup_losses(cfg)

    # torch.compile over the SAME parameter storage (see _maybe_compile).
    gen_fwd = _maybe_compile(gen, cfg)
    disc_fwd = _maybe_compile(disc, cfg)

    # Move the frozen perceptual backbone to the training device and enable
    # block checkpointing (the AE is only used as a feature extractor, so its
    # backward recompute is cheap).
    for losses_inst in (normal_losses, warm_losses):
        if losses_inst.perceptual is not None:
            ae = losses_inst.perceptual.ae
            ae = ae.to(device)
            ae.checkpoint_blocks = True
            # The frozen perceptual AE is a same-size RRDB; compile it (default
            # mode) and let the fp32 guard handle precision. torch.compile over
            # the same parameter storage as the plain module keeps EMA/resume
            # intact (we never load EMA into the compiled wrapper).
            if cfg.train.compile and device.type == "cuda":
                ae = torch.compile(ae, mode="default", fullgraph=False)
            losses_inst.perceptual.ae = ae

    use_amp = bool(cfg.train.amp and device.type == "cuda")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.train.amp_dtype]
    scaler = torch.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    start_epoch, best = 0, {"mae_hu": float("inf")}
    if resume:
        ck = load_checkpoint(resume)
        gen.load_state_dict(ck["gen"])
        disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        if "ema" in ck and ema is not None:
            ema.load_state_dict(ck["ema"])
        start_epoch = int(ck.get("epoch", 0))
        best = ck.get("best", best)
        print(f"resumed {resume} at epoch {start_epoch}")
    elif cfg.train.init_from_ae:
        ck = load_checkpoint(cfg.train.init_from_ae)
        sd = ck.get("state_dict") or ck.get("gen") or ck
        # 2.5D warm start: expand a 1-channel stem kernel to the centre of an
        # odd-N-channel stack (neighbours zeroed) so step 0 == the 2D model.
        target = gen.state_dict()
        sd = {k: (v if (k not in target or target[k].shape == v.shape)
                  else _expand_center_channels(v, target[k])) for k, v in sd.items()}
        missing, unexpected = gen.load_state_dict(sd, strict=False)
        disc_sd = ck.get("disc")
        if disc_sd is None:
            sibling_last = os.path.join(
                os.path.dirname(os.path.abspath(cfg.train.init_from_ae)), "last.pt")
            if os.path.isfile(sibling_last):
                disc_sd = load_checkpoint(sibling_last).get("disc")
        if disc_sd is not None:
            disc.load_state_dict(disc_sd, strict=False)
        if ema is not None:
            ema = EMA(gen, cfg.train.ema_decay)
        print(f"initialized generator from {cfg.train.init_from_ae} "
              f"(missing={len(missing)}, unexpected={len(unexpected)}, "
              f"disc_loaded={disc_sd is not None})")

    print(f"run dir      : {run_dir}")
    print(f"device       : {device}   amp={use_amp}/{cfg.train.amp_dtype} "
          f"lska={cfg.model.lska_mode}")
    print(f"train slices : {len(train_ds)}   batch={cfg.train.batch_size} "
          f"patch={cfg.train.patch}")
    print(f"generator    : {gen.num_parameters() / 1e6:.2f} M params")

    from tqdm import tqdm

    for epoch in range(start_epoch + 1, cfg.train.epochs + 1):
        warm = epoch <= cfg.train.warmup_epochs
        # Warmup = autoencoder (target is the source, L1 only, GAN/NGF/D off).
        # After that, the configured objective (L1+GAN, or GAN+NGF, ...).
        losses = warm_losses if warm else normal_losses
        w_l1 = cfg.train.warmup_lambda_l1 if warm else 0.0

        lr_g = _lr_at(cfg.train.lr_g, epoch, cfg.train.epochs,
                      cfg.train.lr_schedule, cfg.train.min_lr_ratio)
        lr_d = _lr_at(cfg.train.lr_d, epoch, cfg.train.epochs,
                      cfg.train.lr_schedule, cfg.train.min_lr_ratio)
        for grp in opt_g.param_groups:
            grp["lr"] = lr_g
        for grp in opt_d.param_groups:
            grp["lr"] = lr_d

        gen.train()
        disc.train()
        train_ds.set_epoch(epoch)
        steps = len(loader)
        if cfg.train.max_steps_per_epoch:
            steps = min(steps, cfg.train.max_steps_per_epoch)

        t0, seen_g, seen_d = time.time(), 0.0, 0.0
        accum = max(1, int(getattr(cfg.train, "grad_accum_steps", 1)))
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)
        loop = tqdm(loader, total=steps, desc=f"epoch {epoch}", leave=False,
                    disable=not sys.stdout.isatty())
        for it, batch in enumerate(loop):
            if it >= steps:
                break
            src = batch["src"].to(device, non_blocking=True)
            tgt = batch["tgt"].to(device, non_blocking=True)
            orig = (batch["orig"].to(device, non_blocking=True)
                    if "orig" in batch else None)
            if use_cl:
                src = src.contiguous(memory_format=mem_fmt)
                tgt = tgt.contiguous(memory_format=mem_fmt)
            if warm:
                # "ct_ae" autoencodes the CT target (tgt -> tgt);
                # "cbct_ae" autoencodes the CBCT source (src -> src).
                if cfg.train.warmup_mode == "ct_ae":
                    inp, real = tgt, tgt
                else:
                    inp, real = src, src
            else:
                inp, real = src, tgt

            # ---- generator step -------------------------------------------
            use_disc = (not warm) and (cfg.loss.lambda_gan > 0.0)
            with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
                fake = gen_fwd(inp)
                if not use_disc:
                    disc_out = None
                elif fake.ndim == 5:
                    b_, ch_, d_, h_, w_ = fake.shape
                    disc_out = disc_fwd(
                        fake.permute(0, 2, 1, 3, 4).reshape(b_ * d_, ch_, h_, w_))
                else:
                    disc_out = disc_fwd(fake)
                g_loss, g_parts = losses.generator(
                    fake, real, inp, disc_out,
                    l1_override=cfg.train.warmup_lambda_l1 if warm else 0.0,
                    orig=orig)

            scaler.scale(g_loss / accum).backward()
            step_now = ((it + 1) % accum == 0) or ((it + 1) == steps)
            if step_now:
                if cfg.train.grad_clip:
                    scaler.unscale_(opt_g)
                    torch.nn.utils.clip_grad_norm_(gen.parameters(), cfg.train.grad_clip)
                scaler.step(opt_g)
                scaler.update()
                opt_g.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(gen)

            # ---- discriminator step (skipped during warmup or when lambda_gan == 0)
            if use_disc:
                with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
                    d_loss, d_parts = losses.discriminator(
                        disc_fwd, real, fake, orig=orig)
                scaler.scale(d_loss / accum).backward()
                if step_now:
                    scaler.step(opt_d)
                    scaler.update()
                    opt_d.zero_grad(set_to_none=True)
            else:
                d_parts = {}

            seen_g += g_parts.get("g", 0.0)
            seen_d += d_parts.get("d", 0.0)
            if it % cfg.train.log_every == 0:
                loop.set_postfix(**{k: round(g_parts.get(k, 0.0), 3)
                                    for k in ("g", "ngf", "msssim", "gan")})
                log.write(kind="step", epoch=epoch, step=it, lr_g=lr_g,
                          **g_parts, **d_parts)
        loop.close()

        rec = {"kind": "train", "epoch": epoch, "warmup": warm,
               "disc_updates": 0 if warm else steps,
               "g": seen_g / max(steps, 1), "d": seen_d / max(steps, 1),
               "sec": round(time.time() - t0, 1), "lr_g": lr_g}

        # ---- validation (on EMA weights when EMA is on, else raw) ----------
        if validate_fn is not None and (epoch % cfg.train.val_every == 0
                                        or epoch == cfg.train.epochs):
            restore = None
            if ema is not None:
                restore = _ema_weights(gen, ema)
            res = validate_fn(gen, epoch)
            if restore is not None:
                restore()
            ov = res.get("overall", {})
            rec.update({f"val_{k}": v for k, v in ov.items()})
            # Per-anatomy breakdown, so the log shows *where* a change helps.
            for anat, am in (res.get("per_anatomy") or {}).items():
                rec.update({f"val_{anat}_{k}": v for k, v in am.items()})
            # Frozen benchmark subset (the volumes VJ016 was scored on). Kept
            # separate so a larger val split cannot break comparability.
            subs = res.get("subjects") or {}
            bench = [u for u in cfg.data.benchmark_subjects if u in subs]
            if bench:
                for k in ("mae_hu", "psnr_hu", "ssim"):
                    rec[f"bench_{k}"] = float(np.mean([subs[u][k] for u in bench]))
                rec["bench_n"] = len(bench)
            mae = ov.get("mae_hu", float("inf"))
            tag = "val(EMA)" if ema is not None else "val"
            detail = "  ".join(
                f"{a}:{m.get('mae_hu', float('nan')):.1f}"
                for a, m in sorted((res.get("per_anatomy") or {}).items()))
            print(f"  {tag}: MAE={mae:.2f} HU  "
                  f"PSNR={ov.get('psnr_hu', float('nan')):.2f} dB  "
                  f"n={ov.get('n_subjects', 0)}"
                  + (f"  [{detail}]" if detail else ""))
            if mae and mae < best.get("mae_hu", float("inf")):
                best = {"mae_hu": mae, "epoch": epoch}
                # Saved after the EMA weights are swapped back out, so "gen"
                # here is the RAW model. The val number above is the EMA score.
                # Consumers must use nextrt.export.load_generator (which merges
                # the ema shadow) to reproduce it.
                save_checkpoint(os.path.join(run_dir, "best.pt"),
                                {"gen": gen.state_dict(),
                                 "ema": ema.state_dict() if ema is not None else {},
                                 "epoch": epoch, "cfg": cfg.to_dict(), "best": best})
        log.write(**rec)

        ckpt = {"gen": gen.state_dict(), "disc": disc.state_dict(),
                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                "epoch": epoch, "best": best, "cfg": cfg.to_dict(),
                "ema": ema.state_dict() if ema is not None else {}}
        save_checkpoint(os.path.join(run_dir, "last.pt"), ckpt)
        if epoch % cfg.train.save_every == 0 or epoch == cfg.train.epochs:
            save_checkpoint(os.path.join(run_dir, f"e{epoch:04d}.pt"), ckpt)

    print(f"done. best val MAE-HU = {best.get('mae_hu')} at epoch {best.get('epoch')}")
    return run_dir
