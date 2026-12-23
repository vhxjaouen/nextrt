"""Train the CT-domain autoencoder that backs the perceptual loss.

The encoder is the SAME backbone as the main generator: an ``RRDBGenerator2D``
with the model config. It is trained to reconstruct normalized real CT slices
(L1 + canonical MS-SSIM) until the features at `conv_in`/trunk/`conv_trunk` are
CT-specific. Those (frozen) features then drive the perceptual term of the
main CBCT->CT run.

Fixed vs the first version:
  * cosine LR decay (fixed 2e-4 made recon loss oscillate and rise, 0.47 -> 1.03);
  * held-out (val) reconstruction eval in HU every `val_every` epochs;
  * save the checkpoint by best *val* recon loss, not train loss.

Checkpoint format: ``{'state_dict': gen.state_dict(), 'cfg': {'model': {...}}}``
so ``loss.perceptual_ae`` in the training config points at it directly.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
from torch.utils.data import DataLoader

from nextrt.cbct.config import Config
from nextrt.cbct.data.dataset import SlicePairDataset2D
from nextrt.cbct.data.prepare import load_index
from nextrt.cbct.losses import ms_ssim_loss, ngf_loss, sobel_loss
from nextrt.cbct.models.registry import build_generator
from nextrt.cbct.utils import load_checkpoint, resolve_device, save_checkpoint, set_seed


def _ae_dtype(cfg: Config) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.ae.amp_dtype]


def _lr_at(epoch: int, total: int, lr: float, schedule: str, ratio: float) -> float:
    if schedule != "cosine" or total <= 1:
        return lr
    prog = min(max((epoch - 1) / (total - 1.0), 0.0), 1.0)
    return lr * (ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def recon_hu(rec_norm: torch.Tensor, tgt_norm: torch.Tensor,
             lo: float, hi: float):
    """MAE / PSNR of the reconstruction, expressed in HU."""
    span = max(hi - lo, 1e-8)
    rec_hu = (rec_norm.float() + 1.0) / 2.0 * span + lo
    tgt_hu = (tgt_norm.float() + 1.0) / 2.0 * span + lo
    mae = torch.mean((rec_hu - tgt_hu).abs())
    mse = torch.mean((rec_hu - tgt_hu) ** 2)
    psnr = 10.0 * torch.log10((span ** 2) / (mse + 1e-8))
    return float(mae), float(psnr)


@torch.no_grad()
def eval_ae(ae: torch.nn.Module, cfg: Config, index, device,
            n_slices: int = 8, patch: Optional[int] = None) -> dict:
    """Reconstruction quality of the AE on held-out (val) CT slices."""
    ae.eval()
    ds = SlicePairDataset2D(index, split="val", patch=patch or cfg.ae.patch,
                            augment=False, min_body_frac=cfg.data.min_body_frac,
                            seed=cfg.data.seed, anatomies=cfg.data.anatomies)
    if len(ds) == 0:
        return {"mae_hu": float("nan"), "psnr": float("nan"), "n": 0}
    rng = torch.Generator(device="cpu")
    rng.manual_seed(cfg.data.seed)
    idx = torch.randperm(len(ds), generator=rng)[:n_slices].long().tolist()

    maes, psnrs, ngfs = [], [], []
    lo, hi = cfg.ae.hu_range
    for i in idx:
        item = ds[i]
        # dataset samples are (C, H, W); add the batch dim before the net
        tgt = item["tgt"].to(device).unsqueeze(0)
        try:
            rec = ae(tgt)
        except torch.cuda.OutOfMemoryError:
            # fall back to a smaller patch without changing ae.patch
            rec = ae(tgt[..., : cfg.ae.patch // 2, : cfg.ae.patch // 2])
            tgt = tgt[..., : cfg.ae.patch // 2, : cfg.ae.patch // 2]
        mae, psnr = recon_hu(rec, tgt, lo, hi)
        ngf_val = float(ngf_loss(tgt.float(), rec.float(), alpha=cfg.ae.alpha_ngf))
        maes.append(mae)
        psnrs.append(psnr)
        ngfs.append(ngf_val)
    return {"mae_hu": float(sum(maes) / len(maes)),
            "psnr": float(sum(psnrs) / len(psnrs)),
            "ngf": float(sum(ngfs) / len(ngfs)),
            "n": len(maes)}


def train_ae(cfg: Config, out_path: Optional[str] = None,
             workers: Optional[int] = None, device_name: str = "auto") -> str:
    set_seed(cfg.data.seed)
    device = resolve_device(device_name)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    index = load_index(cfg)

    ds = SlicePairDataset2D(index, split="train", patch=cfg.ae.patch,
                            augment=True, min_body_frac=cfg.data.min_body_frac,
                            seed=cfg.data.seed, anatomies=cfg.data.anatomies)
    nw = cfg.train.num_workers if workers is None else int(workers)
    loader = DataLoader(ds, batch_size=cfg.ae.batch_size, shuffle=True,
                        num_workers=nw, pin_memory=(device.type == "cuda"),
                        drop_last=True, persistent_workers=(nw > 0))

    # The perceptual encoder IS the generator backbone (same module list/keys).
    ae = build_generator(cfg).to(device)
    if cfg.ae.init_from:
        ck = load_checkpoint(cfg.ae.init_from)
        sd = ck.get("state_dict") or ck.get("gen") or ck
        ae.load_state_dict(sd, strict=False)
        print(f"AE initialized from {cfg.ae.init_from}")
    use_cl = bool(cfg.ae.channels_last and device.type == "cuda")
    if use_cl:
        ae.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(ae.parameters(), lr=cfg.ae.lr)

    use_amp = bool(cfg.ae.amp and device.type == "cuda")
    dtype = _ae_dtype(cfg)

    out_path = out_path or cfg.ae.out_path or os.path.join(
        cfg.train.out_dir, "ae_ct.pt")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    print(f"AE run: {os.path.basename(out_path)}  backbone={cfg.model.name}  "
          f"device={device}  batch={cfg.ae.batch_size} patch={cfg.ae.patch}  "
          f"params {sum(p.numel() for p in ae.parameters())/1e6:.2f}M  "
          f"lr_schedule={cfg.ae.lr_schedule} epochs={cfg.ae.epochs}")
    from tqdm import tqdm

    best_val_recon = float("inf")
    for epoch in range(1, cfg.ae.epochs + 1):
        lr = _lr_at(epoch, cfg.ae.epochs, cfg.ae.lr, cfg.ae.lr_schedule,
                    cfg.ae.min_lr_ratio)
        for grp in opt.param_groups:
            grp["lr"] = lr

        ae.train()
        ds.set_epoch(epoch)
        total = 0.0
        steps = len(loader)
        if cfg.ae.max_steps_per_epoch:
            steps = min(steps, cfg.ae.max_steps_per_epoch)
        loop = tqdm(loader, total=steps, desc=f"AE ep{epoch}/{cfg.ae.epochs}", leave=False)
        for it, batch in enumerate(loop):
            if it >= steps:
                break
            tgt = batch["tgt"].to(device, non_blocking=True)
            if use_cl:
                tgt = tgt.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
                rec = ae(tgt)
                loss = (cfg.ae.lambda_l1 * torch.nn.functional.l1_loss(rec, tgt)
                        + cfg.ae.lambda_msssim * ms_ssim_loss(rec, tgt))
                if cfg.ae.lambda_ngf:
                    loss = loss + cfg.ae.lambda_ngf * ngf_loss(
                        tgt, rec, alpha=cfg.ae.alpha_ngf)
                if cfg.ae.lambda_sobel:
                    loss = loss + cfg.ae.lambda_sobel * sobel_loss(tgt, rec)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach())
        mean = total / max(steps, 1)

        line = f"  AE ep{epoch}: recon={mean:.4f} (lr={lr:.2e})"
        if cfg.ae.val_every and epoch % cfg.ae.val_every == 0 \
                or epoch == cfg.ae.epochs:
            ev = eval_ae(ae, cfg, index, device, cfg.ae.val_slices)
            line += (f"  val MAE-HU={ev['mae_hu']:.1f} PSNR={ev['psnr']:.2f}dB "
                     f"NGF={ev.get('ngf', 0.0):.4f}")
            if ev["mae_hu"] < best_val_recon:
                best_val_recon = ev["mae_hu"]
                save_checkpoint(out_path, {
                    "state_dict": ae.state_dict(),
                    "epoch": epoch,
                    "cfg": {"model": dict(cfg.model.to_dict()
                                           if hasattr(cfg.model, "to_dict") else {})},
                    "metrics": ev,
                })
        print(line)

    print(f"done. best AE val MAE-HU {best_val_recon:.1f} at {out_path}")
    return out_path