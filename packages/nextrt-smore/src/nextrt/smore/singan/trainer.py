"""Multi-slice SinGAN pyramid trainer and portable MDF discriminator checkpoint I/O."""

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm.auto import tqdm

from ..config import SinGANConfig
from .models import GeneratorConcatSkip2CleanAdd, WDiscriminator, weights_init
from .pyramid import build_reals_pyramid


def _calc_gradient_penalty(
    netD: nn.Module,
    real_data: torch.Tensor,
    fake_data: torch.Tensor,
    lambda_grad: float,
) -> torch.Tensor:
    b = real_data.shape[0]
    alpha = torch.rand(b, 1, 1, 1, device=real_data.device, dtype=real_data.dtype)
    interpolates = (alpha * real_data + (1.0 - alpha) * fake_data).detach().requires_grad_(True)
    disc_interp = netD(interpolates)
    gradients = torch.autograd.grad(
        outputs=disc_interp,
        inputs=interpolates,
        grad_outputs=torch.ones_like(disc_interp),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    # Per-pixel channel norm (dim=1), matching original SinGAN PatchGAN WGAN-GP!
    # Flattening across H*W inflates the norm by sqrt(H*W) and crushes D weights to zero.
    return ((gradients.norm(2, dim=1) - 1.0) ** 2).mean() * lambda_grad


def _write_grayscale_png(arr_uint8: "np.ndarray", path: Path) -> None:
    """Dependency-free 8-bit grayscale PNG writer (stdlib zlib + struct)."""
    import struct
    import zlib

    h, w = arr_uint8.shape
    raw = b"".join(b"\x00" + arr_uint8[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _save_singan_qc(
    save_path: Path,
    reals_fine: torch.Tensor,
    rec_fine: torch.Tensor,
    rand_fine: torch.Tensor,
) -> None:
    """Save visual QC PNG (rows: Real HR | G(z_opt) rec | G(z_rand) fake) and NIfTI stack."""
    import nibabel as nib
    import numpy as np

    n_show = min(4, reals_fine.shape[0])

    def to_u8(t: torch.Tensor) -> np.ndarray:
        x = ((t.detach().cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0)
        return (x * 255.0).round().astype(np.uint8)

    rows = []
    for tensor in (reals_fine[:n_show, 0], rec_fine[:n_show, 0], rand_fine[:n_show, 0]):
        tiles = [to_u8(tensor[i]) for i in range(n_show)]
        rows.append(np.concatenate(tiles, axis=1))
    montage = np.concatenate(rows, axis=0)
    qc_png = save_path.with_name(save_path.stem + "_qc.png")
    _write_grayscale_png(montage, qc_png)

    # Also save random generations as NIfTI stack for Slicer/ITK-SNAP inspection
    rand_np = ((rand_fine[:, 0].detach().cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0).transpose(1, 2, 0)
    qc_nii = save_path.with_name(save_path.stem + "_fake_samples.nii.gz")
    nib.save(nib.Nifti1Image(rand_np.astype(np.float32), np.eye(4)), str(qc_nii))


def _make_task_distorted_input(
    real_b: torch.Tensor,
    mode: str,
    blur_kernel: Optional[torch.Tensor] = None,
    slice_separation: float = 2.0,
    full_h: Optional[int] = None,
) -> torch.Tensor:
    """Create the scale-0 or task-specific distorted input for `sisr` / `smore_sr` MDF."""
    h, w = real_b.shape[2], real_b.shape[3]
    if mode == "smore_sr" and blur_kernel is not None and h >= 48:
        scale_ratio = min(1.0, float(h) / float(max(full_h or h, h)))
        k_full = blur_kernel.to(real_b.device, dtype=real_b.dtype)
        eff_len = max(3, int(round(k_full.shape[2] * scale_ratio)) | 1)
        if eff_len < k_full.shape[2]:
            k = F.interpolate(
                k_full.squeeze(-1), size=eff_len, mode="linear", align_corners=False
            ).unsqueeze(-1)
            k = k / k.sum().clamp(min=1e-8)
        else:
            k = k_full
        pad_t = (k.shape[2] - 1) // 2
        pad_b = k.shape[2] - 1 - pad_t
        bl = F.conv2d(F.pad(real_b, (0, 0, pad_t, pad_b), mode="replicate"), k)
        eff_sep = max(1.5, 1.0 + (float(slice_separation) - 1.0) * scale_ratio)
        ds_h = max(8, int(round(h / eff_sep)))
        ds = F.interpolate(bl, size=(ds_h, w), mode="bicubic", align_corners=False, antialias=False)
        us = F.interpolate(ds, size=(h, w), mode="bicubic", align_corners=False)
        return us.clamp(-1.0, 1.0)

    # Exact gfxdisp/mdf SISR coarsest-scale distortion: downsample by 2x and bicubic-upsample
    ds_h, ds_w = max(4, h // 2), max(4, w // 2)
    ds = F.interpolate(real_b, size=(ds_h, ds_w), mode="bicubic", align_corners=False, antialias=True)
    us = F.interpolate(ds, size=(h, w), mode="bicubic", align_corners=False)
    return us.clamp(-1.0, 1.0)


def _draw_concat(
    Gs: List[nn.Module],
    Zs: List[torch.Tensor],
    reals: List[torch.Tensor],
    noise_amps: List[float],
    batch_indices: torch.Tensor,
    mode: str,
    pad_size: int,
    device: torch.device,
    task_mode: str = "singan",
    blur_kernel: Optional[torch.Tensor] = None,
    slice_separation: float = 2.0,
    full_h: Optional[int] = None,
) -> torch.Tensor:
    """Propagate samples up the pyramid (`sisr`/`smore_sr` with z=0, or `singan` rand/rec)."""
    b = len(batch_indices)
    h0, w0 = reals[0].shape[2], reals[0].shape[3]
    eff_full_h = full_h if full_h is not None else reals[-1].shape[2]
    if task_mode in ("sisr", "smore_sr"):
        real0_b = reals[0][batch_indices.to(reals[0].device)].to(device)
        G_z = _make_task_distorted_input(
            real0_b,
            mode=task_mode,
            blur_kernel=blur_kernel,
            slice_separation=slice_separation,
            full_h=eff_full_h,
        )
    else:
        G_z = torch.zeros(b, 1, h0, w0, device=device)

    if len(Gs) == 0:
        return G_z

    m_pad = nn.ZeroPad2d(pad_size)
    for scale_i, (G, Z_opt_all, real_curr, real_next, n_amp) in enumerate(
        zip(Gs, Zs, reals[:-1], reals[1:], noise_amps)
    ):
        G_z = G_z[:, :, : real_curr.shape[2], : real_curr.shape[3]]
        G_z_pad = m_pad(G_z)

        if task_mode in ("sisr", "smore_sr"):
            # Mustafa et al. (WACV 2022) SISR protocol: z^k = 0, deterministic upscaling cascade
            z_in = G_z_pad
        elif mode == "rand":
            z_raw = torch.randn(b, 1, real_curr.shape[2], real_curr.shape[3], device=device)
            z_in = n_amp * m_pad(z_raw) + G_z_pad
        elif mode == "rec":
            z_pad = Z_opt_all[batch_indices.to(Z_opt_all.device)].to(device)
            z_in = n_amp * z_pad + G_z_pad
        else:
            raise ValueError(f"Unknown draw mode: {mode}")

        G_z = G(z_in.detach(), G_z_pad)
        G_z = F.interpolate(
            G_z,
            size=(real_next.shape[2], real_next.shape[3]),
            mode="bicubic",
            align_corners=False,
            antialias=False,
        ).clamp(-1.0, 1.0)
        if task_mode == "smore_sr" and blur_kernel is not None and scale_i == len(Gs) - 1:
            # Apply scale-proportional SMORE 1D PSF distortion on the incoming scale only
            G_z = _make_task_distorted_input(
                G_z,
                mode="smore_sr",
                blur_kernel=blur_kernel,
                slice_separation=slice_separation,
                full_h=eff_full_h,
            )

    return G_z


def _train_single_scale(
    netD: WDiscriminator,
    netG: GeneratorConcatSkip2CleanAdd,
    reals: List[torch.Tensor],
    Gs: List[nn.Module],
    Zs: List[torch.Tensor],
    noise_amps: List[float],
    cfg: SinGANConfig,
    device: torch.device,
    blur_kernel: Optional[torch.Tensor] = None,
    slice_separation: float = 2.0,
    verbose: bool = True,
) -> Tuple[torch.Tensor, float, GeneratorConcatSkip2CleanAdd, WDiscriminator]:
    scale_idx = len(Gs)
    task_mode = cfg.mode.lower()
    real_all = reals[scale_idx].to(device)  # (N_planes, 1, H_s, W_s)
    n_planes, _, h_s, w_s = real_all.shape
    batch_size = min(cfg.batch_size, n_planes)

    pad_size = int(((cfg.ker_size - 1) * cfg.num_layer) // 2)
    m_pad = nn.ZeroPad2d(pad_size)

    # Precompute deterministic input `prev_all` for task-specific `sisr`/`smore_sr` modes!
    if task_mode in ("sisr", "smore_sr"):
        z_opt_all = m_pad(torch.zeros(n_planes, 1, h_s, w_s, device=device))
        with torch.no_grad():
            all_idx = torch.arange(n_planes, device=device)
            prev_unpad = _draw_concat(
                Gs, Zs, reals[: scale_idx + 1], noise_amps, all_idx, "rec", pad_size, device,
                task_mode=task_mode, blur_kernel=blur_kernel, slice_separation=slice_separation,
                full_h=reals[-1].shape[2],
            )
            z_prev_all = m_pad(prev_unpad)
        noise_amp = 0.0
    else:
        # Unconditional SinGAN mode
        if scale_idx == 0:
            z_opt_all = m_pad(torch.randn(n_planes, 1, h_s, w_s, device=device))
        else:
            z_opt_all = m_pad(torch.zeros(n_planes, 1, h_s, w_s, device=device))

        with torch.no_grad():
            all_idx = torch.arange(n_planes, device=device)
            if scale_idx == 0:
                z_prev_all = m_pad(torch.zeros_like(real_all))
                noise_amp = 1.0
            else:
                z_prev_unpad = _draw_concat(
                    Gs, Zs, reals[: scale_idx + 1], noise_amps, all_idx, "rec", pad_size, device,
                    task_mode="singan",
                )
                rmse = torch.sqrt(F.mse_loss(real_all, z_prev_unpad) + 1e-12).item()
                noise_amp = float(cfg.noise_amp_init * rmse)
                z_prev_all = m_pad(z_prev_unpad)

    optD = optim.Adam(netD.parameters(), lr=cfg.lr_d, betas=(cfg.beta1, 0.999))
    optG = optim.Adam(netG.parameters(), lr=cfg.lr_g, betas=(cfg.beta1, 0.999))
    milestone = max(1, int(0.8 * cfg.niter))
    schD = optim.lr_scheduler.MultiStepLR(optD, milestones=[milestone], gamma=cfg.gamma)
    schG = optim.lr_scheduler.MultiStepLR(optG, milestones=[milestone], gamma=cfg.gamma)

    pbar = tqdm(
        range(cfg.niter),
        desc=f"MDF-{task_mode} scale {scale_idx} ({h_s}x{w_s})",
        disable=not verbose,
        leave=False,
    )
    for _ in pbar:
        if n_planes > batch_size:
            b_idx = torch.randperm(n_planes, device=device)[:batch_size]
        else:
            b_idx = torch.arange(n_planes, device=device)

        real_b = real_all[b_idx]
        z_opt_b = z_opt_all[b_idx]
        z_prev_b = z_prev_all[b_idx]

        # ---- (1) Update Discriminator D ----
        for _ in range(cfg.d_steps):
            netD.zero_grad()
            errD_real = -netD(real_b).mean()

            with torch.no_grad():
                if task_mode in ("sisr", "smore_sr"):
                    fake_b = netG(z_prev_b, z_prev_b)
                elif scale_idx == 0:
                    prev_b = m_pad(torch.zeros_like(real_b))
                    noise_b = m_pad(torch.randn_like(real_b))
                    fake_b = netG(noise_b, prev_b)
                else:
                    prev_unpad = _draw_concat(
                        Gs, Zs, reals[: scale_idx + 1], noise_amps, b_idx, "rand", pad_size, device,
                        task_mode="singan",
                    )
                    prev_b = m_pad(prev_unpad)
                    noise_b = noise_amp * m_pad(torch.randn_like(real_b)) + prev_b
                    fake_b = netG(noise_b, prev_b)

            errD_fake = netD(fake_b.detach()).mean()
            gp = _calc_gradient_penalty(netD, real_b, fake_b.detach(), cfg.lambda_grad)
            errD = errD_real + errD_fake + gp
            errD.backward()
            optD.step()

        # ---- (2) Update Generator G ----
        for _ in range(cfg.g_steps):
            netG.zero_grad()
            if task_mode in ("sisr", "smore_sr"):
                fake_b = netG(z_prev_b.detach(), z_prev_b)
                errG = -netD(fake_b).mean()
                rec_loss = cfg.alpha_rec * F.mse_loss(fake_b, real_b) if cfg.alpha_rec > 0 else 0.0
                (errG + rec_loss).backward()
            else:
                if scale_idx == 0:
                    prev_b = m_pad(torch.zeros_like(real_b))
                    noise_b = m_pad(torch.randn_like(real_b))
                else:
                    with torch.no_grad():
                        prev_unpad = _draw_concat(
                            Gs, Zs, reals[: scale_idx + 1], noise_amps, b_idx, "rand", pad_size, device,
                            task_mode="singan",
                        )
                    prev_b = m_pad(prev_unpad)
                    noise_b = noise_amp * m_pad(torch.randn_like(real_b)) + prev_b

                fake_b = netG(noise_b, prev_b)
                errG = -netD(fake_b).mean()
                if cfg.alpha_rec > 0:
                    z_rec_in = noise_amp * z_opt_b + z_prev_b
                    rec_loss = cfg.alpha_rec * F.mse_loss(netG(z_rec_in.detach(), z_prev_b), real_b)
                else:
                    rec_loss = torch.tensor(0.0, device=device)
                (errG + rec_loss).backward()

            optG.step()

        schD.step()
        schG.step()

    return z_opt_all.detach().cpu(), noise_amp, netG, netD


def save_singan_checkpoint(
    path: Union[str, Path],
    Ds: List[WDiscriminator],
    Gs: Optional[List[GeneratorConcatSkip2CleanAdd]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save SinGAN discriminators cleanly as portable state_dicts + architecture configs."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": "nextrt_smore_mdf_v1",
        "D_configs": [D.cfg for D in Ds],
        "D_state_dicts": [{k: v.detach().cpu() for k, v in D.state_dict().items()} for D in Ds],
        "metadata": metadata or {},
    }
    if Gs is not None:
        payload["G_configs"] = [G.cfg for G in Gs]
        payload["G_state_dicts"] = [
            {k: v.detach().cpu() for k, v in G.state_dict().items()} for G in Gs
        ]
    torch.save(payload, str(out_path))
    return out_path


def _convert_legacy_discriminator(legacy_d: nn.Module) -> WDiscriminator:
    """Convert a pickled legacy SinGAN `WDiscriminator` into our clean `WDiscriminator`."""
    sd = legacy_d.state_dict()
    head_w = sd["head.conv.weight"]
    nfc, nc_im, ker_size, _ = head_w.shape
    tail_w = sd["tail.weight"]
    min_nfc = int(tail_w.shape[1])
    body_blocks = sorted(
        {k.split(".")[1] for k in sd.keys() if k.startswith("body.block")}
    )
    num_layer = len(body_blocks) + 2
    padd_size = int(getattr(getattr(legacy_d, "tail", None), "padding", (0, 0))[0])

    clean_d = WDiscriminator(
        nfc=int(nfc),
        min_nfc=min_nfc,
        nc_im=int(nc_im),
        ker_size=int(ker_size),
        num_layer=num_layer,
        padd_size=padd_size,
    )
    clean_d.load_state_dict(sd, strict=True)
    return clean_d


def load_discriminators(
    path: Union[str, Path],
    device: torch.device,
) -> List[WDiscriminator]:
    """Load frozen `WDiscriminator` cascade from either `nextrt_smore_mdf_v1` or legacy `Ds.pth`."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)

    discs: List[WDiscriminator] = []
    if isinstance(ckpt, dict) and ckpt.get("format") == "nextrt_smore_mdf_v1":
        for d_cfg, d_sd in zip(ckpt["D_configs"], ckpt["D_state_dicts"]):
            d = WDiscriminator(**d_cfg)
            d.load_state_dict(d_sd)
            discs.append(d)
    elif isinstance(ckpt, list):
        # Legacy sinGAN_MDF / SMORE_LaTIM pickled list of WDiscriminator modules
        for item in ckpt:
            if isinstance(item, WDiscriminator):
                discs.append(item)
            elif isinstance(item, nn.Module):
                discs.append(_convert_legacy_discriminator(item))
            else:
                raise TypeError(f"Unsupported element in legacy Ds checkpoint: {type(item)}")
    else:
        raise ValueError(f"Unrecognized SinGAN MDF checkpoint format in {path}")

    for d in discs:
        d.to(device).eval()
        for p in d.parameters():
            p.requires_grad_(False)
    return discs


def train_multislice_singan(
    planes_neg1_1: torch.Tensor,
    cfg: SinGANConfig,
    device: torch.device,
    save_path: Optional[Union[str, Path]] = None,
    blur_kernel: Optional[torch.Tensor] = None,
    slice_separation: float = 2.0,
    verbose: bool = True,
) -> Tuple[List[WDiscriminator], float]:
    """Train a multi-scale SinGAN / Task-Specific MDF pyramid on 1+ HR slices in `[-1, 1]`.

    Returns:
        (frozen list of WDiscriminator modules on `device`, elapsed_seconds)
    """
    st = time.time()
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    task_mode = cfg.mode.lower()
    reals, stop_scale, eff_scale_factor = build_reals_pyramid(
        planes_neg1_1,
        min_size=cfg.min_size,
        max_size=cfg.max_size,
        scale_factor_init=cfg.scale_factor,
    )

    Gs: List[GeneratorConcatSkip2CleanAdd] = []
    Ds: List[WDiscriminator] = []
    Zs: List[torch.Tensor] = []
    noise_amps: List[float] = []
    scale_diagnostics: List[Dict[str, float]] = []
    nfc_prev = -1

    if verbose:
        print(
            f"[MDF-{task_mode}] Training on {planes_neg1_1.shape[0]} HR plane(s) "
            f"across {stop_scale + 1} scale(s) "
            f"({reals[0].shape[2]}x{reals[0].shape[3]} -> {reals[-1].shape[2]}x{reals[-1].shape[3]}) "
            f"alpha={cfg.alpha_rec}"
        )

    # Blur kernel used purely for health-check verification D(HR) vs D(blurred)
    blur_1d = torch.tensor([0.06, 0.24, 0.40, 0.24, 0.06], device=device)
    blur_2d = (blur_1d[:, None] * blur_1d[None, :])[None, None, :, :]

    for scale_num in range(stop_scale + 1):
        nfc = min(int(cfg.nfc * pow(2, math.floor(scale_num / 4))), 128)
        min_nfc = min(int(cfg.min_nfc * pow(2, math.floor(scale_num / 4))), 128)

        netG = GeneratorConcatSkip2CleanAdd(
            nfc=nfc,
            min_nfc=min_nfc,
            nc_im=1,
            ker_size=cfg.ker_size,
            num_layer=cfg.num_layer,
            padd_size=cfg.padd_size,
        ).to(device)
        netD = WDiscriminator(
            nfc=nfc,
            min_nfc=min_nfc,
            nc_im=1,
            ker_size=cfg.ker_size,
            num_layer=cfg.num_layer,
            padd_size=cfg.padd_size,
        ).to(device)

        netG.apply(weights_init)
        netD.apply(weights_init)

        if nfc == nfc_prev and len(Gs) > 0:
            netG.load_state_dict(Gs[-1].state_dict())
            netD.load_state_dict(Ds[-1].state_dict())

        z_opt, n_amp, netG, netD = _train_single_scale(
            netD=netD,
            netG=netG,
            reals=reals,
            Gs=Gs,
            Zs=Zs,
            noise_amps=noise_amps,
            cfg=cfg,
            device=device,
            blur_kernel=blur_kernel,
            slice_separation=slice_separation,
            verbose=verbose,
        )

        netG.eval()
        netD.eval()
        for p in netG.parameters():
            p.requires_grad_(False)
        for p in netD.parameters():
            p.requires_grad_(False)

        Gs.append(netG)
        Ds.append(netD)
        Zs.append(z_opt)
        noise_amps.append(n_amp)
        nfc_prev = nfc

        # Per-scale critic health check: verify D(real) vs D(blurred) and D(fake)
        with torch.no_grad():
            pad_size = int(((cfg.ker_size - 1) * cfg.num_layer) // 2)
            m_pad = nn.ZeroPad2d(pad_size)
            n_eval = min(4, reals[scale_num].shape[0])
            eval_idx = torch.arange(n_eval, device=device)
            real_eval = reals[scale_num][:n_eval].to(device)
            blur_eval = F.conv2d(real_eval, blur_2d, padding=2)

            if task_mode in ("sisr", "smore_sr"):
                prev_u = _draw_concat(
                    Gs[:-1], Zs[:-1], reals[: scale_num + 1], noise_amps[:-1], eval_idx, "rec", pad_size, device,
                    task_mode=task_mode, blur_kernel=blur_kernel, slice_separation=slice_separation,
                )
                prev_pad = m_pad(prev_u)
                fake_eval = netG(prev_pad, prev_pad)
            elif scale_num == 0:
                prev_rand = m_pad(torch.zeros_like(real_eval))
                noise_rand = m_pad(torch.randn_like(real_eval))
                fake_eval = netG(noise_rand, prev_rand)
            else:
                prev_u = _draw_concat(
                    Gs[:-1], Zs[:-1], reals[: scale_num + 1], noise_amps[:-1], eval_idx, "rand", pad_size, device,
                    task_mode="singan",
                )
                prev_rand = m_pad(prev_u)
                noise_rand = n_amp * m_pad(torch.randn_like(real_eval)) + prev_rand
                fake_eval = netG(noise_rand, prev_rand)

            d_real = float(netD(real_eval).mean().item())
            d_blur = float(netD(blur_eval).mean().item())
            d_fake = float(netD(fake_eval).mean().item())
            diag = {
                "scale": scale_num,
                "h": int(real_eval.shape[2]),
                "w": int(real_eval.shape[3]),
                "d_real": round(d_real, 4),
                "d_blur": round(d_blur, 4),
                "d_fake": round(d_fake, 4),
                "margin_real_vs_blur": round(d_real - d_blur, 4),
                "w_dist": round(d_real - d_fake, 4),
            }
            scale_diagnostics.append(diag)
            if verbose:
                print(
                    f"  [MDF-{task_mode} scale {scale_num:2d} {diag['h']:3d}x{diag['w']:3d}] "
                    f"D(real)={d_real:+.3f} D(blur)={d_blur:+.3f} D(fake)={d_fake:+.3f} | "
                    f"margin(real-blur)={d_real - d_blur:+.3f} W-dist={d_real - d_fake:+.3f}"
                )

    if save_path is not None:
        save_path = Path(save_path)
        save_singan_checkpoint(
            save_path,
            Ds=Ds,
            Gs=Gs,
            metadata={
                "mode": task_mode,
                "n_planes": int(planes_neg1_1.shape[0]),
                "plane_hw": [int(planes_neg1_1.shape[2]), int(planes_neg1_1.shape[3])],
                "n_scales": len(Ds),
                "eff_scale_factor": eff_scale_factor,
                "scale_diagnostics": scale_diagnostics,
            },
        )
        # Generate visual QC montage (Real | Distorted/Upscaled Input | G(input)) at finest scale
        with torch.no_grad():
            pad_size = int(((cfg.ker_size - 1) * cfg.num_layer) // 2)
            m_pad = nn.ZeroPad2d(pad_size)
            n_qc = min(4, reals[-1].shape[0])
            qc_idx = torch.arange(n_qc, device=device)
            real_fine = reals[-1][:n_qc].to(device)
            if task_mode in ("sisr", "smore_sr"):
                prev_u = _draw_concat(
                    Gs[:-1], Zs[:-1], reals, noise_amps[:-1], qc_idx, "rec", pad_size, device,
                    task_mode=task_mode, blur_kernel=blur_kernel, slice_separation=slice_separation,
                )
                prev_pad = m_pad(prev_u)
                out_fine = Gs[-1](prev_pad, prev_pad)
                _save_singan_qc(save_path, real_fine, prev_u, out_fine)
            elif len(Gs) == 1:
                prev_rec = m_pad(torch.zeros_like(real_fine))
                z_rec = Zs[0][:n_qc].to(device)
                z_rnd = m_pad(torch.randn_like(real_fine))
                _save_singan_qc(save_path, real_fine, Gs[-1](z_rec, prev_rec), Gs[-1](z_rnd, prev_rec))
            else:
                prev_rec = m_pad(
                    _draw_concat(Gs[:-1], Zs[:-1], reals, noise_amps[:-1], qc_idx, "rec", pad_size, device, task_mode="singan")
                )
                prev_rnd = m_pad(
                    _draw_concat(Gs[:-1], Zs[:-1], reals, noise_amps[:-1], qc_idx, "rand", pad_size, device, task_mode="singan")
                )
                z_rec = noise_amps[-1] * Zs[-1][:n_qc].to(device) + prev_rec
                z_rnd = noise_amps[-1] * m_pad(torch.randn_like(real_fine)) + prev_rnd
                _save_singan_qc(save_path, real_fine, Gs[-1](z_rec, prev_rec), Gs[-1](z_rnd, prev_rnd))

    return Ds, time.time() - st
