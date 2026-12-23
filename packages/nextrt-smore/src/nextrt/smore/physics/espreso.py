"""Built-in ESPRESO PSF estimator (ported and cleaned up from SMORE v4.0.9)."""

import math
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .blur import estimate_kernel_fwhm_voxels
from .resample import resize_torch, target_pad


class _ConvReLU(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_c, out_c, (kernel_size, 1)),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class EspresoG(nn.Module):
    """Symmetric, unit-sum 1D PSF generator."""

    def __init__(
        self,
        num_channels: int = 256,
        kernel_size: int = 3,
        num_convs: int = 2,
        length: int = 21,
    ):
        super().__init__()
        size = length + (kernel_size - 1) * num_convs
        self.embedding = nn.Parameter(
            nn.init.kaiming_uniform_(
                torch.empty(1, num_channels, size, 1), a=math.sqrt(5)
            )
        )
        self.body = nn.Sequential(
            *[_ConvReLU(num_channels, num_channels, kernel_size) for _ in range(num_convs - 1)],
            nn.Conv2d(num_channels, 1, (kernel_size, 1)),
        )

    def forward(self) -> torch.Tensor:
        psf = self.body(self.embedding)
        psf = 0.5 * (psf + torch.flip(psf, dims=(2,)))
        return F.softmax(psf, dim=2)


class EspresoD(nn.Module):
    """Patch discriminator distinguishing through-plane vs blurred in-plane patches."""

    def __init__(self, num_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, num_channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_channels, num_channels * 2, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_channels * 2, num_channels * 4, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels * 4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _PeakLoss(nn.Module):
    def forward(self, kernel: torch.Tensor) -> torch.Tensor:
        op_f = torch.tensor([1.0, -1.0], device=kernel.device)[None, None, :, None]
        diff_f = F.conv2d(F.pad(kernel, (0, 0, 0, 1)), op_f).squeeze()
        mid = kernel.shape[2] // 2
        return torch.sum(F.relu(diff_f[:mid])) + torch.sum(F.relu(-diff_f[mid:]))


class _BoundaryLoss(nn.Module):
    def __init__(self, kernel_length: int):
        super().__init__()
        mask = torch.ones(kernel_length, dtype=torch.float32)
        if kernel_length > 4:
            mask[2:-2] = 0.0
        self.register_buffer("mask", mask[None, None, :, None])

    def forward(self, kernel: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.abs(kernel * self.mask))


class _EspresoPatchDataset(Dataset):
    """Gradient-weighted through-plane patch sampler for ESPRESO (matches smore v4.0.9)."""

    def __init__(self, vol_z: np.ndarray, patch_size: Tuple[int, int], n_patches: int):
        from scipy.ndimage import gaussian_filter

        self.patch_size = patch_size
        self.n_patches = n_patches
        ph, pw = patch_size
        pad_shape = (
            vol_z.shape[0] + ph,
            vol_z.shape[1] + ph,
            vol_z.shape[2] + pw,
        )
        vol_pad, _ = target_pad(vol_z, pad_shape, mode="zero")
        self.vol = torch.from_numpy(vol_pad.astype(np.float32))
        self.shape = self.vol.shape

        # Compute gradient-weighted marginal sampling distributions on interior region
        smooth = gaussian_filter(vol_pad.astype(np.float32), sigma=1.5)
        grads = np.gradient(smooth)
        gmag = np.sum([np.sqrt(np.abs(g)) for g in grads], axis=0)
        gmag[: ph // 2 + 1, :, :] = 0.0
        gmag[-ph // 2 - 1 :, :, :] = 0.0
        gmag[:, : ph // 2 + 1, :] = 0.0
        gmag[:, -ph // 2 - 1 :, :] = 0.0
        gmag[:, :, : pw // 2 + 1] = 0.0
        gmag[:, :, -pw // 2 - 1 :] = 0.0

        if float(gmag.sum()) > 1e-12:
            px = gmag.sum(axis=(1, 2)); px /= px.sum()
            py = gmag.sum(axis=(0, 2)); py /= py.sum()
            pz = gmag.sum(axis=(0, 1)); pz /= pz.sum()
            self.cx = np.random.choice(self.shape[0], size=n_patches, p=px)
            self.cy = np.random.choice(self.shape[1], size=n_patches, p=py)
            self.cz = np.random.choice(self.shape[2], size=n_patches, p=pz)
        else:
            self.cx = np.random.randint(ph // 2, max(ph // 2 + 1, self.shape[0] - ph // 2), size=n_patches)
            self.cy = np.random.randint(ph // 2, max(ph // 2 + 1, self.shape[1] - ph // 2), size=n_patches)
            self.cz = np.random.randint(pw // 2, max(pw // 2 + 1, self.shape[2] - pw // 2), size=n_patches)

    def __len__(self) -> int:
        return self.n_patches

    def __getitem__(self, i: int) -> torch.Tensor:
        ph, pw = self.patch_size
        cx, cy, cz = int(self.cx[i]), int(self.cy[i]), int(self.cz[i])
        z0 = max(0, min(cz - pw // 2, self.shape[2] - pw))
        if np.random.rand() > 0.5:
            x0 = max(0, min(cx - ph // 2, self.shape[0] - ph))
            patch = self.vol[x0 : x0 + ph, cy, z0 : z0 + pw]
        else:
            y0 = max(0, min(cy - ph // 2, self.shape[1] - ph))
            patch = self.vol[cx, y0 : y0 + ph, z0 : z0 + pw]

        if np.random.rand() > 0.5:
            patch = torch.flip(patch, dims=[0])
        if np.random.rand() > 0.5:
            patch = torch.flip(patch, dims=[1])
        return patch.unsqueeze(0)


def _clamp_kernel_fwhm(kernel: torch.Tensor, max_fwhm_vox: float) -> torch.Tensor:
    """Smoothly tighten an over-wide PSF via `k -> k^gamma / sum(k^gamma)` if FWHM > max_fwhm_vox.

    Preserves symmetry, unimodality, and non-negativity while preventing runaway ESPRESO
    widths on noisy/motion-prone scans from triggering Gibbs deconvolution ringing.
    """
    cur = estimate_kernel_fwhm_voxels(kernel)
    if cur <= max_fwhm_vox:
        return kernel
    k_base = kernel.clamp(min=1e-12)
    lo, hi = 1.0, 12.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        cand = k_base.pow(mid)
        cand = cand / cand.sum().clamp(min=1e-12)
        if estimate_kernel_fwhm_voxels(cand) > max_fwhm_vox:
            lo = mid
        else:
            hi = mid
    out = k_base.pow(hi)
    return out / out.sum().clamp(min=1e-12)


def estimate_psf_espreso(
    vol_z: np.ndarray,
    slice_separation: float,
    device: torch.device,
    n_taps: int = 21,
    n_adv_steps: int = 1000,
    batch_size: int = 128,
    lr: float = 1e-4,
    max_fwhm_ratio: float = 1.65,
    save_fpath: Optional[Path] = None,
    verbose: bool = True,
) -> Tuple[torch.Tensor, float]:
    """Estimate the 1D slice selection profile PSF directly from an anisotropic volume.

    Returns:
        (kernel_tensor of shape `(1, 1, n_taps, 1)` on CPU, elapsed_seconds)
    """
    st = time.time()
    pad_taps = n_taps // 2
    P = max(n_taps + 2, int(round(16 * slice_separation + 2 * pad_taps)))
    patch_size = (P, 16)

    g = EspresoG(length=n_taps).to(device)
    d = EspresoD().to(device)

    # Warmup toward delta impulse
    warmup_ds = _EspresoPatchDataset(vol_z, patch_size, batch_size * 50)
    warmup_loader = DataLoader(warmup_ds, batch_size=batch_size, num_workers=0)
    opt_g = torch.optim.AdamW(g.parameters(), lr=lr)
    ref_psf = torch.zeros(1, 1, n_taps, 1, device=device)
    ref_psf[:, :, n_taps // 2, :] = 1.0

    for x in warmup_loader:
        x = x.to(device)
        opt_g.zero_grad()
        est_psf = g()
        loss = F.mse_loss(F.conv2d(x, est_psf), F.conv2d(x, ref_psf))
        loss.backward()
        opt_g.step()

    # Adversarial training
    adv_ds = _EspresoPatchDataset(vol_z, patch_size, batch_size * 2 * n_adv_steps)
    adv_loader = DataLoader(adv_ds, batch_size=batch_size * 2, num_workers=0)
    opt_d = torch.optim.AdamW(d.parameters(), lr=lr)
    peak_loss_fn = _PeakLoss().to(device)
    bound_loss_fn = _BoundaryLoss(n_taps).to(device)

    iterator = tqdm(adv_loader, desc="ESPRESO PSF", disable=not verbose)
    for x in iterator:
        x = x.to(device)
        half = x.shape[0] // 2
        if half == 0:
            continue

        # Update G
        for p in d.parameters():
            p.requires_grad_(False)
        opt_g.zero_grad()
        est_psf = g()
        y = F.conv2d(x, est_psf)
        y = resize_torch(y, (slice_separation, 1.0), order=3)
        real_horiz = y[:half].permute(0, 1, 3, 2)
        fake_horiz = y[half:]
        g_logits = d(fake_horiz)
        g_adv = F.binary_cross_entropy_with_logits(g_logits, torch.full_like(g_logits, 0.9))
        g_loss = g_adv + 0.5 * peak_loss_fn(est_psf) + 10.0 * bound_loss_fn(est_psf)
        g_loss.backward()
        opt_g.step()

        # Update D
        for p in d.parameters():
            p.requires_grad_(True)
        opt_d.zero_grad()
        if np.random.rand() < 0.5:
            d_logits = d(real_horiz.detach())
            d_loss = F.binary_cross_entropy_with_logits(
                d_logits, torch.full_like(d_logits, 0.9)
            )
        else:
            d_logits = d(fake_horiz.detach())
            d_loss = F.binary_cross_entropy_with_logits(
                d_logits, torch.full_like(d_logits, 0.1)
            )
        d_loss.backward()
        opt_d.step()

    kernel = g().detach().cpu()
    kernel = kernel / kernel.sum()
    if max_fwhm_ratio is not None and max_fwhm_ratio > 0:
        max_fwhm_vox = max(1.5, float(max_fwhm_ratio) * float(slice_separation))
        raw_fwhm = estimate_kernel_fwhm_voxels(kernel)
        if raw_fwhm > max_fwhm_vox:
            kernel = _clamp_kernel_fwhm(kernel, max_fwhm_vox)
            if verbose:
                print(
                    f"[ESPRESO] Clamped over-wide PSF FWHM {raw_fwhm:.2f} -> "
                    f"{estimate_kernel_fwhm_voxels(kernel):.2f} vox (max={max_fwhm_vox:.2f} vox)"
                )
    if save_fpath is not None:
        save_fpath = Path(save_fpath)
        save_fpath.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(save_fpath), kernel.squeeze().numpy())

    return kernel, time.time() - st
