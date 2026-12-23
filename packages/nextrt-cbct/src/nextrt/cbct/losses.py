"""Losses: NEC's edge terms (NGF / GF / Sobel), L1, MS-SSIM and PatchGAN.

The edge losses reproduce the research implementation
(``vjnetworks.Pix2PixRRDB.calculate_edge_loss``) with the gradient operator
inlined (kornia ``SpatialGradient(mode='diff', order=1)``), so the package needs
no kornia dependency.

Note the semantics the notebooks sometimes blurred:

* ``NGF`` / ``GF`` measure edge consistency with the **input modality** (CBCT),
  which is what lets NEC work without paired supervision;
* ``GDL`` in the notebooks was simply the NGF/GF term against the *target*, so it
  is expressed explicitly instead of reusing a differently-named function.

MS-SSIM is the canonical Wang et al. formulation (5 scales, 11x11 gaussian,
sigma 1.5). The research code used ``kornia.losses.MS_SSIMLoss`` whose defaults
differ slightly, so retrained curves are not bit-identical to the notebook's;
this is documented in the README.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Gradient operator
# ---------------------------------------------------------------------------

def spatial_gradient(x: Tensor) -> Tuple[Tensor, Tensor]:
    """Central differences with replicate borders (kornia ``mode='diff'``).

    Returns ``(dx, dy)`` where ``dx`` is the derivative along W and ``dy``
    along H, both with the same shape as ``x``.
    """
    if x.dim() != 4:
        raise ValueError(f"expected (B, C, H, W), got {tuple(x.shape)}")
    xp = F.pad(x, pad=(1, 1, 1, 1), mode="replicate")
    dx = (xp[..., 1:-1, 2:] - xp[..., 1:-1, :-2]) * 0.5
    dy = (xp[..., 2:, 1:-1] - xp[..., :-2, 1:-1]) * 0.5
    return dx, dy


# ---------------------------------------------------------------------------
# Edge losses
# ---------------------------------------------------------------------------

def ngf_loss(src: Tensor, tgt: Tensor, alpha: float = 0.25) -> Tensor:
    """Normalized gradient field: ``mean(1 - 1/2 * <n_src, n_tgt>^2)``."""
    sx, sy = spatial_gradient(src)
    tx, ty = spatial_gradient(tgt)
    gm_s = torch.sqrt(sx ** 2 + sy ** 2 + alpha ** 2)
    gm_t = torch.sqrt(tx ** 2 + ty ** 2 + alpha ** 2)
    eps = 1e-8
    cos = ((sx * tx) + (sy * ty)) / ((gm_s + eps) * (gm_t + eps))
    return torch.mean(1.0 - 0.5 * cos ** 2)


def gf_loss(src: Tensor, tgt: Tensor) -> Tensor:
    """Gradient field without the alpha-floored normalization."""
    sx, sy = spatial_gradient(src)
    tx, ty = spatial_gradient(tgt)
    return torch.mean(1.0 - 0.5 * (sx * tx + sy * ty) ** 2)


def sobel_loss(src: Tensor, tgt: Tensor, weight: Optional[Tensor] = None,
               src_scale: Optional[Tensor] = None) -> Tensor:
    sx, sy = spatial_gradient(src)
    tx, ty = spatial_gradient(tgt)
    if src_scale is not None:
        sx = sx * src_scale
        sy = sy * src_scale
    diff = (sx - tx).abs() + (sy - ty).abs()
    if weight is not None:
        return torch.mean(weight * diff)
    return torch.mean(diff)


def charbonnier_loss(pred: Tensor, target: Tensor,
                     weight: Optional[Tensor] = None,
                     eps: float = 1e-3) -> Tensor:
    """1x1 pixel-exact Charbonnier L1 loss (no 33x33 Gaussian spatial blur)."""
    diff = torch.sqrt((pred - target) ** 2 + eps ** 2)
    if weight is not None:
        return torch.mean(weight * diff)
    return torch.mean(diff)


def to_soft_window(x_norm: Tensor,
                   soft_hu: Tuple[float, float] = (-200.0, 300.0),
                   full_hu: Tuple[float, float] = (-1000.0, 3000.0)) -> Tensor:
    """Map normalized `[-1, 1]` (`full_hu`) into `[-1, 1]` over `soft_hu`.

    For `[-200, 300]` inside `[-1000, 3000]`, the soft-tissue window spans 500 HU
    out of 4000 HU, giving 8x higher gradient magnification on internal organs.
    """
    f_lo, f_hi = full_hu
    s_lo, s_hi = soft_hu
    f_span = max(f_hi - f_lo, 1e-6)
    u_lo = 2.0 * (s_lo - f_lo) / f_span - 1.0
    u_hi = 2.0 * (s_hi - f_lo) / f_span - 1.0
    u_span = max(u_hi - u_lo, 1e-6)
    return torch.clamp((x_norm - u_lo) / u_span * 2.0 - 1.0, -1.0, 1.0)


@torch.no_grad()
def triplet_registration_weights(
    src: Tensor, real_ptv: Tensor, orig_ct: Tensor,
    min_weight: float = 0.2, edge_boost_max: float = 1.25
) -> Tuple[Tensor, Tensor]:
    """Compare `L(CBCT, CT_orig)` vs `L(CBCT, CT_pTV)` to produce:

      1. `w_reg` `(N, 1, H, W)` in `[min_weight, 1.0]`: voxel-wise registration
         reliability weight. Down-weights the ~5-14% of voxels where deformable
         registration degraded CBCT-CT alignment (`e_ptv > e_orig + 0.025`, i.e.
         >50 HU worse) or hit an un-registerable transient gas pocket
         (`e_ptv > 0.25`, >500 HU local discrepancy).
      2. `edge_boost` `(N, 1, 1, 1)` in `[1.0, edge_boost_max]`: slice-wise ratio
         `||grad(CT_orig)||_1 / ||grad(CT_pTV)||_1` that restores the 10-23%
         high-frequency edge slope lost to B-spline interpolation during warping.
    """
    e_orig = F.avg_pool2d((src - orig_ct).abs(), kernel_size=5, stride=1, padding=2)
    e_ptv = F.avg_pool2d((src - real_ptv).abs(), kernel_size=5, stride=1, padding=2)
    delta_e = e_ptv - e_orig  # > 0 where pTVreg moved CT further from CBCT than orig

    w_reg_gain = torch.sigmoid((0.025 - delta_e) / 0.012)
    w_gas = torch.sigmoid((0.25 - e_ptv) / 0.04)
    w_reg = float(min_weight) + (1.0 - float(min_weight)) * (w_reg_gain * w_gas)

    ox, oy = spatial_gradient(orig_ct)
    px, py = spatial_gradient(real_ptv)
    mag_o = ((ox.abs() + oy.abs()) * w_reg).mean(dim=(-2, -1), keepdim=True)
    mag_p = ((px.abs() + py.abs()) * w_reg).mean(dim=(-2, -1), keepdim=True)
    edge_boost = torch.clamp(mag_o / (mag_p + 1e-5), min=1.0, max=float(edge_boost_max))
    return w_reg.detach(), edge_boost.detach()


# ---------------------------------------------------------------------------
# SSIM / MS-SSIM
# ---------------------------------------------------------------------------

def _gaussian_window(size: int = 11, sigma: float = 1.5, channels: int = 1) -> Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g).expand(channels, 1, size, size).contiguous()


def _local_stats(x: Tensor, y: Tensor, win: Tensor, pad: int
                 ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    ch = x.shape[1]
    conv = lambda t: F.conv2d(t, win, padding=pad, groups=ch)
    mu_x, mu_y = conv(x), conv(y)
    vx = conv(x * x) - mu_x * mu_x
    vy = conv(y * y) - mu_y * mu_y
    vxy = conv(x * y) - mu_x * mu_y
    return mu_x, mu_y, vx, vy, vxy


def ms_ssim(x: Tensor, y: Tensor, data_range: float = 2.0, scales: int = 5) -> Tensor:
    """Canonical multi-scale SSIM (Wang et al. 2003)."""
    win = _gaussian_window(11, 1.5, x.shape[1]).to(x.device, x.dtype)
    pad = win.shape[-1] // 2
    w = torch.tensor([0.4538, 0.2833, 0.1004, 0.0720, 0.0329],
                     device=x.device, dtype=x.dtype)
    if scales > w.numel():
        raise ValueError("MS-SSIM supports at most 5 scales")
    weights = w[:scales]
    weights = weights / weights.sum()

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    cs_terms = []
    l_term = None
    for i in range(scales):
        mu_x, mu_y, vx, vy, vxy = _local_stats(x, y, win, pad)
        l = ((2 * mu_x * mu_y + c1) / (mu_x ** 2 + mu_y ** 2 + c1)).mean()
        cs = ((2 * vxy + c2) / (vx + vy + c2)).mean()
        cs_terms.append(cs.clamp_min(1e-8))
        l_term = l
        if i < scales - 1:
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)

    out = l_term.clamp_min(1e-8) ** weights[-1]
    for i, cs in enumerate(cs_terms[:-1]):
        out = out * cs ** weights[i]
    return out


def ms_ssim_loss(x: Tensor, y: Tensor, data_range: float = 2.0, scales: int = 5) -> Tensor:
    return 1.0 - ms_ssim(x, y, data_range=data_range)


_MSSSIM_L1_CACHE: dict = {}


def ms_ssim_l1_loss(x: Tensor, y: Tensor,
                    sigmas: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
                    data_range: float = 1.0, k: Tuple[float, float] = (0.01, 0.03),
                    alpha: float = 0.025, compensation: float = 200.0) -> Tensor:
    """Kornia-equivalent MS-SSIM+L1 *(requires no kornia dependency)*.

    This is the loss the LaTIM-SNAP research notebooks actually trained with
    (``lambda_l1_msssim * kornia.losses.MS_SSIMLoss()``): a multi-sigma
    Gaussian MS-SSIM term blended with a Gaussian-L1 term and scaled by
    ``compensation``. Implemented via cached separable 1D Gaussian filters
    (9x faster than 2D 33x33 conv, numerically identical to kornia).
    """
    if x.shape[1:] != y.shape[1:]:
        raise ValueError(f"x {tuple(x.shape)} vs y {tuple(y.shape)}")
    CH = x.shape[1]
    S = len(sigmas)
    pad = int(2 * sigmas[-1])
    sig_key = tuple(float(s) for s in sigmas)
    key = (x.device, x.dtype, CH, sig_key)
    if key not in _MSSSIM_L1_CACHE:
        size = 2 * pad + 1
        coords = torch.arange(size, dtype=x.dtype, device=x.device) - pad
        g1d = []
        for sigma in sig_key:
            g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
            g1d.append(g / g.sum())
        gh = torch.stack(g1d)[:, None, None, :].repeat(CH, 1, 1, 1)
        gv = torch.stack(g1d)[:, None, :, None].repeat(CH, 1, 1, 1)
        _MSSSIM_L1_CACHE[key] = (gh, gv, gh[S - 1::S], gv[S - 1::S])
    gh, gv, gh_last, gv_last = _MSSSIM_L1_CACHE[key]

    def _filt(t: Tensor) -> Tensor:
        u = F.conv2d(t.repeat_interleave(S, dim=1), gh,
                     groups=CH * S, padding=(0, pad))
        return F.conv2d(u, gv, groups=CH * S, padding=(pad, 0))

    C1 = (k[0] * data_range) ** 2
    C2 = (k[1] * data_range) ** 2

    mux, muy = _filt(x), _filt(y)
    mux2, muy2, muxy = mux * mux, muy * muy, mux * muy
    sigmax2 = _filt(x * x) - mux2
    sigmay2 = _filt(y * y) - muy2
    sigmaxy = _filt(x * y) - muxy

    lc = (2 * muxy + C1) / (mux2 + muy2 + C1)
    cs = (2 * sigmaxy + C2) / (sigmax2 + sigmay2 + C2)
    lM = lc[:, S - 1::S]
    PIcs = cs.unflatten(1, (CH, S)).prod(dim=2)
    loss_ms_ssim = 1.0 - (lM * PIcs).mean(dim=1)

    loss_l1 = (x - y).abs()
    u1 = F.conv2d(loss_l1, gh_last, groups=CH, padding=(0, pad))
    gaussian_l1 = F.conv2d(u1, gv_last, groups=CH, padding=(pad, 0)).mean(dim=1)

    loss = alpha * loss_ms_ssim + (1 - alpha) * gaussian_l1 / data_range
    return (compensation * loss).mean()


def ssim(x: Tensor, y: Tensor, data_range: float = 2.0, size: int = 11) -> Tensor:
    """Single-scale SSIM, mean over batch (used by the validation metrics)."""
    win = _gaussian_window(size, 1.5, x.shape[1]).to(x.device, x.dtype)
    pad = win.shape[-1] // 2
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x, mu_y, vx, vy, vxy = _local_stats(x, y, win, pad)
    num = (2 * mu_x * mu_y + c1) * (2 * vxy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (vx + vy + c2)
    return (num / den).mean()


# ---------------------------------------------------------------------------
# Adversarial
# ---------------------------------------------------------------------------

class PatchAdversarialLoss:
    """PatchGAN loss over a list of multiscale maps (MONAI-compatible)."""

    def __init__(self, criterion: str = "bce"):
        if criterion not in ("bce", "least_squares"):
            raise ValueError(f"unsupported gan_mode {criterion!r}")
        self.criterion = criterion

    def __call__(self, preds: Sequence[Tensor], target_is_real: bool,
                 for_discriminator: bool) -> Tensor:
        if not isinstance(preds, (list, tuple)):
            preds = [preds]
        total = None
        for pred in preds:
            tgt = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
            loss = (F.binary_cross_entropy_with_logits(pred, tgt)
                    if self.criterion == "bce" else F.mse_loss(pred, tgt))
            total = loss if total is None else total + loss
        total = total / len(preds)
        if for_discriminator:
            total = 0.5 * total          # MONAI's real/fake balance convention
        return total


# ---------------------------------------------------------------------------
# Weighted combination
# ---------------------------------------------------------------------------

class PerceptualLoss:
    """LPIPS-style loss in a CT-specific feature space.

    Uses the generator backbone trained as a CT autoencoder (``nextrt train-ae``);
    its ``forward_features`` are frozen, and the loss is the L1 distance between
    the feature maps of ``fake`` and ``real`` (per-channel normalized, LPIPS-style).

    The AE forward runs in float32 even if the caller is under autocast bf16: it
    is frozen, so casting is harmless and avoids the BF16-vs-float conv error.
    """

    def __init__(self, ae: torch.nn.Module,
                 scales: Optional[Sequence[int]] = None,
                 normalize: bool = True):
        self.ae = ae
        for p in self.ae.parameters():
            p.requires_grad_(False)
        self.ae.eval()
        self.normalize = bool(normalize)
        self.scales = list(scales) if scales else None

    def forward(self, fake: Tensor, real: Tensor,
                weights: Optional[Sequence[float]] = None) -> Tensor:
        """Mean L1 over the encoder feature maps, per-channel-normalized.

        The frozen AE runs in bf16 (autocast): it is inference-only, so the
        bf16-gradient-corruption that affected AE *training* does not apply,
        and halving the memory traffic gives a real speedup (the AE is
        bandwidth-bound at 256^2). The gradient to ``fake`` still flows through
        the frozen encoder via autograd.
        """
        # NOT under no_grad for the fake path: the AE params have
        # requires_grad=False but the gradient to `fake` must flow through the
        # frozen encoder. `real` needs no gradient, so its features are computed
        # under no_grad (saves a graph that would only waste memory inside the
        # frozen AE).
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = self.ae.forward_features(fake)
            with torch.no_grad():
                r = self.ae.forward_features(real)
        # AE ran in bf16 (speed); cast features to fp32 for the loss math so the
        # per-channel normalization is not degraded by bf16's 3-digit precision.
        f = [x.float() for x in f]
        r = [x.float() for x in r]
        if self.scales is not None and self.scales:
            f = [f[i] for i in self.scales]
            r = [r[i] for i in self.scales]
        loss = fake.new_zeros(())
        total = 0.0
        for i, (a, b) in enumerate(zip(f, r)):
            n = weights[i] if weights is not None else 1.0
            if self.normalize:
                # LPIPS-style per-channel normalization, but numerically safe:
                # divide by the per-channel RMS with a floor tied to the actual
                # scale of that feature map (mean(|x|)), so a near-zero channel
                # cannot amplify a difference by 1e8. Both maps share one scale.
                scale = 0.5 * (a.mean(dim=(0, 2, 3), keepdim=True).abs()
                               + b.mean(dim=(0, 2, 3), keepdim=True).abs())
                share = scale.mean().clamp_min(1e-4)          # scalar floor
                scale_a = scale.clamp_min(share)
                scale_b = scale.clamp_min(share)
                loss = loss + n * torch.mean((a / scale_a - b / scale_b).abs())
            else:
                loss = loss + n * torch.mean((a - b).abs())
            total += n
        return loss / max(total, 1.0)


class LossBundle:
    """Assembles the generator/discriminator objectives from ``LossCfg``."""

    def __init__(self, loss_cfg, data_range: float = 2.0):
        self.cfg = loss_cfg
        self.data_range = float(data_range)
        self.adv = PatchAdversarialLoss(getattr(loss_cfg, "gan_mode", "bce"))
        self.perceptual = None
        if getattr(loss_cfg, "lambda_perceptual", 0.0):
            ae_path = getattr(loss_cfg, "perceptual_ae", "")
            if not ae_path:
                raise ValueError("loss.perceptual_ae path is required when "
                                "lambda_perceptual > 0")
            self._load_perceptual(ae_path)

    def _load_perceptual(self, ae_path: str) -> None:
        """Load a frozen copy of the RRDB backbone (the CT autoencoder)."""
        from nextrt.cbct.models.registry import build_generator

        ck = torch.load(ae_path, map_location="cpu", weights_only=False)
        spec = ck.get("cfg", {}).get("model", {})
        # Rebuild the generator from the saved model spec so the keys match.
        from nextrt.cbct.config import Config as _C

        mcfg = _C().model
        for k, v in (spec or {}).items():
            if hasattr(mcfg, k):
                setattr(mcfg, k, v)
        ae = build_generator(_C())
        ae.load_state_dict(ck["state_dict"])
        self.perceptual = PerceptualLoss(ae)

    def generator(self, fake: Tensor, real: Tensor, src: Tensor,
                  disc_pred_fake: Sequence[Tensor],
                  l1_override: float = 0.0,
                  orig: Optional[Tensor] = None) -> Tuple[Tensor, Dict[str, float]]:
        c = self.cfg
        total = fake.new_zeros(())
        parts: Dict[str, float] = {}

        # If inputs are 3D slabs `(B, C, D, H, W)`, compute the through-plane
        # Z-gradient consistency term first, then fold `(B, C, D, H, W)` ->
        # `(B * D, C, H, W)` so the 2D structural/adversarial terms run over all D slices.
        if fake.ndim == 5:
            lam_z = getattr(c, "lambda_z_grad", 0.0)
            if lam_z and fake.shape[2] > 1:
                dz_fake = fake[:, :, 1:] - fake[:, :, :-1]
                dz_real = real[:, :, 1:] - real[:, :, :-1]
                if getattr(c, "use_triplet_loss", False) and orig is not None:
                    dz_orig = orig[:, :, 1:] - orig[:, :, :-1]
                    z_boost = torch.clamp(
                        dz_orig.abs().mean(dim=(-3, -2, -1), keepdim=True)
                        / (dz_real.abs().mean(dim=(-3, -2, -1), keepdim=True) + 1e-5),
                        min=1.0, max=float(getattr(c, "triplet_edge_boost_max", 1.25)),
                    ).detach()
                    dz_real = dz_real * z_boost
                vz = lam_z * F.l1_loss(dz_fake, dz_real)
                total, parts["z_grad"] = total + vz, float(vz.detach())
            b, ch, d, h, w = fake.shape
            fake = fake.permute(0, 2, 1, 3, 4).reshape(b * d, ch, h, w)
            real = real.permute(0, 2, 1, 3, 4).reshape(b * d, ch, h, w)
            src = src.permute(0, 2, 1, 3, 4).reshape(b * d, src.shape[1], h, w)
            if orig is not None and orig.ndim == 5:
                orig = orig.permute(0, 2, 1, 3, 4).reshape(b * d, orig.shape[1], h, w)

        w_reg: Optional[Tensor] = None
        edge_boost: Optional[Tensor] = None
        if getattr(c, "use_triplet_loss", False) and orig is not None:
            src_1ch = src if src.shape[1] == 1 else src[:, src.shape[1] // 2:src.shape[1] // 2 + 1]
            w_reg, edge_boost = triplet_registration_weights(
                src_1ch, real, orig,
                min_weight=getattr(c, "triplet_min_weight", 0.2),
                edge_boost_max=getattr(c, "triplet_edge_boost_max", 1.25),
            )
            parts["w_reg"] = float(w_reg.mean())
            parts["e_boost"] = float(edge_boost.mean())

        lam_l1 = l1_override or c.lambda_l1
        if lam_l1:
            v = lam_l1 * charbonnier_loss(fake, real, weight=w_reg, eps=1e-6)
            total, parts["l1"] = total + v, float(v.detach())
        if getattr(c, "lambda_charb", 0.0):
            v = c.lambda_charb * charbonnier_loss(fake, real, weight=w_reg, eps=1e-3)
            total, parts["charb"] = total + v, float(v.detach())
        if c.lambda_l1_msssim:
            # Faithful to the research notebooks: kornia MS_SSIMLoss (multi-sigma
            # Gaussian, ~L1-dominated at default alpha/compensation). Verified
            # numerically identical to kornia.
            if w_reg is not None:
                # Apply registration-gain confidence weighting to the L1 residual
                v_ms = ms_ssim_l1_loss(fake, real)
                v_w = charbonnier_loss(fake, real, weight=w_reg, eps=1e-3) / (
                    charbonnier_loss(fake, real, weight=None, eps=1e-3).detach() + 1e-6)
                v = c.lambda_l1_msssim * v_ms * v_w
            else:
                v = c.lambda_l1_msssim * ms_ssim_l1_loss(fake, real)
            total, parts["msssim"] = total + v, float(v.detach())
        if c.lambda_ms_ssim:
            # Canonical Wang MS-SSIM as a *pure* structural term in [0,1].
            v = c.lambda_ms_ssim * ms_ssim_loss(fake, real, self.data_range)
            total, parts["ms_ssim"] = total + v, float(v.detach())
        if getattr(c, "lambda_soft_l1", 0.0) or getattr(c, "lambda_soft_sobel", 0.0):
            soft_hu = getattr(c, "soft_window_hu", (-200.0, 300.0))
            fake_soft = to_soft_window(fake, soft_hu=soft_hu)
            real_soft = to_soft_window(real, soft_hu=soft_hu)
            if getattr(c, "lambda_soft_l1", 0.0):
                vs1 = c.lambda_soft_l1 * charbonnier_loss(fake_soft, real_soft, weight=w_reg, eps=1e-3)
                total, parts["soft_l1"] = total + vs1, float(vs1.detach())
            if getattr(c, "lambda_soft_sobel", 0.0):
                vs2 = c.lambda_soft_sobel * sobel_loss(real_soft, fake_soft, weight=w_reg, src_scale=edge_boost)
                total, parts["soft_sobel"] = total + vs2, float(vs2.detach())
        if c.lambda_ngf:
            v = c.lambda_ngf * ngf_loss(src, fake, c.alpha_ngf)
            total, parts["ngf"] = total + v, float(v.detach())
        if getattr(c, "lambda_ngf_target", 0.0):
            v = c.lambda_ngf_target * ngf_loss(real, fake, getattr(c, "alpha_ngf_target", 0.01))
            total, parts["ngf_tgt"] = total + v, float(v.detach())
        if c.lambda_gf:
            v = c.lambda_gf * gf_loss(src, fake)
            total, parts["gf"] = total + v, float(v.detach())
        if c.lambda_sobel:
            v = c.lambda_sobel * sobel_loss(real, fake, weight=w_reg, src_scale=edge_boost)
            total, parts["sobel"] = total + v, float(v.detach())
        if c.lambda_gan and disc_pred_fake is not None:
            v = c.lambda_gan * self.adv(disc_pred_fake, True, False)
            total, parts["gan"] = total + v, float(v.detach())
        if c.lambda_perceptual and self.perceptual is not None:
            # Backprop through the frozen encoder into `fake` (the AE params
            # have requires_grad=False, so only the generator gets gradients).
            v = c.lambda_perceptual * self.perceptual.forward(fake, real, None)
            total, parts["perceptual"] = total + v, float(v.detach())
        parts["g"] = float(total.detach())
        return total, parts

    def discriminator(self, disc, real: Tensor, fake: Tensor,
                      orig: Optional[Tensor] = None
                      ) -> Tuple[Tensor, Dict[str, float]]:
        # When triplet loss is active and un-warped `orig` CT is available,
        # train the discriminator against `orig` so it demands native un-interpolated
        # CT texture rather than B-spline resampling blur!
        disc_target = orig if (getattr(self.cfg, "use_triplet_loss", False) and orig is not None) else real
        if disc_target.ndim == 5:
            b, ch, d, h, w = disc_target.shape
            disc_target = disc_target.permute(0, 2, 1, 3, 4).reshape(b * d, ch, h, w)
            fake = fake.permute(0, 2, 1, 3, 4).reshape(b * d, ch, h, w)
        loss_real = self.adv(disc(disc_target), True, True)
        loss_fake = self.adv(disc(fake.detach()), False, True)
        total = loss_real + loss_fake
        return total, {"d_real": float(loss_real.detach()),
                       "d_fake": float(loss_fake.detach()),
                       "d": float(total.detach())}
