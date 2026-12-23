import dataclasses

import pytest
import torch

from nextrt.cbct.config import LossCfg
from nextrt.cbct.losses import (LossBundle, PatchAdversarialLoss, gf_loss, ms_ssim,
                           ms_ssim_loss, ngf_loss, sobel_loss, spatial_gradient, ssim)


def test_spatial_gradient_of_constant_is_zero():
    x = torch.full((1, 1, 8, 8), 0.7)
    dx, dy = spatial_gradient(x)
    assert torch.allclose(dx, torch.zeros_like(dx), atol=1e-6)
    assert torch.allclose(dy, torch.zeros_like(dy), atol=1e-6)


def test_spatial_gradient_is_a_central_difference_with_replicate_borders():
    # A ramp along W: interior slope is exactly 1, replicated borders halve it.
    x = torch.arange(8, dtype=torch.float32).repeat(8, 1)[None, None]
    dx, dy = spatial_gradient(x)
    assert dx.shape == x.shape and dy.shape == x.shape
    assert torch.allclose(dx[..., 1:-1], torch.ones(8, 6), atol=1e-6)
    assert torch.allclose(dx[..., 0], torch.full((8,), 0.5), atol=1e-6)
    assert torch.allclose(dx[..., -1], torch.full((8,), 0.5), atol=1e-6)
    assert torch.allclose(dy, torch.zeros_like(dy), atol=1e-6)


def test_sobel_vanishes_for_identical_images():
    x = torch.randn(2, 1, 32, 32)
    assert float(sobel_loss(x, x.clone())) < 1e-6


def test_ngf_is_polarity_invariant_with_a_half_floor():
    """NGF = mean(1 - 1/2*cos^2) with cos built from alpha-floored gradients.

    Three consequences worth pinning down:
      * it is **polarity invariant** (a sign-flipped prediction is not penalised);
      * its theoretical minimum is **0.5**, not 0, so with lambda_ngf=100 a
        perfect model still reports ~50 - the printed value is not zero-based;
      * the alpha noise floor biases it *above* 0.5 wherever gradients are
        weak, so low-contrast regions contribute less signal.
    """
    strong = 20.0 * torch.randn(2, 1, 32, 32)
    assert float(ngf_loss(strong, strong.clone(), 0.25)) == pytest.approx(0.5, abs=5e-3)
    assert float(ngf_loss(strong, -strong, 0.25)) == pytest.approx(
        float(ngf_loss(strong, strong, 0.25)), abs=1e-6)
    weak = torch.randn(1, 1, 16, 16)
    assert float(ngf_loss(weak, weak.clone(), 0.25)) > 0.5
    for _ in range(4):
        a, b = torch.randn(1, 1, 16, 16), torch.randn(1, 1, 16, 16)
        assert float(ngf_loss(a, b, 0.25)) >= 0.5 - 1e-6


def test_gf_is_minimal_at_self_similarity():
    x = torch.rand(1, 1, 24, 24) * 2 - 1
    assert float(gf_loss(x, x.clone())) <= float(gf_loss(x, x.flip(-1)))


def test_ngf_penalizes_shifted_edges():
    x = torch.zeros(1, 1, 32, 32)
    x[..., :, 16] = 1.0
    y = torch.zeros_like(x)
    y[..., :, 20] = 1.0
    assert float(ngf_loss(x, y, 0.25)) > float(ngf_loss(x, x, 0.25))


def test_ngf_alpha_floor_is_the_noise_level():
    """With alpha large, normalized gradients collapse -> loss -> 1."""
    x = torch.randn(1, 1, 16, 16)
    assert float(ngf_loss(x, torch.randn_like(x), alpha=50.0)) == pytest.approx(1.0, abs=1e-3)


def test_ms_ssim_is_one_for_identical():
    x = torch.rand(1, 1, 64, 64) * 2 - 1
    assert float(ms_ssim(x, x.clone(), data_range=2.0)) == pytest.approx(1.0, abs=1e-3)
    assert float(ms_ssim_loss(x, x.clone())) < 1e-3


def test_ms_ssim_drops_with_noise():
    x = torch.rand(1, 1, 64, 64) * 2 - 1
    assert float(ms_ssim(x, x + 0.3 * torch.randn_like(x))) < float(ms_ssim(x, x.clone()))


def test_ssim_single_scale_range():
    x = torch.rand(2, 1, 48, 48) * 2 - 1
    assert float(ssim(x, x.clone())) == pytest.approx(1.0, abs=1e-4)


def test_adversarial_averages_over_scales_and_halves_for_discriminator():
    adv = PatchAdversarialLoss("bce")
    preds = [torch.randn(1, 1, 8, 8) for _ in range(3)]
    g = adv(preds, True, for_discriminator=False)
    d = adv(preds, True, for_discriminator=True)
    assert float(d) == pytest.approx(0.5 * float(g), rel=1e-5)


def test_loss_bundle_warmup_drops_gan_and_ngf():
    cfg = dataclasses.replace(
        LossCfg(), lambda_ngf=0.0, lambda_gan=0.0, lambda_l1=100.0,
        lambda_l1_msssim=0.0)
    bundle = LossBundle(cfg)
    fake = torch.randn(1, 1, 32, 32, requires_grad=True)
    total, parts = bundle.generator(fake, torch.randn(1, 1, 32, 32),
                                    torch.randn(1, 1, 32, 32), None, l1_override=100.0)
    assert set(parts) - {"total", "g"} == {"l1"}
    total.backward()
    assert fake.grad is not None


def test_discriminator_detaches_the_fake_branch():
    class FakeDisc(torch.nn.Module):
        def forward(self, x):
            return [x.mean() * 0 + torch.tanh(x).mean().expand(1, 1, 1, 1) * 1.0]

    fake = torch.randn(1, 1, 8, 8, requires_grad=True)
    _, parts = LossBundle(LossCfg()).discriminator(FakeDisc(), torch.randn(1, 1, 8, 8), fake)
    assert "d" in parts and fake.grad is None
