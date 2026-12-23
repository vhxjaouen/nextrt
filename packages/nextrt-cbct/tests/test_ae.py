"""CT-domain autoencoder (RRDB backbone) + perceptual loss tests."""

import torch

from nextrt.cbct.losses import PerceptualLoss
from nextrt.cbct.models.registry import build_generator
from nextrt.cbct.models.rrdb2d import RRDBGenerator2D


def test_ae_shapes_and_features():
    ae = RRDBGenerator2D(1, 1, num_rrdb=2, num_dense_layers=1, growth_rate=8,
                         feature_channels=8)
    x = torch.randn(1, 1, 64, 64)
    rec = ae(x)
    assert rec.shape == x.shape
    feats = ae.forward_features(x)
    # [conv_in, last trunk block, conv_trunk] at full resolution
    assert len(feats) == 3
    for f in feats:
        assert f.shape[-1] == 64 and f.shape[1] == 8


def test_ae_backprop_flows():
    ae = RRDBGenerator2D(1, 1, num_rrdb=1, num_dense_layers=1, growth_rate=8,
                         feature_channels=8)
    x = torch.randn(1, 1, 32, 32, requires_grad=True)
    loss = (ae(x) - x.detach()).abs().mean()
    loss.backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_perceptual_loss_propagates_gradient_to_fake_but_not_ae():
    ae = build_generator(_tiny_cfg())
    for p in ae.parameters():
        p.requires_grad = True
    pcer = PerceptualLoss(ae)          # freezes ae internally
    assert all(not p.requires_grad for p in ae.parameters())

    fake = torch.randn(1, 1, 32, 32, requires_grad=True)
    real = torch.randn(1, 1, 32, 32)
    loss = pcer.forward(fake, real)
    loss.backward()
    assert fake.grad is not None and fake.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.abs().sum() == 0
               for p in ae.parameters())


def test_perceptual_loss_is_zero_for_identical_inputs():
    pcer = PerceptualLoss(build_generator(_tiny_cfg()))
    x = torch.randn(1, 1, 32, 32)
    assert float(pcer.forward(x, x.clone())) < 1e-6


def test_perceptual_loss_grows_with_distortion():
    pcer = PerceptualLoss(build_generator(_tiny_cfg()))
    x = torch.randn(1, 1, 32, 32)
    noisy = x + 0.1 * torch.randn_like(x)
    assert float(pcer.forward(noisy, x)) > float(pcer.forward(x, x.clone()))


def test_perceptual_loss_is_bounded_even_for_near_zero_features():
    """The old per-channel normalization (denom clamp 1e-8) blew up to ~1e6 for
    near-zero channels; the loss must stay O(1)-ish for any finite inputs."""
    import torch as _t
    _t.manual_seed(3)
    pcer = PerceptualLoss(build_generator(_tiny_cfg()))
    # a batch of very flat (near-constant) inputs -> most feature channels ~0
    x = _t.zeros(2, 1, 64, 64) + 0.01 * _t.randn(2, 1, 64, 64)
    y = _t.zeros(2, 1, 64, 64) + 0.02 * _t.randn(2, 1, 64, 64)
    v = float(pcer.forward(x, y))
    assert abs(v) < 1e3, f"perceptual loss exploded to {v}"
    # and two random inputs with mixed channel scales
    v2 = float(pcer.forward(_t.randn(2, 1, 64, 64) * 3,
                            _t.randn(2, 1, 64, 64) * 3))
    assert abs(v2) < 1e3, f"perceptual loss exploded to {v2}"


def _tiny_cfg():
    from nextrt.cbct.config import Config

    c = Config()
    c.model.feature_channels = 8
    c.model.num_rrdb = 2
    c.model.num_dense_layers = 1
    c.model.growth_rate = 8
    return c