import pytest
import torch

from nextrt.cbct.config import ModelCfg
from nextrt.cbct.models.registry import RRDBGenerator2D, build_discriminator, build_generator


def test_rrdb2d_preserves_shape():
    g = RRDBGenerator2D(1, 1, num_rrdb=2, num_dense_layers=2, growth_rate=16,
                        feature_channels=32)
    out = g(torch.randn(2, 1, 96, 96))
    assert out.shape == (2, 1, 96, 96)
    assert torch.isfinite(out).all()


def test_rrdb2d_is_fully_convolutional():
    """Serving feeds whole axial slices, not just the training patch."""
    g = RRDBGenerator2D(1, 1, num_rrdb=1, num_dense_layers=2, growth_rate=16,
                        feature_channels=16)
    assert g(torch.randn(1, 1, 309, 311)).shape == (1, 1, 309, 311)


def test_global_residual_is_present():
    """conv_out(conv_in(x) + trunk(x)): zeroing the trunk must not zero output."""
    g = RRDBGenerator2D(1, 1, num_rrdb=1, num_dense_layers=1, growth_rate=8,
                        feature_channels=8)
    for p in g.rrdb_trunk.parameters():
        p.detach().zero_()
    for p in g.conv_trunk.parameters():
        p.detach().zero_()
    x = torch.randn(1, 1, 32, 32)
    assert g(x).abs().sum() > 0


def test_gradient_reaches_generator():
    g = RRDBGenerator2D(1, 1, num_rrdb=1, num_dense_layers=1, growth_rate=8,
                        feature_channels=8)
    g(torch.randn(1, 1, 32, 32)).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in g.rrdb_trunk.parameters())


class _Cfg:
    model = ModelCfg(name="rrdb2d", feature_channels=8, num_rrdb=1,
                     num_dense_layers=1, growth_rate=8)


def test_registry_builds_multiscale_discriminator():
    class C(_Cfg):
        class disc:
            num_d, num_filters, num_layers = 2, 8, 3

    d = build_discriminator(C())
    outs = d(torch.randn(1, 1, 64, 64))
    assert isinstance(outs, list) and len(outs) == 2
    assert outs[0].shape[-1] > outs[1].shape[-1]      # coarser at each scale


def test_checkpoint_keys_round_trip():
    g = build_generator(_Cfg())
    assert g.load_state_dict(g.state_dict(), strict=True) is not None
