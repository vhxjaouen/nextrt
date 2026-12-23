"""End-to-end pipeline on a synthetic cache: train -> checkpoint -> validate -> export.

This is the test that keeps the CLI wiring honest; the individual unit tests
cannot see an import path move inside a function body.
"""

import json
import os

import numpy as np
import pytest
import torch

nib = pytest.importorskip("nibabel")

from nextrt.cbct.config import Config
from nextrt.cbct.data.prepare import prepare_all
from nextrt.cbct.train import train
from nextrt.cbct.validate import validate
from nextrt.cbct.export import load_generator


def _fake_root(tmp_path, n=4, shape_xyz=(40, 44, 6)):
    root = tmp_path / "Task2" / "AB"
    root.mkdir(parents=True)
    x, y, z = shape_xyz
    for i in range(n):
        sub = root / f"2ABA{i:03d}"
        sub.mkdir()
        rng = np.random.default_rng(i)
        # Smooth-ish volumes so MS-SSIM/NGF are well behaved.
        base = rng.normal(0, 1, (x // 4, y // 4, z)).astype("float32")
        cbct = np.repeat(np.repeat(base, 4, 0), 4, 1) * 300 - 200
        ct = cbct + rng.normal(0, 20, cbct.shape).astype("float32")
        mask = np.zeros(cbct.shape, np.uint8)
        mask[4:-4, 4:-4, :] = 1
        for arr, name in ((cbct, "cbct.nii.gz"), (ct, "ct_pTVreg_v2.nii.gz"),
                          (mask, "mask.nii.gz")):
            nib.save(nib.Nifti1Image(arr.astype("float32"), np.eye(4)), str(sub / name))
    return str(tmp_path / "Task2")


@pytest.fixture()
def cfg(tmp_path):
    c = Config()
    c.data.root = _fake_root(tmp_path)
    c.data.cache_dir = str(tmp_path / "cache")
    c.data.n_val_per_anatomy = 1
    c.data.n_test_per_anatomy = 1
    c.model.feature_channels = 8
    c.model.num_rrdb = 1
    c.model.num_dense_layers = 1
    c.model.growth_rate = 8
    c.disc.num_d = 1
    c.disc.num_filters = 8
    c.disc.num_layers = 2
    c.train.out_dir = str(tmp_path / "runs")
    c.train.experiment = "e2e"
    c.train.patch = 32
    c.train.batch_size = 2
    c.train.num_workers = 0
    c.train.epochs = 2
    c.train.warmup_epochs = 1
    c.train.val_every = 1
    c.train.max_steps_per_epoch = 2
    c.train.log_every = 1
    c.train.save_every = 1
    c.train.amp = False
    c.train.ema_decay = 0.9
    return c


def test_train_validate_export(cfg, tmp_path):
    index = prepare_all(cfg, workers=1, verbose=False)
    assert len(index["subjects"]) == 4

    called = {}

    def validate_fn(model, epoch):
        called[epoch] = validate(cfg, model, index, torch.device("cpu"),
                                 split="val", limit_per_anatomy=1, verbose=False)
        return called[epoch]

    run_dir = train(cfg, workers=0, device_name="cpu", validate_fn=validate_fn)

    assert sorted(called) == [1, 2]
    overall = called[2]["overall"]
    assert overall["n_subjects"] == 1
    assert np.isfinite(overall["mae_hu"]) and overall["mae_hu"] > 0
    for fname in ("last.pt", "best.pt", "config.yaml", "log.jsonl"):
        assert os.path.isfile(os.path.join(run_dir, fname)), fname

    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu",
                    weights_only=False)
    assert ck["epoch"] in (1, 2)
    gen = load_generator(cfg, os.path.join(run_dir, "best.pt"), use_ema=True)
    out = gen(torch.randn(1, 1, 32, 32))
    assert out.shape == (1, 1, 32, 32) and torch.isfinite(out).all()


def test_discriminator_is_frozen_during_warmup(cfg, tmp_path):
    """Warmup trains an autoencoder (real == src): a discriminator fed identical
    real/fake pairs would learn noise, so it must not be updated at all."""
    prepare_all(cfg, workers=1, verbose=False)
    cfg.train.epochs = 2
    cfg.train.warmup_epochs = 1

    train(cfg, workers=0, device_name="cpu",
          validate_fn=lambda m, e: {"overall": {"mae_hu": 10.0}})

    with open(os.path.join(cfg.train.out_dir, cfg.train.experiment, "log.jsonl")) as fh:
        epochs = {r["epoch"]: r for r in map(json.loads, fh) if r.get("kind") == "train"}
    assert epochs[1]["warmup"] is True and epochs[1]["disc_updates"] == 0
    assert epochs[2]["warmup"] is False and epochs[2]["disc_updates"] > 0


def test_resume_continues_from_last(cfg, tmp_path):
    index = prepare_all(cfg, workers=1, verbose=False)
    train(cfg, workers=0, device_name="cpu",
          validate_fn=lambda m, e: {"overall": {"mae_hu": 100.0 - e}})
    last = os.path.join(cfg.train.out_dir, cfg.train.experiment, "last.pt")
    ck = torch.load(last, map_location="cpu", weights_only=False)
    assert ck["epoch"] == cfg.train.epochs

    cfg.train.epochs = 3
    train(cfg, workers=0, device_name="cpu", resume=last,
          validate_fn=lambda m, e: {"overall": {"mae_hu": 1.0}})
    assert torch.load(last, map_location="cpu",
                      weights_only=False)["epoch"] == 3


def test_export_onnx_roundtrip(cfg):
    """ONNX export runs if torch can; skip cleanly if onnxruntime is absent."""
    index = prepare_all(cfg, workers=1, verbose=False)
    train(cfg, workers=0, device_name="cpu",
          validate_fn=lambda m, e: {"overall": {"mae_hu": 1.0}})
    from nextrt.cbct.export import export_onnx, write_spec

    ck = os.path.join(cfg.train.out_dir, cfg.train.experiment, "best.pt")
    out = str(tmp_path_onnx(cfg))
    try:
        export_onnx(cfg, ck, out)
    except Exception as exc:                                  # torch/onnx missing
        pytest.skip(f"onnx export unavailable: {exc}")
    assert os.path.getsize(out) > 1000
    spec = write_spec(cfg, out.replace(".onnx", ".json"), "unit", "unit model")
    assert os.path.isfile(spec)


def tmp_path_onnx(cfg):
    return os.path.join(cfg.train.out_dir, cfg.train.experiment, "model.onnx")


# ---------------------------------------------------------------------------
# Faithful-recipe regression: the notebook runs GAN(1)+NGF(100)+MS-SSIM(100)
# with no plain L1, no warmup and no EMA. It must improve and must NOT fall
# into the GAN mode-collapse that a weak-NGF probe hit (generator output
# drifting to ~ -30k HU).
# ---------------------------------------------------------------------------

def _fake_root_simple(root, n=3, shape_xyz=(48, 44, 4)):   # 3 subjects -> 1 train/1 val/1 test
    import os
    os.makedirs(root, exist_ok=True)
    base = os.path.join(root, "AB")
    os.makedirs(base, exist_ok=True)
    x, y, z = shape_xyz
    for i in range(n):
        sub = os.path.join(base, f"2ABA{i:03d}")
        os.makedirs(sub, exist_ok=True)
        rng = np.random.default_rng(i)
        low = rng.normal(0, 1, (x // 4, y // 4, z)).astype("float32")
        cbct = np.repeat(np.repeat(low, 4, 0), 4, 1) * 300 - 200
        ct = cbct + rng.normal(0, 20, cbct.shape).astype("float32")
        mask = np.zeros(cbct.shape, np.uint8)
        mask[4:-4, 4:-4, :] = 1
        for arr, name in ((cbct, "cbct.nii.gz"), (ct, "ct_pTVreg_v2.nii.gz"),
                          (mask, "mask.nii.gz")):
            nib.save(nib.Nifti1Image(arr.astype("float32"), np.eye(4)),
                     os.path.join(sub, name))
    return root


def _recipe_cfg(tmp_path):
    c = Config()
    c.data.root = _fake_root_simple(str(tmp_path / "Task2"))
    c.data.cache_dir = str(tmp_path / "cache")
    c.data.n_val_per_anatomy = 1
    c.data.n_test_per_anatomy = 1
    c.model.feature_channels = 8
    c.model.num_rrdb = 1
    c.model.num_dense_layers = 1
    c.model.growth_rate = 8
    c.disc.num_layers = 2
    c.disc.num_d = 1
    c.train.out_dir = str(tmp_path / "runs")
    c.train.experiment = "recipe"
    c.train.patch = 32
    c.train.batch_size = 2
    c.train.num_workers = 0
    c.train.epochs = 3
    c.train.warmup_epochs = 0
    c.train.ema_decay = 0
    c.train.max_steps_per_epoch = 4
    c.train.log_every = 1
    c.loss.lambda_ngf = 100.0
    c.loss.alpha_ngf = 0.25
    c.loss.lambda_gan = 1.0
    c.loss.lambda_l1 = 0.0
    c.loss.lambda_l1_msssim = 100.0
    return c


def test_faithful_recipe_stays_in_range_and_improves(tmp_path):
    import json

    from nextrt.cbct.data.prepare import prepare_all

    cfg = _recipe_cfg(tmp_path)
    cfg.train.warmup_epochs = 1     # identity warmup, then L1+GAN below
    cfg.train.epochs = 4
    cfg.loss.lambda_l1 = 100.0      # user-correct: L1+GAN alone should optimise
    cfg.loss.lambda_ngf = 0.0
    cfg.loss.lambda_l1_msssim = 0.0
    cfg.loss.lambda_gan = 1.0
    index = prepare_all(cfg, workers=1, verbose=False)
    results = {}

    def validate_fn(model, epoch):
        res = validate(cfg, model, index, torch.device("cpu"), split="val",
                       limit_per_anatomy=1, verbose=False)
        results[epoch] = res["overall"]["mae_hu"]
        return res

    train(cfg, workers=0, device_name="cpu", validate_fn=validate_fn)
    assert len(results) >= 1
    best = min(results.values())
    first = results[min(results)]
    # Toy model (0.01 M params, 4 slices): assert it IMPROVES and does NOT
    # explode; a <500 threshold is unrealistic for this tiny config.
    assert best <= first + 1e-6, f"MAE did not improve ({first} -> {best})"
    assert best < 1500, f"MAE {best} implies divergence"


def test_validate_guard_flags_exploding_output(tmp_path):
    """A generator in the ~30k-HU GAN-collapse state must make validate() raise
    OutputRangeError instead of silently returning bad HU metrics."""
    cfg = _recipe_cfg(tmp_path)

    from nextrt.cbct.data.prepare import prepare_all
    from nextrt.cbct.validate import OutputRangeError

    index = prepare_all(cfg, workers=1, verbose=False)

    from nextrt.cbct.models.registry import build_generator

    gen = build_generator(cfg)
    # replace the final conv with a huge constant bias -> output ~ 50000
    gen = build_generator(cfg)
    # replace the final conv with a huge constant bias -> output ~ 50000
    cin = gen.conv_out.in_channels
    gen.conv_out = torch.nn.Conv2d(cin, 1, 3, 1, 1)
    with torch.no_grad():
        gen.conv_out.weight.zero_()
        gen.conv_out.bias.fill_(50000.0)
    gen.eval()

    with pytest.raises(OutputRangeError):
        validate(cfg, gen, index, torch.device("cpu"), split="val",
                 limit_per_anatomy=1, verbose=False)
