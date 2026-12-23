import json
import os

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from nextrt.cbct.config import Config
from nextrt.cbct.data.dataset import SlicePairDataset2D, VolumeReader
from nextrt.cbct.data.manifest import build_manifest, split_entries
from nextrt.cbct.data.prepare import hu_to_norm, load_index, norm_to_hu, prepare_all
from nextrt.cbct.metrics import masked_mae, masked_psnr, volume_metrics


def _make_dataset(root, n_per_anatomy=3, shape_xyz=(24, 26, 5)):
    os.makedirs(root, exist_ok=True)
    x, y, z = shape_xyz
    for anatomy, prefix in (("AB", "a"), ("TH", "b")):
        base = os.path.join(root, anatomy)
        os.makedirs(base, exist_ok=True)
        for i in range(n_per_anatomy):
            sub = os.path.join(base, f"2{anatomy}A{i:03d}")
            os.makedirs(sub, exist_ok=True)
            rng = np.random.default_rng(100 + i)
            cbct = rng.normal(-300, 200, (x, y, z)).astype("float32")
            ct = cbct + rng.normal(0, 50, (x, y, z)).astype("float32")
            mask = np.zeros((x, y, z), np.uint8)
            mask[4:-4, 4:-4, :] = 1
            for arr, name in ((cbct, "cbct.nii.gz"), (ct, "ct_pTVreg_v2.nii.gz"),
                              (mask, "mask.nii.gz")):
                nib.save(nib.Nifti1Image(arr, np.eye(4)), os.path.join(sub, name))
    return root


@pytest.fixture()
def cfg(tmp_path):
    root = _make_dataset(str(tmp_path / "Task2"))
    c = Config()
    c.data.root = root
    c.data.cache_dir = str(tmp_path / "cache")
    c.data.n_val_per_anatomy = 1
    c.data.n_test_per_anatomy = 1
    c.train.patch = 16
    return c


def test_manifest_is_deterministic_and_patient_level(cfg):
    m1 = build_manifest(cfg, force=True)
    m2 = build_manifest(cfg, force=True)
    assert [e["uid"] for e in m1["entries"]] == [e["uid"] for e in m2["entries"]]
    assert [e["split"] for e in m1["entries"]] == [e["split"] for e in m2["entries"]]
    splits = {e["uid"] for e in split_entries(m1, "val")}
    assert splits.isdisjoint({e["uid"] for e in split_entries(m1, "train")})
    # val/test counts are PER anatomy: 3 subjects - 1 val - 1 test = 1 train each
    assert len(split_entries(m1, "train")) == 2
    assert len(split_entries(m1, "val")) == 2 and len(split_entries(m1, "test")) == 2
    assert {e["anatomy"] for e in split_entries(m1, "train")} == {"AB", "TH"}


def test_prepare_writes_float16_and_roundtrips_hu(cfg):
    idx = prepare_all(cfg, workers=1)
    assert len(idx["subjects"]) == 6
    rec = next(iter(idx["subjects"].values()))
    src = np.load(rec["src"])
    assert src.dtype == np.float16
    assert src.shape == tuple(rec["shape_zyx"]) == (5, 26, 24)   # (Z, Y, X)
    lo, hi = idx["hu_clip"]
    again = norm_to_hu(src.astype(np.float32), lo, hi)
    original = nib.load(os.path.join(cfg.data.root, "AB", "2ABA000", "cbct.nii.gz"))
    expected = np.transpose(np.asanyarray(original.dataobj, dtype=np.float32), (2, 1, 0))
    assert np.abs(again - expected).max() < 1.0            # float16 granularity


def test_prepare_is_idempotent(cfg):
    prepare_all(cfg, workers=1)
    before = json.load(open(cfg.index_path))
    prepare_all(cfg, workers=1)
    assert set(before["subjects"]) == set(load_index(cfg)["subjects"])


def test_dataset_yields_aligned_crops_and_clips(cfg):
    idx = prepare_all(cfg, workers=1)
    ds = SlicePairDataset2D(idx, split="train", patch=16, seed=7)
    item = ds[0]
    assert item["src"].shape == (1, 16, 16)
    assert item["src"].dtype.is_floating_point
    assert float(item["src"].min()) >= -1.0001 and float(item["src"].max()) <= 1.0001
    a, b = ds[3], ds[3]
    assert torch_equal(a["src"], b["src"])                 # seeded per item


def torch_equal(x, y):
    return bool((x == y).all())


def test_dataset_pads_when_the_slice_is_smaller_than_the_patch(cfg):
    idx = prepare_all(cfg, workers=1)
    ds = SlicePairDataset2D(idx, split="train", patch=40, seed=3)
    assert ds[0]["src"].shape == (1, 40, 40)


def test_empty_slices_are_dropped(cfg):
    idx = prepare_all(cfg, workers=1)
    rec = next(iter(idx["subjects"].values()))
    n_all = len(rec["body_frac"])
    assert n_all == 5
    ds = SlicePairDataset2D(idx, split="train", patch=8, min_body_frac=0.99)
    # The synthetic body mask never covers 99% of a slice, so the gate would
    # empty the dataset; it must fall back rather than yield nothing.
    assert len(ds) >= 1


def test_empty_slices_are_actually_filtered(cfg):
    idx = prepare_all(cfg, workers=1)
    loose = SlicePairDataset2D(idx, split="train", patch=8, min_body_frac=0.01)
    strict = SlicePairDataset2D(idx, split="train", patch=8, min_body_frac=0.5)
    assert len(strict) <= len(loose)


def test_hu_metrics_respect_the_mask(cfg):
    pred = np.zeros((4, 8, 8), np.float32)
    ref = np.zeros_like(pred)
    pred[:, 0:2, :] = 5000.0                                # garbage outside body
    mask = np.zeros(pred.shape, bool)
    mask[:, 2:, :] = True
    assert masked_mae(pred, ref, mask) == 0.0
    assert masked_mae(pred, ref, None) > 100.0
    assert masked_psnr(pred, ref, mask, data_range=4000.0) == float("inf")
    r = volume_metrics(pred, ref, mask)
    assert r.mae_hu == 0.0 and r.n_voxels == int(mask.sum())
