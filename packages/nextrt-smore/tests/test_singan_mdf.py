"""Unit tests for multi-slice SinGAN-MDF training, support volume alignment, and MDFLoss."""

import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from nextrt.smore.config import SinGANConfig
from nextrt.smore.losses.mdfloss import MDFLoss
from nextrt.smore.singan.models import WDiscriminator
from nextrt.smore.singan.slice_selector import collect_training_planes
from nextrt.smore.singan.trainer import load_discriminators, train_multislice_singan


class TestSinGANMDF(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def test_multislice_singan_with_support_volume_and_mdfloss(self):
        rng = np.random.default_rng(123)
        # Target volume oriented as (H, W, D) with 0.5 mm in-plane spacing
        target_vol_z = rng.random((48, 48, 10)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # External support volume with DIFFERENT in-plane spacing (1.0 mm)
            support_data = rng.random((32, 32, 12)).astype(np.float32) * 500.0
            support_aff = np.diag([1.0, 1.0, 1.0, 1.0])
            support_path = tmp / "support_hr.nii.gz"
            nib.save(nib.Nifti1Image(support_data, support_aff), str(support_path))

            sg_cfg = SinGANConfig(
                enabled=True,
                support_fpaths=[str(support_path)],
                include_target=True,
                n_slices=3,
                min_size=25,
                max_size=48,
                scale_factor=0.75,
                niter=4,  # fast smoke test
                batch_size=3,
                g_steps=1,
                d_steps=1,
            )

            planes = collect_training_planes(
                target_vol_z=target_vol_z,
                target_inplane_res=(0.5, 0.5),
                cfg=sg_cfg,
            )
            # 3 slices from target + 3 slices from support = 6 planes, strictly in [-1, 1]
            self.assertEqual(planes.shape, (6, 1, 48, 48))
            self.assertGreaterEqual(float(planes.min().item()), -1.0 - 1e-5)
            self.assertLessEqual(float(planes.max().item()), 1.0 + 1e-5)

            ckpt_path = tmp / "singan_mdf.pt"
            discs, _ = train_multislice_singan(
                planes, sg_cfg, device=self.device, save_path=ckpt_path, verbose=False
            )
            self.assertGreaterEqual(len(discs), 2)
            self.assertTrue(ckpt_path.exists())

            # Reload cleanly via portable checkpoint
            reloaded = load_discriminators(ckpt_path, device=self.device)
            self.assertEqual(len(reloaded), len(discs))

            # Verify MDFLoss gradients flow to prediction while Ds stay frozen
            mdf = MDFLoss(
                ckpt_path,
                device=self.device,
                reweight=True,
                reweight_center=0.5,
                reweight_sharpness=1.0,
                input_range="0_1",
            )
            for p in mdf.parameters():
                self.assertFalse(p.requires_grad)

            pred = torch.rand(2, 1, 32, 32, device=self.device, requires_grad=True)
            target = torch.rand(2, 1, 32, 32, device=self.device)
            loss_val = mdf(pred, target)
            self.assertGreater(float(loss_val.item()), 0.0)
            loss_val.backward()
            self.assertIsNotNone(pred.grad)
            self.assertTrue(torch.isfinite(pred.grad).all())

            # Identical pred == target should give 0 MDF loss
            zero_loss = mdf(target, target)
            self.assertAlmostEqual(float(zero_loss.item()), 0.0, places=6)

            # Verify legacy pickled list-of-WDiscriminator Ds.pth compatibility
            legacy_path = tmp / "legacy_Ds.pth"
            torch.save(list(discs), str(legacy_path))
            legacy_loaded = load_discriminators(legacy_path, device=self.device)
            self.assertEqual(len(legacy_loaded), len(discs))
            self.assertIsInstance(legacy_loaded[0], WDiscriminator)


if __name__ == "__main__":
    unittest.main()
