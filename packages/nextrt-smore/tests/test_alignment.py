"""Unit tests for physical alignment, affine origin updates, resampling, PSF, and FBA."""

import unittest

import numpy as np
import torch

from nextrt.smore.engine.fba import fba
from nextrt.smore.physics.blur import (
    calc_extended_patch_size,
    fwhm_mm_to_voxels,
    fwhm_needed,
    parse_blur_kernel,
)
from nextrt.smore.physics.io import inv_normalize, lr_axis_to_z, normalize, update_affine, z_axis_to_lr_axis
from nextrt.smore.physics.resample import (
    alias_array,
    alias_tensor,
    calc_dims_to_crop,
    calc_dims_to_pad,
    ideal_size,
    projected_size,
    resize_numpy,
    resize_torch,
)


class TestAlignmentAndPhysics(unittest.TestCase):
    def test_update_affine_preserves_physical_fov_center(self):
        # Oblique rotated affine with anisotropic spacing (0.5, 0.5, 3.0 mm)
        theta = np.deg2rad(25.0)
        R = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0.0],
                [np.sin(theta), np.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        zooms = np.array([0.5, 0.5, 3.0])
        origin = np.array([-40.0, 15.0, -22.5])
        affine = np.eye(4)
        affine[:3, :3] = R @ np.diag(zooms)
        affine[:3, 3] = origin

        old_shape = (32, 32, 10)
        k = 6.0  # 3.0 mm -> 0.5 mm isotropic
        scales = (1.0, 1.0, 1.0 / k)
        new_shape = (32, 32, int(round(10 * k)))

        new_affine = update_affine(affine, scales, old_shape=old_shape, new_shape=new_shape)

        # Physical center of old volume = index (N-1)/2
        old_center_idx = np.array([(s - 1) / 2.0 for s in old_shape] + [1.0])
        new_center_idx = np.array([(s - 1) / 2.0 for s in new_shape] + [1.0])
        old_center_mm = (affine @ old_center_idx)[:3]
        new_center_mm = (new_affine @ new_center_idx)[:3]

        np.testing.assert_allclose(old_center_mm, new_center_mm, atol=1e-10)

        # Also compare against reference resize.affine.update_affine if installed
        try:
            from resize.affine import update_affine as ref_update_affine

            ref_aff = ref_update_affine(affine, scales)
            np.testing.assert_allclose(new_affine, ref_aff, atol=1e-10)
        except ImportError:
            pass

    def test_resize_numpy_and_torch_same_fov_consistency(self):
        rng = np.random.default_rng(42)
        img = rng.random((32, 24)).astype(np.float32)

        for order in (0, 1, 3):
            out_np = resize_numpy(img, (2.5, 1.0), order=order)
            out_pt = resize_torch(
                torch.from_numpy(img)[None, None], (2.5, 1.0), order=order
            ).squeeze().numpy()
            self.assertEqual(out_np.shape, out_pt.shape)

        # Alias round-trip preserves exact shape
        aliased_np = alias_array(img, k=3.3, axis=0, down_order=3, up_order=3)
        self.assertEqual(aliased_np.shape, img.shape)
        aliased_pt = alias_tensor(torch.from_numpy(img)[None, None], k=3.3, axis=0)
        self.assertEqual(tuple(aliased_pt.shape[2:]), img.shape)

    def test_rational_pad_and_crop_exact_ideal_size(self):
        for scale in (2.0, 2.5, 3.3, 4.7, 5.2):
            for n_slices in (12, 17, 25, 48):
                p = calc_dims_to_pad(n_slices, scale)
                c = calc_dims_to_crop(p, scale)
                proj = projected_size(n_slices, p, scale)
                self.assertEqual(proj, ideal_size(n_slices, scale))
                self.assertGreaterEqual(c, 0)

    def test_blur_fwhm_units_and_extended_patch_crop(self):
        # 0.5 mm in-plane, 3.0 mm slice thickness -> FWHM in voxels must be ~5.916 voxels (NOT ~2.958!)
        fwhm_mm = fwhm_needed(0.5, 3.0)
        fwhm_vox = fwhm_mm_to_voxels(fwhm_mm, 0.5)
        self.assertAlmostEqual(fwhm_vox, np.sqrt(3.0**2 - 0.5**2) / 0.5, places=5)

        kernel = parse_blur_kernel("rf-pulse-slr", fwhm_vox)
        self.assertEqual(kernel.ndim, 4)
        self.assertAlmostEqual(float(kernel.sum().item()), 1.0, places=5)
        L = kernel.shape[2]
        self.assertGreater(L, 5)

        ext_hw, crops = calc_extended_patch_size(kernel, (48, 48))
        # Ensure we actually padded by >= L (catching the old smore v4 shape[0] bug!)
        self.assertGreaterEqual(ext_hw[0], 48 + L)
        dummy = torch.zeros(1, 1, ext_hw[0], ext_hw[1])
        cropped = dummy[:, :, crops[0], crops[1]]
        self.assertEqual(tuple(cropped.shape[2:]), (48, 48))

    def test_orientation_and_normalization_roundtrip(self):
        vol = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        for lr_axis in (0, 1, 2):
            v_z = lr_axis_to_z(vol, lr_axis)
            v_back = z_axis_to_lr_axis(v_z, lr_axis)
            np.testing.assert_array_equal(vol, v_back)

        ct = np.array([-1500.0, -1000.0, 0.0, 1000.0, 3500.0], dtype=np.float32)
        normed, lo, hi = normalize(ct, 0.0, 1.0, clip_min=-1000.0, clip_max=3000.0)
        self.assertAlmostEqual(float(normed.min()), 0.0, places=6)
        self.assertAlmostEqual(float(normed.max()), 1.0, places=6)
        restored = inv_normalize(normed, lo, hi, 0.0, 1.0)
        np.testing.assert_allclose(restored, np.clip(ct, -1000.0, 3000.0), atol=1e-4)

    def test_fba_modes(self):
        rng = np.random.default_rng(0)
        v1 = rng.standard_normal((16, 16, 16)).astype(np.float32)
        v2 = rng.standard_normal((16, 16, 16)).astype(np.float32)
        out0 = fba([v1, v2], p="0")
        np.testing.assert_allclose(out0, 0.5 * (v1 + v2), atol=1e-5)

        out2 = fba([v1, v2], p=2)
        self.assertEqual(out2.shape, v1.shape)

        out_inf = fba([v1, v2], p="inf")
        self.assertEqual(out_inf.shape, v1.shape)
        self.assertTrue(np.isfinite(out_inf).all())

    def test_sharper_cli_option(self):
        import argparse
        from nextrt.smore.cli.common import (
            add_infer_args,
            add_loss_args,
            add_model_args,
            add_physics_args,
            add_train_args,
            configs_from_args,
        )

        def parse(argv):
            p = argparse.ArgumentParser()
            add_physics_args(p)
            add_model_args(p)
            add_loss_args(p)
            add_train_args(p)
            add_infer_args(p)
            return configs_from_args(p.parse_args(argv))

        phys0, _, loss0, _, _, inf0 = parse([])
        self.assertAlmostEqual(phys0.espreso_max_fwhm_ratio, 1.65)
        self.assertAlmostEqual(loss0.lambda_sobel, 0.5)
        self.assertAlmostEqual(loss0.lambda_fft, 0.5)
        self.assertAlmostEqual(loss0.lambda_ngf, 0.0)
        self.assertEqual(inf0.img_fba_p, "0")

        phys1, _, loss1, _, _, inf1 = parse(["--sharper"])
        self.assertAlmostEqual(phys1.espreso_max_fwhm_ratio, 1.90)
        self.assertAlmostEqual(loss1.lambda_sobel, 1.0)
        self.assertAlmostEqual(loss1.lambda_fft, 1.0)
        self.assertAlmostEqual(loss1.lambda_ngf, 0.25)
        self.assertEqual(inf1.img_fba_p, "2")

        # Explicit user flags override --sharper cleanly
        phys2, _, loss2, _, _, inf2 = parse([
            "--sharper", "--espreso-max-fwhm-ratio", "1.75", "--lambda-ngf", "0.0", "--img-fba-p", "inf"
        ])
        self.assertAlmostEqual(phys2.espreso_max_fwhm_ratio, 1.75)
        self.assertAlmostEqual(loss2.lambda_ngf, 0.0)
        self.assertEqual(inf2.img_fba_p, "inf")


if __name__ == "__main__":
    unittest.main()
