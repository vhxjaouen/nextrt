"""End-to-end integration tests for NextRT-SMORE pipelines (2-stage, 1-stage, Joint, MDF)."""

import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from nextrt.smore.config import (
    InferenceConfig,
    LossConfig,
    ModelConfig,
    PhysicsConfig,
    SinGANConfig,
    TrainConfig,
)
from nextrt.smore.engine.inference import load_trained_models, predict_volume
from nextrt.smore.engine.pipeline import run_pipeline
from nextrt.smore.engine.trainer import parse_device
from nextrt.smore.physics.io import load_volume


def _make_synthetic_anisotropic_scan(shape=(48, 48, 12), zooms=(0.5, 0.5, 2.0)):
    """Create a synthetic anatomical phantom + non-contiguous multi-class label `{0, 4, 11}`."""
    h, w, d = shape
    yy, xx, zz = np.meshgrid(
        np.linspace(-1, 1, h),
        np.linspace(-1, 1, w),
        np.linspace(-1, 1, d),
        indexing="ij",
    )
    r_outer = np.sqrt(xx**2 + yy**2 + (0.8 * zz) ** 2)
    r_inner = np.sqrt((xx - 0.15) ** 2 + (yy + 0.1) ** 2 + (0.9 * zz) ** 2)

    img = np.zeros(shape, dtype=np.float32)
    lbl = np.zeros(shape, dtype=np.int32)

    img[r_outer < 0.7] = 100.0
    lbl[r_outer < 0.7] = 4

    img[r_inner < 0.3] = 250.0
    lbl[r_inner < 0.3] = 11

    # Add fine in-plane texture
    img += (5.0 * np.sin(10 * xx) * np.cos(10 * yy)).astype(np.float32)

    # Non-trivial rotated affine
    theta = np.deg2rad(15.0)
    R = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = R @ np.diag(zooms)
    affine[:3, 3] = [-12.0, 8.0, -10.0]
    return img, lbl, affine


class TestEndToEndPipelines(unittest.TestCase):
    def setUp(self):
        self.gpu_id = 0 if torch.cuda.is_available() else -1

    def test_2stage_nafnet_joint_label_with_multislice_singan_mdf_and_support(self):
        img, lbl, affine = _make_synthetic_anisotropic_scan(shape=(48, 48, 10), zooms=(0.5, 0.5, 2.0))
        support_img, _, support_aff = _make_synthetic_anisotropic_scan(shape=(48, 48, 16), zooms=(0.5, 0.5, 0.5))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_img = tmp / "imagesTr" / "patient01.nii.gz"
            in_lbl = tmp / "labelsTr" / "patient01.nii.gz"
            in_img.parent.mkdir(parents=True, exist_ok=True)
            in_lbl.parent.mkdir(parents=True, exist_ok=True)
            in_sup = tmp / "support_hr.nii.gz"
            out_dir = tmp / "out_nafnet_joint"

            nib.save(nib.Nifti1Image(img, affine), str(in_img))
            nib.save(nib.Nifti1Image(lbl, affine), str(in_lbl))
            nib.save(nib.Nifti1Image(support_img, support_aff), str(in_sup))

            out_img_path, out_lbl_path = run_pipeline(
                in_fpath=in_img,
                in_lbl_fpath=in_lbl,
                out_dir=out_dir,
                physics_cfg=PhysicsConfig(psf_mode="rf-pulse-slr", interp_order=3),
                model_cfg=ModelConfig(
                    backbone="nafnet",
                    pipeline="aa_sr",
                    naf_width=16,
                    naf_enc_blocks=(1, 1),
                    naf_middle_blocks=1,
                    naf_dec_blocks=(1, 1),
                ),
                loss_cfg=LossConfig(
                    lambda_l1=1.0,
                    lambda_sobel=0.5,
                    lambda_ngf=0.1,
                    lambda_mssim=0.1,
                    lambda_mdf=0.05,
                    lambda_ce=1.0,
                    lambda_dice=0.5,
                ),
                singan_cfg=SinGANConfig(
                    enabled=True,
                    support_fpaths=[str(in_sup)],
                    include_target=True,
                    n_slices=3,
                    min_size=25,
                    max_size=48,
                    niter=3,
                    batch_size=3,
                    g_steps=1,
                    d_steps=1,
                ),
                train_cfg=TrainConfig(
                    n_patches=32,
                    batch_size=8,
                    patch_size=32,
                    n_aug_rots=2,
                    num_workers=0,
                ),
                infer_cfg=InferenceConfig(n_rots=2, batch_size=8, soft_label_propagation=True),
                gpu_id=self.gpu_id,
                verbose=False,
            )

            self.assertTrue(out_img_path.exists())
            self.assertIsNotNone(out_lbl_path)
            self.assertTrue(out_lbl_path.exists())
            self.assertNotEqual(out_img_path, out_lbl_path)

            sr_img_obj = nib.load(str(out_img_path))
            sr_lbl_obj = nib.load(str(out_lbl_path))
            self.assertGreater(float(sr_img_obj.get_fdata().max()), 50.0)

            # 2.0 mm / 0.5 mm = 4x upsampling -> z goes from 10 to 40
            self.assertEqual(sr_img_obj.shape, (48, 48, 40))
            self.assertEqual(sr_lbl_obj.shape, (48, 48, 40))
            np.testing.assert_allclose(sr_img_obj.affine, sr_lbl_obj.affine, atol=1e-6)

            # Verify physical FOV center alignment (zero half-voxel origin drift!)
            old_center_mm = (affine @ np.array([23.5, 23.5, 4.5, 1.0]))[:3]
            new_center_mm = (sr_img_obj.affine @ np.array([23.5, 23.5, 19.5, 1.0]))[:3]
            np.testing.assert_allclose(old_center_mm, new_center_mm, atol=1e-5)

            # Verify original non-contiguous label IDs are preserved
            out_lbl_vals = set(np.unique(sr_lbl_obj.get_fdata().astype(np.int32)).tolist())
            self.assertTrue(out_lbl_vals.issubset({0, 4, 11}))

            # Verify standalone checkpoint loading + inference
            device = parse_device(self.gpu_id)
            models, loaded_mcfg, _, loaded_lmap = load_trained_models(out_dir / "weights", device)
            self.assertEqual(set(models.keys()), {"AA", "SR"})
            self.assertEqual(loaded_mcfg.backbone, "nafnet")
            self.assertEqual(loaded_lmap, {0: 0, 4: 1, 11: 2})

    def test_1stage_lr_grid_rational_scale_nafnet_and_2stage_edsr_ct(self):
        # Rational slice separation: 1.75 / 0.5 = 3.5
        img, _, affine = _make_synthetic_anisotropic_scan(shape=(48, 48, 10), zooms=(0.5, 0.5, 1.75))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_img = tmp / "ct_rational.nii.gz"
            nib.save(nib.Nifti1Image(img, affine), str(in_img))

            # 1-stage LR-grid NAFNet
            out_1s, _ = run_pipeline(
                in_fpath=in_img,
                out_dir=tmp / "out_1stage",
                physics_cfg=PhysicsConfig(psf_mode="gaussian", clip_min=-50.0, clip_max=300.0),
                model_cfg=ModelConfig(
                    backbone="nafnet",
                    pipeline="single",
                    single_grid="lr",
                    naf_width=16,
                    naf_enc_blocks=(1, 1),
                    naf_middle_blocks=1,
                    naf_dec_blocks=(1, 1),
                ),
                loss_cfg=LossConfig(lambda_l1=1.0, lambda_sobel=0.5),
                train_cfg=TrainConfig(
                    n_patches=16,
                    batch_size=8,
                    patch_size=16,
                    n_aug_rots=2,
                    num_workers=0,
                ),
                infer_cfg=InferenceConfig(n_rots=2, batch_size=8),
                gpu_id=self.gpu_id,
                verbose=False,
            )
            sr_1s = nib.load(str(out_1s))
            self.assertEqual(sr_1s.shape, (48, 48, 35))

            # 2-stage EDSR with iSMORE n_iters=2
            out_edsr, _ = run_pipeline(
                in_fpath=in_img,
                out_dir=tmp / "out_edsr_ismore",
                physics_cfg=PhysicsConfig(psf_mode="rf-pulse-slr", clip_min=-50.0, clip_max=300.0),
                model_cfg=ModelConfig(backbone="edsr", pipeline="aa_sr", n_resblocks=2, n_filters=16),
                loss_cfg=LossConfig(lambda_l1=1.0, lambda_sobel=1.0),
                train_cfg=TrainConfig(
                    n_patches=16,
                    n_subsequent_patches=8,
                    batch_size=8,
                    patch_size=32,
                    n_iters=2,
                    num_workers=0,
                ),
                infer_cfg=InferenceConfig(n_rots=2, batch_size=8),
                gpu_id=self.gpu_id,
                verbose=False,
            )
            sr_edsr = nib.load(str(out_edsr))
            self.assertEqual(sr_edsr.shape, (48, 48, 35))

    def test_lr_axis_0_multi_angle_fba_and_espreso(self):
        # Anisotropic along axis 0 (sagittal LR): zooms = (2.0, 0.5, 0.5)
        img_z, lbl_z, _ = _make_synthetic_anisotropic_scan(shape=(40, 48, 10), zooms=(0.5, 0.5, 2.0))
        img_x = img_z.transpose(2, 0, 1)  # (10, 40, 48)
        lbl_x = lbl_z.transpose(2, 0, 1)
        affine = np.diag([2.0, 0.5, 0.5, 1.0])
        affine[:3, 3] = [-15.0, -10.0, 5.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_img = tmp / "sag_lr.nii.gz"
            in_lbl = tmp / "sag_lr_lbl.nii.gz"
            nib.save(nib.Nifti1Image(img_x, affine), str(in_img))
            nib.save(nib.Nifti1Image(lbl_x, affine), str(in_lbl))

            out_img, out_lbl = run_pipeline(
                in_fpath=in_img,
                in_lbl_fpath=in_lbl,
                out_dir=tmp / "out_sag",
                physics_cfg=PhysicsConfig(psf_mode="gaussian"),
                model_cfg=ModelConfig(
                    backbone="nafnet",
                    pipeline="aa_sr",
                    naf_width=16,
                    naf_enc_blocks=(1, 1),
                    naf_middle_blocks=1,
                    naf_dec_blocks=(1, 1),
                ),
                loss_cfg=LossConfig(lambda_l1=1.0, lambda_sobel=0.5),
                train_cfg=TrainConfig(
                    n_patches=16,
                    batch_size=8,
                    patch_size=32,
                    n_aug_rots=3,
                    num_workers=0,
                ),
                infer_cfg=InferenceConfig(n_rots=3, img_fba_p="inf", lbl_fba_p="0", batch_size=8),
                gpu_id=self.gpu_id,
                verbose=False,
            )

            sr_img = nib.load(str(out_img))
            sr_lbl = nib.load(str(out_lbl))
            self.assertEqual(sr_img.shape, (40, 40, 48))
            self.assertEqual(sr_lbl.shape, (40, 40, 48))
            # Check exact FOV center alignment along axis 0
            old_center = (affine @ np.array([4.5, 19.5, 23.5, 1.0]))[:3]
            new_center = (sr_img.affine @ np.array([19.5, 19.5, 23.5, 1.0]))[:3]
            np.testing.assert_allclose(old_center, new_center, atol=1e-5)

    def test_hybrid_25d_support_volume_and_finetune(self):
        img, _, affine = _make_synthetic_anisotropic_scan(shape=(48, 48, 10), zooms=(0.5, 0.5, 2.0))
        sup_img, _, sup_aff = _make_synthetic_anisotropic_scan(shape=(48, 48, 48), zooms=(0.5, 0.5, 0.5))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_img = tmp / "target_lr.nii.gz"
            sup_path = tmp / "support_iso.nii.gz"
            nib.save(nib.Nifti1Image(img, affine), str(in_img))
            nib.save(nib.Nifti1Image(sup_img, sup_aff), str(sup_path))

            out_img, _ = run_pipeline(
                in_fpath=in_img,
                out_dir=tmp / "out_hybrid25d",
                physics_cfg=PhysicsConfig(psf_mode="gaussian", clamp_floor=0.0),
                model_cfg=ModelConfig(
                    backbone="nafnet",
                    pipeline="aa_sr",
                    naf_width=16,
                    naf_enc_blocks=(1, 1),
                    naf_middle_blocks=1,
                    naf_dec_blocks=(1, 1),
                    in_slices=5,
                ),
                loss_cfg=LossConfig(lambda_l1=0.0, lambda_l1_mssim=1.0, lambda_sobel=0.5, lambda_fft=0.25),
                train_cfg=TrainConfig(
                    n_patches=16,
                    batch_size=8,
                    patch_size=32,
                    support_fpaths=[str(sup_path)],
                    finetune_patches=8,
                    finetune_lr=5e-5,
                    num_workers=0,
                ),
                infer_cfg=InferenceConfig(n_rots=2, batch_size=8),
                gpu_id=self.gpu_id,
                verbose=False,
            )
            sr = nib.load(str(out_img))
            self.assertEqual(sr.shape, (48, 48, 40))
            self.assertTrue(np.isfinite(sr.get_fdata()).all())

    def test_save_weights_and_cross_domain_zero_retrain_inference(self):
        from nextrt.smore import run_inference
        from nextrt.smore.cli.test import main as infer_cli_main

        # Train on Scan A (lr_axis=2, 48x48x12, sep=3.0) saving to custom weight_dir
        img_a, _, aff_a = _make_synthetic_anisotropic_scan(shape=(48, 48, 12), zooms=(0.5, 0.5, 1.5))
        # New cross-domain Scan B: different shape, different lr_axis=0, different sep=4.0!
        img_b_z, _, _ = _make_synthetic_anisotropic_scan(shape=(40, 44, 10), zooms=(0.5, 0.5, 2.0))
        img_b_x = img_b_z.transpose(2, 0, 1)  # (10, 40, 44)
        aff_b = np.diag([2.0, 0.5, 0.5, 1.0])
        aff_b[:3, 3] = [-12.0, 4.0, -8.0]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            scan_a = tmp / "scan_a.nii.gz"
            custom_wdir = tmp / "saved_custom_weights"
            cohort_dir = tmp / "new_cohort"
            cohort_dir.mkdir()
            scan_b1 = cohort_dir / "scan_b1.nii.gz"
            scan_b2 = cohort_dir / "scan_b2.nii.gz"
            nib.save(nib.Nifti1Image(img_a, aff_a), str(scan_a))
            nib.save(nib.Nifti1Image(img_b_x, aff_b), str(scan_b1))
            nib.save(nib.Nifti1Image(img_b_x * 1.5 + 10.0, aff_b), str(scan_b2))

            run_pipeline(
                in_fpath=scan_a,
                out_dir=tmp / "out_a",
                save_weight_dir=custom_wdir,
                physics_cfg=PhysicsConfig(psf_mode="gaussian", dc_iters=2),
                model_cfg=ModelConfig(
                    backbone="nafnet",
                    pipeline="aa_sr",
                    naf_width=16,
                    naf_enc_blocks=(1, 1),
                    naf_middle_blocks=1,
                    naf_dec_blocks=(1, 1),
                ),
                loss_cfg=LossConfig(
                    lambda_l1=0.0,
                    lambda_l1_mssim=1.0,
                    lambda_sobel=0.5,
                    lambda_fft=0.5,
                    lambda_tp_cons=0.5,
                    lambda_tp_s2=0.05,
                ),
                train_cfg=TrainConfig(
                    n_patches=16,
                    batch_size=8,
                    patch_size=32,
                    n_iters=1,
                    num_workers=0,
                ),
                infer_cfg=InferenceConfig(n_rots=2, batch_size=8),
                gpu_id=self.gpu_id,
                verbose=False,
            )

            self.assertTrue((custom_wdir / "AA_best_weights.pt").exists())
            self.assertTrue((custom_wdir / "SR_best_weights.pt").exists())
            self.assertTrue((custom_wdir / "blur_kernel.npy").exists())

            # 1) Python API inference with scan-adaptive DC (dc_iters=3)
            out_b_dc, _ = run_inference(
                in_fpath=scan_b1,
                weight_dir=custom_wdir,
                out_fpath=tmp / "pred_b1_dc.nii.gz",
                physics_cfg=PhysicsConfig(psf_mode="gaussian", dc_iters=3, clamp_floor=0.0),
                infer_cfg=InferenceConfig(n_rots=2, batch_size=8),
                gpu_id=self.gpu_id,
                verbose=False,
            )
            sr_b_dc = nib.load(str(out_b_dc))
            self.assertEqual(sr_b_dc.shape, (40, 40, 44))
            self.assertTrue(np.isfinite(sr_b_dc.get_fdata()).all())
            old_c = (aff_b @ np.array([4.5, 19.5, 21.5, 1.0]))[:3]
            new_c = (sr_b_dc.affine @ np.array([19.5, 19.5, 21.5, 1.0]))[:3]
            np.testing.assert_allclose(old_c, new_c, atol=1e-5)

            # 2) CLI batch directory inference with saved PSF and zero-DC mode
            batch_out = tmp / "batch_preds"
            infer_cli_main([
                "--in-fpath", str(cohort_dir),
                "--weight-dir", str(custom_wdir),
                "--out-dir", str(batch_out),
                "--psf-mode", "saved",
                "--dc-iters", "0",
                "--n-rots", "2",
                "--gpu-id", str(self.gpu_id),
                "--quiet",
            ])
            self.assertTrue((batch_out / "scan_b1_nextrt_smore.nii.gz").exists())
            self.assertTrue((batch_out / "scan_b2_nextrt_smore.nii.gz").exists())
            self.assertEqual(nib.load(str(batch_out / "scan_b2_nextrt_smore.nii.gz")).shape, (40, 40, 44))

            # 3) Model card export for LaTIM-SNAP (`nextrt smore export`)
            from nextrt.smore.cli.export import main as export_cli_main
            import json as _json

            export_dir = tmp / "latimsnap_models"
            export_cli_main([
                "--weight-dir", str(custom_wdir),
                "--id", "smore_unit_test",
                "--name", "SMORE Unit Test",
                "--out-dir", str(export_dir),
                "--copy-weights",
            ])
            card_path = export_dir / "smore_unit_test.json"
            self.assertTrue(card_path.exists())
            self.assertTrue((export_dir / "smore_unit_test" / "SR_best_weights.pt").exists())
            card = _json.loads(card_path.read_text())
            self.assertEqual(card["framework"], "nextrt_smore")
            self.assertTrue(card["spatial"]["changes_geometry"])

    def test_eclare_and_compact_output_dtype(self):
        # Fractional float32 input -> output_dtype="match" should store scaled int16 (~2x smaller .nii.gz)
        img, _, affine = _make_synthetic_anisotropic_scan(shape=(48, 48, 12), zooms=(0.5, 0.5, 1.5))
        img_frac = (img + 0.12345).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            in_img = tmp / "frac_scan.nii.gz"
            nib.save(nib.Nifti1Image(img_frac, affine), str(in_img))

            out_eclare, _ = run_pipeline(
                in_fpath=in_img,
                out_dir=tmp / "out_eclare",
                physics_cfg=PhysicsConfig(psf_mode="gaussian", dc_iters=2, output_dtype="match"),
                model_cfg=ModelConfig(
                    backbone="eclare",
                    pipeline="single",
                    single_grid="lr",
                    wdsr_blocks=4,
                    wdsr_channels=32,
                ),
                loss_cfg=LossConfig(lambda_l1=1.0, lambda_l1_mssim=0.0, lambda_sobel=0.5, lambda_fft=0.0),
                train_cfg=TrainConfig(
                    n_patches=32,
                    batch_size=16,
                    patch_size=10,
                    n_aug_rots=2,
                    n_iters=1,
                    num_workers=0,
                ),
                infer_cfg=InferenceConfig(n_rots=2, batch_size=8),
                gpu_id=self.gpu_id,
                verbose=False,
            )
            sr = nib.load(str(out_eclare))
            self.assertEqual(sr.shape, (48, 48, 36))
            # Stored compactly as int16 (scaled) instead of bloated float32
            self.assertEqual(sr.get_data_dtype(), np.dtype(np.int16))
            self.assertTrue(np.isfinite(sr.get_fdata(dtype=np.float32)).all())

            # ECLARE-NAFNet (1-stage LR-grid NAFNet with global bicubic skip)
            out_en, _ = run_pipeline(
                in_fpath=in_img,
                out_dir=tmp / "out_eclare_nafnet",
                physics_cfg=PhysicsConfig(psf_mode="gaussian", dc_iters=2, output_dtype="match"),
                model_cfg=ModelConfig(
                    backbone="eclare_nafnet",
                    pipeline="single",
                    single_grid="lr",
                    naf_width=16,
                    naf_enc_blocks=(1,),
                    naf_middle_blocks=2,
                    naf_dec_blocks=(1,),
                ),
                loss_cfg=LossConfig(lambda_l1=1.0, lambda_l1_mssim=0.0, lambda_sobel=0.5, lambda_fft=0.0),
                train_cfg=TrainConfig(
                    n_patches=16,
                    batch_size=8,
                    patch_size=12,
                    n_aug_rots=2,
                    n_iters=1,
                    num_workers=0,
                ),
                infer_cfg=InferenceConfig(n_rots=2, batch_size=8),
                gpu_id=self.gpu_id,
                verbose=False,
            )
            sr_en = nib.load(str(out_en))
            self.assertEqual(sr_en.shape, (48, 48, 36))
            self.assertEqual(sr_en.get_data_dtype(), np.dtype(np.int16))
            self.assertTrue(np.isfinite(sr_en.get_fdata(dtype=np.float32)).all())


if __name__ == "__main__":
    unittest.main()
