"""Unit tests for EDSR, NAFNet, WDSR (image-only & joint, HR-grid & LR-grid)."""

import unittest

import torch

from nextrt.smore.config import ModelConfig
from nextrt.smore.models.factory import build_model


class TestModels(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def test_image_only_hr_grid_backbones_arbitrary_shapes(self):
        # Include odd/prime spatial sizes to verify NAFNet coordinate-safe auto-padding
        x = torch.randn(2, 1, 37, 53, device=self.device)
        for backbone in ("edsr", "nafnet", "wdsr"):
            cfg = ModelConfig(
                backbone=backbone,
                n_resblocks=2,
                n_filters=16,
                naf_width=16,
                naf_enc_blocks=(1, 1, 2),
                naf_middle_blocks=2,
                naf_dec_blocks=(1, 1, 1),
                wdsr_blocks=2,
                wdsr_channels=16,
            )
            model = build_model(cfg, n_lbl_classes=None, scale=None).to(self.device)
            y = model(x)
            self.assertEqual(y.shape, x.shape, f"Shape mismatch for {backbone}")
            y.mean().backward()

    def test_joint_hr_grid_backbones_and_explicit(self):
        img = torch.randn(2, 1, 35, 41, device=self.device)
        lbl = torch.softmax(torch.randn(2, 4, 35, 41, device=self.device), dim=1)

        for backbone in ("edsr", "nafnet", "wdsr"):
            cfg = ModelConfig(
                backbone=backbone,
                n_resblocks=2,
                n_filters=16,
                naf_width=16,
                naf_enc_blocks=(1, 1, 2),
                naf_middle_blocks=2,
                naf_dec_blocks=(1, 1, 1),
                wdsr_blocks=2,
                wdsr_channels=16,
            )
            model = build_model(cfg, n_lbl_classes=4, scale=None).to(self.device)
            y_img, y_lbl = model(img, lbl)
            self.assertEqual(y_img.shape, img.shape)
            self.assertEqual(y_lbl.shape, lbl.shape)
            (y_img.mean() + y_lbl.mean()).backward()

        # Also check explicit mode
        exp_cfg = ModelConfig(backbone="edsr", joint_mode="explicit", n_resblocks=2, n_filters=16)
        exp_model = build_model(exp_cfg, n_lbl_classes=4, scale=None).to(self.device)
        y_img, y_lbl = exp_model(img, lbl)
        self.assertEqual(y_img.shape, img.shape)
        self.assertEqual(y_lbl.shape, lbl.shape)

    def test_lr_grid_single_stage_rational_upsampling(self):
        x = torch.randn(2, 1, 20, 32, device=self.device)
        lbl = torch.softmax(torch.randn(2, 3, 20, 32, device=self.device), dim=1)
        scale = 3.5

        for backbone in ("edsr", "nafnet", "wdsr"):
            cfg = ModelConfig(
                backbone=backbone,
                pipeline="single",
                single_grid="lr",
                n_resblocks=2,
                n_filters=16,
                naf_width=16,
                naf_enc_blocks=(1, 1),
                naf_middle_blocks=1,
                naf_dec_blocks=(1, 1),
                wdsr_blocks=2,
                wdsr_channels=16,
            )
            m_img = build_model(cfg, n_lbl_classes=None, scale=scale).to(self.device)
            out_hw = m_img.calc_out_patch_size((20, 32))
            y = m_img(x)
            self.assertEqual(tuple(y.shape[2:]), out_hw)
            y.mean().backward()

            m_joint = build_model(cfg, n_lbl_classes=3, scale=scale).to(self.device)
            yi, yl = m_joint(x, lbl)
            self.assertEqual(tuple(yi.shape[2:]), out_hw)
            self.assertEqual(tuple(yl.shape[2:]), out_hw)
            self.assertEqual(yl.shape[1], 3)
            (yi.mean() + yl.mean()).backward()


if __name__ == "__main__":
    unittest.main()
