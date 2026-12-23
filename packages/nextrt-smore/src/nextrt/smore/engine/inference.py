"""Aligned multi-angle inference with soft-probability label propagation & FBA."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from ..config import InferenceConfig, ModelConfig, PhysicsConfig
from ..data.membership import (
    invmap_labels,
    lbl_to_membership_numpy,
    membership_to_lbl_numpy,
)
from ..models.factory import build_model
from ..physics.io import VolumeInfo, inv_normalize, lr_axis_to_z, z_axis_to_lr_axis
from ..physics.resample import (
    calc_dims_to_crop,
    calc_dims_to_pad,
    resize_numpy,
    resize_torch,
    rotate_vol_2d_numpy,
    target_crop,
    target_pad,
)
from .fba import fba


def _apply_model_to_vol(
    model: torch.nn.Module,
    img_z: np.ndarray,
    device: torch.device,
    batch_size: int = 4,
    use_amp: bool = True,
    lbl_memb_z: Optional[np.ndarray] = None,
    soft_label: bool = True,
    in_slices: int = 1,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply a 2D or 2.5D model along slices of `(H, W, D)` with LR axis `D` on dim 2.

    For `in_slices == 1`, each slice has shape `(1, D, W)`.
    For `in_slices > 1` (odd, e.g. 5), edge-pads along axis `H` and feeds sliding
    2.5D slabs `(in_slices, D, W)` predicting the center slice `(1, D_out, W)`.
    """
    h, w, d = img_z.shape
    amp_on = bool(use_amp and device.type == "cuda")
    is_joint = lbl_memb_z is not None

    # Reorder (H, W, D) -> (H, D, W)
    img_hdw = torch.from_numpy(np.ascontiguousarray(img_z.transpose(0, 2, 1)))
    if in_slices > 1:
        pad = in_slices // 2
        # Edge-pad along slice-stacking axis 0 -> unfold into (H, in_slices, D, W)
        left_pad = img_hdw[:1].expand(pad, -1, -1)
        right_pad = img_hdw[-1:].expand(pad, -1, -1)
        padded = torch.cat([left_pad, img_hdw, right_pad], dim=0)
        img_t = padded.unfold(0, in_slices, 1).permute(0, 3, 1, 2).contiguous()
    else:
        img_t = img_hdw[:, None, :, :]

    if is_joint and lbl_memb_z is not None:
        # (H, W, D, C) -> (H, C, D, W)
        lbl_t = torch.from_numpy(np.ascontiguousarray(lbl_memb_z.transpose(0, 3, 2, 1)))
    else:
        lbl_t = None

    out_imgs: List[torch.Tensor] = []
    out_lbls: List[torch.Tensor] = []

    model.eval()
    with torch.inference_mode():
        for st in range(0, h, batch_size):
            en = min(st + batch_size, h)
            b_img = img_t[st:en].to(device, non_blocking=True)
            if is_joint and lbl_t is not None:
                b_lbl = lbl_t[st:en].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp_on):
                    pred_img, pred_logits = model(b_img, b_lbl)
                probs = F.softmax(pred_logits.float(), dim=1)
                if not soft_label:
                    idx = torch.argmax(probs, dim=1)
                    probs = F.one_hot(idx, num_classes=probs.shape[1]).permute(0, 3, 1, 2).float()
                out_imgs.append(pred_img.float().cpu())
                out_lbls.append(probs.cpu())
            else:
                with torch.amp.autocast(device_type=device.type, enabled=amp_on):
                    pred_img = model(b_img)
                out_imgs.append(pred_img.float().cpu())

    # (H, 1, D_out, W) -> (H, W, D_out)
    img_cat = torch.cat(out_imgs, dim=0).squeeze(1).permute(0, 2, 1).numpy().astype(np.float32)

    if is_joint:
        # (H, C, D_out, W) -> (H, W, D_out, C)
        lbl_cat = torch.cat(out_lbls, dim=0).permute(0, 3, 2, 1).numpy().astype(np.float32)
        return img_cat, lbl_cat
    return img_cat, None


def load_trained_models(
    weight_dir: Path,
    device: torch.device,
) -> Tuple[Dict[str, torch.nn.Module], ModelConfig, str, Optional[Dict[int, int]]]:
    """Load `AA`/`SR` checkpoints saved by `train_models` and reconstruct exact models."""
    weight_dir = Path(weight_dir)
    models: Dict[str, torch.nn.Module] = {}
    model_cfg: Optional[ModelConfig] = None
    output_grid = "hr"
    label_map: Optional[Dict[int, int]] = None

    for stage in ("AA", "SR"):
        ckpt_path = weight_dir / f"{stage}_best_weights.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg_dict = ckpt["model_cfg"]
        # Convert list fields back to tuples for ModelConfig
        for k in ("naf_enc_blocks", "naf_dec_blocks"):
            if k in cfg_dict and isinstance(cfg_dict[k], list):
                cfg_dict[k] = tuple(cfg_dict[k])
        model_cfg = ModelConfig(**cfg_dict)
        n_lbl_classes = ckpt.get("n_lbl_classes")
        label_map = ckpt.get("label_map")
        scale = ckpt.get("scale")
        output_grid = ckpt.get("output_grid", "hr")

        m = build_model(model_cfg, n_lbl_classes=n_lbl_classes, scale=scale)
        m.load_state_dict(ckpt["model"])
        models[stage] = m.to(device).eval()

    if not models or model_cfg is None:
        raise FileNotFoundError(f"No NextRT-SMORE checkpoints found in {weight_dir}")

    return models, model_cfg, output_grid, label_map


def predict_volume(
    vol_info: VolumeInfo,
    models: Dict[str, torch.nn.Module],
    physics_cfg: PhysicsConfig,
    model_cfg: ModelConfig,
    infer_cfg: InferenceConfig,
    device: torch.device,
    lbl_indexed: Optional[np.ndarray] = None,
    label_map: Optional[Dict[int, int]] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Super-resolve an anisotropic 3D volume (and optional integer label volume).

    Returns:
        `(sr_image_original_orientation_and_scale, sr_label_original_orientation_or_None)`
    """
    k = vol_info.slice_separation
    lr_axis = vol_info.lr_axis
    is_joint = lbl_indexed is not None and label_map is not None
    n_classes = len(label_map) if (is_joint and label_map is not None) else 0

    img_z = lr_axis_to_z(vol_info.image, lr_axis).astype(np.float32)
    lbl_memb_z: Optional[np.ndarray] = None
    if is_joint and lbl_indexed is not None:
        lbl_z = lr_axis_to_z(lbl_indexed, lr_axis)
        lbl_memb_z = lbl_to_membership_numpy(lbl_z, n_classes)

    is_lr_grid = (model_cfg.pipeline == "single" and model_cfg.single_grid.lower() == "lr")

    # ---- Step 1: Through-plane initialization & padding ----
    if is_lr_grid:
        if model_cfg.backbone.lower() in ("eclare", "eclare_nafnet"):
            # ECLARE-style models output exact ideal_size(D_lr, k) directly without rational padding
            if infer_cfg.n_rots > 2:
                sq = max(img_z.shape[0], img_z.shape[1])
                img_work, sq_pads = target_pad(img_z, (sq, sq, img_z.shape[2]), mode="edge")
            else:
                img_work = img_z
                sq_pads = None
            lbl_work = None
            crop_slices = None
        else:
            ps = [calc_dims_to_pad(dim, k) for dim in img_z.shape]
            cs = [ps[0], ps[1], calc_dims_to_crop(ps[2], k)]
            crop_slices = tuple(slice(None, -c) if c != 0 else slice(None) for c in cs)

            img_work = np.pad(img_z, ((0, ps[0]), (0, ps[1]), (0, ps[2])), mode="edge")
            if lbl_memb_z is not None:
                lbl_work = np.pad(
                    lbl_memb_z, ((0, ps[0]), (0, ps[1]), (0, ps[2]), (0, 0)), mode="edge"
                )
            else:
                lbl_work = None
            sq_pads = None
    else:
        if physics_cfg.init_interp:
            if physics_cfg.interp_order in (0, 1, 3):
                # Match training's resize_torch kernel identically along through-plane axis
                t_in = torch.from_numpy(np.ascontiguousarray(img_z.transpose(0, 2, 1)))[:, None, :, :]
                t_up = resize_torch(t_in, (1.0 / k, 1.0), order=physics_cfg.interp_order)
                img_work = t_up.squeeze(1).permute(0, 2, 1).numpy().astype(np.float32)
            else:
                img_work = resize_numpy(
                    img_z, (1.0, 1.0, 1.0 / k), order=physics_cfg.interp_order
                )
            if lbl_memb_z is not None:
                lbl_up = np.empty((*img_work.shape, n_classes), dtype=np.float32)
                lbl_up_order = 1 if infer_cfg.soft_label_propagation else physics_cfg.lbl_interp_order
                for c in range(n_classes):
                    lbl_up[..., c] = resize_numpy(
                        lbl_memb_z[..., c],
                        (1.0, 1.0, 1.0 / k),
                        target_shape=img_work.shape,
                        order=lbl_up_order,
                    )
                lbl_work = lbl_up
            else:
                lbl_work = None
        else:
            img_work = img_z
            lbl_work = lbl_memb_z

        # Pad to square in-plane for lossless arbitrary rotations
        sq = max(img_work.shape[0], img_work.shape[1])
        img_work, sq_pads = target_pad(img_work, (sq, sq, img_work.shape[2]), mode="edge")
        if lbl_work is not None:
            lbl_work, _ = target_pad(lbl_work, (sq, sq, lbl_work.shape[2], n_classes), mode="edge")
        crop_slices = None

    # ---- Step 2: Multi-angle inference ----
    if infer_cfg.n_rots <= 1:
        angles = [0.0]
    elif infer_cfg.n_rots == 2:
        angles = [0.0, 90.0]
    else:
        angles = list(np.linspace(0.0, 90.0, num=infer_cfg.n_rots))

    img_preds: List[np.ndarray] = []
    lbl_preds: List[np.ndarray] = []

    iterator = tqdm(angles, desc="Inference rotations", disable=not verbose)
    for ang in iterator:
        img_rot = rotate_vol_2d_numpy(img_work, ang, order=3, mode="nearest")
        lbl_rot = (
            rotate_vol_2d_numpy(lbl_work, ang, order=1, mode="nearest")
            if lbl_work is not None
            else None
        )

        if model_cfg.pipeline == "aa_sr":
            # Stage 1: AA along YZ slices
            aa_img, aa_lbl = _apply_model_to_vol(
                models["AA"],
                img_rot,
                device=device,
                batch_size=infer_cfg.batch_size,
                use_amp=infer_cfg.use_amp,
                lbl_memb_z=lbl_rot,
                soft_label=infer_cfg.soft_label_propagation,
                in_slices=model_cfg.in_slices,
            )
            # Rotate 90 deg in-plane -> Stage 2: SR along orthogonal XZ slices
            aa_img_90 = rotate_vol_2d_numpy(aa_img, 90.0)
            aa_lbl_90 = rotate_vol_2d_numpy(aa_lbl, 90.0) if aa_lbl is not None else None

            sr_img_90, sr_lbl_90 = _apply_model_to_vol(
                models["SR"],
                aa_img_90,
                device=device,
                batch_size=infer_cfg.batch_size,
                use_amp=infer_cfg.use_amp,
                lbl_memb_z=aa_lbl_90,
                soft_label=infer_cfg.soft_label_propagation,
                in_slices=model_cfg.in_slices,
            )
            sr_img = rotate_vol_2d_numpy(sr_img_90, 270.0)
            sr_lbl = rotate_vol_2d_numpy(sr_lbl_90, 270.0) if sr_lbl_90 is not None else None
        else:
            sr_img, sr_lbl = _apply_model_to_vol(
                models["SR"],
                img_rot,
                device=device,
                batch_size=infer_cfg.batch_size,
                use_amp=infer_cfg.use_amp,
                lbl_memb_z=lbl_rot,
                soft_label=infer_cfg.soft_label_propagation,
                in_slices=model_cfg.in_slices,
            )

        # Rotate back to 0 deg
        sr_img = rotate_vol_2d_numpy(sr_img, -ang, order=3, mode="nearest")
        img_preds.append(sr_img)
        if sr_lbl is not None:
            sr_lbl = rotate_vol_2d_numpy(sr_lbl, -ang, order=1, mode="nearest")
            lbl_preds.append(sr_lbl)

    # ---- Step 3: FBA aggregation, unpad, reorient, denormalize ----
    final_img = fba(img_preds, p=infer_cfg.img_fba_p)
    if sq_pads is not None:
        final_img = target_crop(final_img, sq_pads)
    elif crop_slices is not None:
        final_img = final_img[crop_slices]

    final_img = z_axis_to_lr_axis(final_img, lr_axis)
    final_img = inv_normalize(final_img, vol_info.orig_min, vol_info.orig_max, a=0.0, b=1.0)
    if physics_cfg.clamp_floor is not None:
        final_img = np.maximum(final_img, float(physics_cfg.clamp_floor))
    if physics_cfg.clamp_ceil is not None:
        final_img = np.minimum(final_img, float(physics_cfg.clamp_ceil))

    final_lbl: Optional[np.ndarray] = None
    if is_joint and lbl_preds and label_map is not None:
        # Channel-wise FBA over continuous soft probabilities, then single final argmax
        n_c = lbl_preds[0].shape[-1]
        fba_memb = np.empty_like(lbl_preds[0], dtype=np.float32)
        for c in range(n_c):
            fba_memb[..., c] = fba([p[..., c] for p in lbl_preds], p=infer_cfg.lbl_fba_p)
        if sq_pads is not None:
            fba_memb = target_crop(fba_memb, [*sq_pads, (0, 0)])
        elif crop_slices is not None:
            fba_memb = fba_memb[(*crop_slices, slice(None))]
        lbl_idx_out = membership_to_lbl_numpy(fba_memb, channel_axis=-1)
        lbl_idx_out = z_axis_to_lr_axis(lbl_idx_out, lr_axis)
        final_lbl = invmap_labels(lbl_idx_out, label_map).astype(np.int32)

    return final_img.astype(np.float32), final_lbl
