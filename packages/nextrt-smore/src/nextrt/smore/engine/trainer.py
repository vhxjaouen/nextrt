"""AMP-enabled training engine for 2-stage (AA+SR) and 1-stage NextRT-SMORE."""

import dataclasses
import time
from math import ceil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..config import LossConfig, ModelConfig, PhysicsConfig, TrainConfig
from ..data.dataset import ThroughPlanePatchSampler, UnifiedSMOREDataset
from ..data.membership import compute_class_weights
from ..losses.composite import CompositeLoss
from ..losses.image_losses import DirectionalS2Loss, physics_cycle_loss
from ..losses.mdfloss import MDFLoss
from ..models.factory import build_model
from ..physics.resample import calc_dims_to_pad


def set_random_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_device(gpu_id: int) -> torch.device:
    if gpu_id >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def _build_optimizer_and_scheduler(
    model: torch.nn.Module,
    train_cfg: TrainConfig,
    n_steps: int,
):
    if train_cfg.weight_decay > 0:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg.learning_rate,
            weight_decay=train_cfg.weight_decay,
        )
    else:
        opt = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)

    sched_name = train_cfg.scheduler.lower()
    if sched_name == "onecycle" and n_steps > 1:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer=opt,
            max_lr=train_cfg.learning_rate,
            total_steps=n_steps + 1,
            cycle_momentum=True,
        )
    elif sched_name == "cosine" and n_steps > 1:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=opt, T_max=n_steps
        )
    else:
        scheduler = None

    return opt, scheduler


def _maybe_load_pretrained(
    model: torch.nn.Module,
    pretrain_dir: Optional[str],
    stage: str,
    prev_state: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    if prev_state is not None:
        model.load_state_dict(prev_state)
        return
    if pretrain_dir is None:
        return
    pdir = Path(pretrain_dir)
    for fname in (f"{stage}_best_weights.pt", f"{stage}_best_weights.h5", "best_weights.pt"):
        candidate = pdir / fname
        if candidate.exists():
            ckpt = torch.load(str(candidate), map_location="cpu", weights_only=False)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            model.load_state_dict(state, strict=False)
            return


def train_models(
    vol_z: np.ndarray,
    slice_separation: float,
    blur_kernel: torch.Tensor,
    physics_cfg: PhysicsConfig,
    model_cfg: ModelConfig,
    loss_cfg: LossConfig,
    train_cfg: TrainConfig,
    weight_dir: Path,
    device: torch.device,
    lbl_z: Optional[np.ndarray] = None,
    label_map: Optional[Dict[int, int]] = None,
    mdf_loss_obj: Optional[MDFLoss] = None,
    prev_states: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    n_patches_override: Optional[int] = None,
    lr_override: Optional[float] = None,
    dataset_override: Optional[torch.utils.data.Dataset] = None,
    orig_vol_z: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Tuple[Dict[str, torch.nn.Module], Dict[str, float]]:
    """Train AA+SR (2-stage) or SR (1-stage) model(s) and save portable checkpoints."""
    set_random_seed(train_cfg.seed)
    weight_dir = Path(weight_dir)
    weight_dir.mkdir(parents=True, exist_ok=True)

    is_joint = lbl_z is not None
    n_lbl_classes = len(label_map) if (is_joint and label_map is not None) else None
    class_weights = None
    if is_joint and lbl_z is not None and n_lbl_classes is not None:
        class_weights = torch.from_numpy(compute_class_weights(lbl_z, n_lbl_classes))

    if model_cfg.pipeline == "aa_sr":
        stages = ["AA", "SR"]
        output_grid = "hr"
        model_scale = None
    elif model_cfg.pipeline == "single":
        stages = ["SR"]
        output_grid = model_cfg.single_grid.lower()
        model_scale = slice_separation if output_grid == "lr" else None
    else:
        raise ValueError(f"Unknown pipeline '{model_cfg.pipeline}'. Choose 'aa_sr' or 'single'.")

    # Compute exact HR patch size
    if output_grid == "lr":
        if model_cfg.backbone.lower() in ("eclare", "eclare_nafnet"):
            p_lr = int(train_cfg.patch_size)
        else:
            p_lr = calc_dims_to_pad(train_cfg.patch_size, slice_separation) + train_cfg.patch_size
        probe_model = build_model(model_cfg, n_lbl_classes=n_lbl_classes, scale=model_scale).to(device)
        hr_patch_hw = probe_model.calc_out_patch_size((p_lr, p_lr))
        del probe_model
    else:
        hr_patch_hw = (train_cfg.patch_size, train_cfg.patch_size)

    n_patches = int(n_patches_override if n_patches_override is not None else train_cfg.n_patches)
    eff_train_cfg = (
        dataclasses.replace(train_cfg, learning_rate=lr_override)
        if lr_override is not None
        else train_cfg
    )

    if dataset_override is not None:
        dataset = dataset_override
        n_patches = len(dataset)
    else:
        dataset = UnifiedSMOREDataset(
            vol_z=vol_z,
            slice_separation=slice_separation,
            blur_kernel=blur_kernel,
            hr_patch_hw=hr_patch_hw,
            n_patches=n_patches,
            mode=stages[0],
            output_grid=output_grid,
            sr_input_mode=eff_train_cfg.sr_input_mode,
            lbl_z=lbl_z,
            n_lbl_classes=n_lbl_classes,
            n_aug_rots=eff_train_cfg.n_aug_rots,
            interp_order=physics_cfg.interp_order,
            lbl_interp_order=physics_cfg.lbl_interp_order,
            patch_sampling=eff_train_cfg.patch_sampling,
            augment=eff_train_cfg.augment,
        )

    trained_models: Dict[str, torch.nn.Module] = {}
    timings: Dict[str, float] = {}
    use_amp = bool(train_cfg.use_amp and device.type == "cuda")

    for stage in stages:
        st = time.time()
        dataset.set_mode(stage)

        loader = DataLoader(
            dataset,
            batch_size=train_cfg.batch_size,
            shuffle=False,  # centers are pre-shuffled
            pin_memory=(device.type == "cuda"),
            num_workers=train_cfg.num_workers,
            drop_last=False,
        )

        model = build_model(model_cfg, n_lbl_classes=n_lbl_classes, scale=model_scale).to(device)
        _maybe_load_pretrained(
            model,
            pretrain_dir=model_cfg.pretrain_weight_dir,
            stage=stage,
            prev_state=prev_states.get(stage) if prev_states else None,
        )
        model.train()

        n_steps = max(1, int(ceil(n_patches / eff_train_cfg.batch_size)))
        opt, scheduler = _build_optimizer_and_scheduler(model, eff_train_cfg, n_steps)
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

        loss_fn = CompositeLoss(
            cfg=loss_cfg,
            device=device,
            mode=stage,
            mdf_loss_obj=mdf_loss_obj,
            class_weights=class_weights,
        ).to(device)

        pbar = tqdm(
            loader,
            total=n_steps,
            desc=f"Train {stage} ({model_cfg.backbone})",
            disable=not verbose,
        )

        # Live AA->SR cascade applies to 2D (in_slices == 1); for 2.5D slabs, dataset uses mixed blur/alias slabs
        use_cascade_aa = (
            stage == "SR"
            and output_grid == "hr"
            and model_cfg.in_slices == 1
            and eff_train_cfg.sr_input_mode == "cascade"
            and "AA" in trained_models
        )
        aa_frozen = trained_models["AA"] if use_cascade_aa else None
        if aa_frozen is not None:
            aa_frozen.eval()
            for p in aa_frozen.parameters():
                p.requires_grad_(False)

        blur_kernel_dev = blur_kernel.to(device=device, dtype=torch.float32)
        use_ax_cons = (
            stage == "SR"
            and output_grid == "hr"
            and model_cfg.in_slices == 1
            and loss_cfg.lambda_ax_cons > 0.0
        )
        use_tp_branch = (
            stage == "SR"
            and output_grid == "hr"
            and model_cfg.in_slices == 1
            and not is_joint
            and (loss_cfg.lambda_tp_cons > 0.0 or loss_cfg.lambda_tp_s2 > 0.0)
        )
        tp_sampler = (
            ThroughPlanePatchSampler(
                orig_vol_z=orig_vol_z if orig_vol_z is not None else vol_z,
                slice_separation=slice_separation,
                patch_hw=hr_patch_hw,
                interp_order=physics_cfg.interp_order,
                device=device,
                augment=eff_train_cfg.augment,
            )
            if use_tp_branch
            else None
        )
        dir_s2_loss = DirectionalS2Loss().to(device) if (use_tp_branch and loss_cfg.lambda_tp_s2 > 0.0) else None
        tp_bs = max(4, int(round(eff_train_cfg.batch_size * max(loss_cfg.tp_batch_ratio, 0.1))))
        has_paired_loss = (
            loss_cfg.lambda_l1 > 0.0
            or loss_cfg.lambda_l2 > 0.0
            or loss_cfg.lambda_sobel > 0.0
            or loss_cfg.lambda_ngf > 0.0
            or loss_cfg.lambda_mssim > 0.0
            or loss_cfg.lambda_ssim > 0.0
            or loss_cfg.lambda_l1_mssim > 0.0
            or loss_cfg.lambda_fft > 0.0
            or loss_fn.use_mdf_here
            or loss_fn.use_mdf_adv_here
        )

        for step_idx, batch in enumerate(pbar):
            opt.zero_grad(set_to_none=True)

            if is_joint:
                xs_img, xs_lbl, ys_img, ys_lbl = batch
                xs_img = xs_img.to(device, non_blocking=True)
                xs_lbl = xs_lbl.to(device, non_blocking=True)
                ys_img = ys_img.to(device, non_blocking=True)
                ys_lbl = ys_lbl.to(device, non_blocking=True)
                xs_img_raw = xs_img

                if aa_frozen is not None and np.random.rand() < 0.75:
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        xs_img, aa_lbl_logits = aa_frozen(xs_img, xs_lbl)
                        xs_lbl = torch.softmax(aa_lbl_logits.float(), dim=1)

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    ys_img_hat, ys_lbl_hat = model(xs_img, xs_lbl)
                    loss, logs = loss_fn(ys_img_hat, ys_img, ys_lbl_hat, ys_lbl)

                if use_ax_cons:
                    l_ax = physics_cycle_loss(
                        ys_img_hat, xs_img_raw, blur_kernel_dev, slice_separation, physics_cfg.interp_order
                    )
                    loss = loss + loss_cfg.lambda_ax_cons * l_ax
                    logs["ax_cons"] = float(l_ax.detach().item())
            else:
                xs_img, ys_img = batch
                xs_img = xs_img.to(device, non_blocking=True)
                ys_img = ys_img.to(device, non_blocking=True)
                xs_img_raw = xs_img

                if has_paired_loss or use_ax_cons:
                    if aa_frozen is not None and np.random.rand() < 0.75:
                        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
                            xs_img = aa_frozen(xs_img)

                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        ys_img_hat = model(xs_img)
                        loss, logs = loss_fn(ys_img_hat, ys_img)

                    if use_ax_cons:
                        l_ax = physics_cycle_loss(
                            ys_img_hat, xs_img_raw, blur_kernel_dev, slice_separation, physics_cfg.interp_order
                        )
                        loss = loss + loss_cfg.lambda_ax_cons * l_ax
                        logs["ax_cons"] = float(l_ax.detach().item())
                else:
                    loss = torch.zeros((), device=device, dtype=torch.float32)
                    logs = {}

                if use_tp_branch and tp_sampler is not None:
                    tp_raw = tp_sampler.sample(tp_bs)
                    tp_in = tp_raw
                    if aa_frozen is not None:
                        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
                            tp_in = aa_frozen(tp_raw)
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        tp_sr = model(tp_in)
                    if loss_cfg.lambda_tp_cons > 0.0:
                        l_tp_cons = physics_cycle_loss(
                            tp_sr, tp_raw, blur_kernel_dev, slice_separation, physics_cfg.interp_order
                        )
                        loss = loss + loss_cfg.lambda_tp_cons * l_tp_cons
                        logs["tp_cons"] = float(l_tp_cons.detach().item())
                    if loss_cfg.lambda_tp_s2 > 0.0 and dir_s2_loss is not None:
                        l_tp_s2 = dir_s2_loss(tp_sr, ys_img)
                        loss = loss + loss_cfg.lambda_tp_s2 * l_tp_s2
                        logs["tp_s2"] = float(l_tp_s2.detach().item())
                    logs["total"] = float(loss.detach().item())

            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scheduler is not None and (not use_amp or scaler.get_scale() >= scale_before):
                scheduler.step()

            if step_idx % max(1, train_cfg.log_interval) == 0 or step_idx == n_steps - 1:
                pbar.set_postfix({k: f"{v:.4f}" for k, v in logs.items()})

        ckpt_path = weight_dir / f"{stage}_best_weights.pt"
        torch.save(
            {
                "format": "nextrt_smore_v1",
                "stage": stage,
                "model": model.state_dict(),
                "model_cfg": dataclasses.asdict(model_cfg),
                "n_lbl_classes": n_lbl_classes,
                "label_map": label_map,
                "scale": model_scale,
                "output_grid": output_grid,
                "slice_separation": slice_separation,
                "blur_kernel": blur_kernel.detach().cpu().numpy(),
            },
            str(ckpt_path),
        )
        np.save(str(weight_dir / "blur_kernel.npy"), blur_kernel.detach().cpu().squeeze().numpy())

        trained_models[stage] = model.eval()
        timings[stage] = time.time() - st

    return trained_models, timings
