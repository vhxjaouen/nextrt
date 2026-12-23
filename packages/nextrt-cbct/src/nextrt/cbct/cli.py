"""``nextrt`` command line: manifest | prepare | train | validate | export | benchmark."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

from nextrt.cbct.config import Config


def _load_config(args: argparse.Namespace) -> Config:
    if not args.config:
        raise SystemExit("--config is required")
    return Config.from_yaml(args.config)


def cmd_manifest(args) -> int:
    from nextrt.cbct.data.manifest import build_manifest

    cfg = _load_config(args)
    if not cfg.data.root or not os.path.isdir(cfg.data.root):
        raise SystemExit(f"data.root is not a directory: {cfg.data.root!r}")
    man = build_manifest(cfg, force=args.force)
    print(f"manifest -> {cfg.manifest_path}")
    for anatomy, counts in sorted(man["counts"].items()):
        print(f"  {anatomy}: " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"  total used: {len(man['entries'])}")
    return 0


def cmd_prepare(args) -> int:
    from nextrt.cbct.data.prepare import prepare_all

    cfg = _load_config(args)
    prepare_all(cfg, workers=args.workers, force=args.force)
    return 0


def cmd_train(args) -> int:
    from nextrt.cbct.data.prepare import load_index
    from nextrt.cbct.train import train
    from nextrt.cbct.utils import resolve_device

    cfg = _load_config(args)
    index = load_index(cfg)
    device = resolve_device(args.device)

    validate_fn = None
    if not args.no_validate:
        from nextrt.cbct.validate import validate as _validate

        def validate_fn(model, epoch):
            return _validate(cfg, model, index, device, split="val",
                             limit_per_anatomy=args.val_limit
                             or cfg.train.val_subjects_per_anatomy,
                             verbose=False)
    train(cfg, workers=args.workers, resume=args.resume or cfg.train.resume,
          device_name=args.device, validate_fn=validate_fn)
    return 0


def cmd_validate(args) -> int:
    from nextrt.cbct.data.prepare import load_index
    from nextrt.cbct.export import load_generator
    from nextrt.cbct.utils import resolve_device
    from nextrt.cbct.validate import validate

    cfg = _load_config(args)
    index = load_index(cfg)
    device = resolve_device(args.device)
    model = load_generator(cfg, args.ckpt, use_ema=not args.no_ema).to(device)
    res = validate(cfg, model, index, device, split=args.split,
                   limit_per_anatomy=args.limit, save_nifti_dir=args.save_nifti,
                   verbose=True)
    print("\n== overall ==")
    for k, v in res["overall"].items():
        print(f"  {k:12s} {v}")
    for anatomy, m in sorted(res["per_anatomy"].items()):
        print(f"  {anatomy:6s} MAE={m['mae_hu']:.2f} HU  PSNR={m['psnr_hu']:.2f} dB")
    return 0


def cmd_train_ae(args) -> int:
    from nextrt.cbct.train_ae import train_ae

    cfg = _load_config(args)
    train_ae(cfg, out_path=args.out, workers=args.workers, device_name=args.device)
    return 0


def cmd_eval_ae(args) -> int:
    import torch

    from nextrt.cbct.data.prepare import load_index
    from nextrt.cbct.models.registry import build_generator
    from nextrt.cbct.train_ae import eval_ae
    from nextrt.cbct.utils import resolve_device

    cfg = _load_config(args)
    index = load_index(cfg)
    device = resolve_device(args.device)
    ae = build_generator(cfg).to(device)
    ck = torch.load(args.ckpt or cfg.ae.out_path, map_location="cpu",
                    weights_only=False)
    ae.load_state_dict(ck["state_dict"])
    ev = eval_ae(ae, cfg, index, device, n_slices=args.slices)
    print(f"AE {args.ckpt or cfg.ae.out_path}: recon MAE-HU={ev['mae_hu']:.1f}  "
          f"PSNR={ev['psnr']:.2f} dB  (n={ev['n']} val slices)")
    return 0


def cmd_export(args) -> int:
    from nextrt.cbct.export import export_onnx, write_spec

    cfg = _load_config(args)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                                   f"{args.id}.onnx")
    export_onnx(cfg, args.ckpt, out, use_ema=not args.no_ema)
    if args.spec:
        spec_path = os.path.join(os.path.dirname(os.path.abspath(out)),
                                 args.id + ".json")
        write_spec(cfg, spec_path, args.id, args.name or args.id)
        print(f"[export] {spec_path}")
    return 0


def cmd_benchmark(args) -> int:
    import time

    import torch

    from nextrt.cbct.losses import LossBundle
    from nextrt.cbct.models.registry import build_discriminator, build_generator
    from nextrt.cbct.utils import resolve_device

    cfg = _load_config(args)
    device = resolve_device(args.device)
    gen = build_generator(cfg).to(device)
    disc = build_discriminator(cfg).to(device)
    use_cl = bool(cfg.train.channels_last and device.type == "cuda")
    if use_cl:
        gen.to(memory_format=torch.channels_last)
        disc.to(memory_format=torch.channels_last)
    if cfg.train.compile and device.type == "cuda":
        gen = torch.compile(gen, mode=cfg.train.compile_mode,
                            fullgraph=cfg.train.compile_fullgraph,
                            dynamic=cfg.train.compile_dynamic)
        disc = torch.compile(disc, mode=cfg.train.compile_mode,
                             fullgraph=cfg.train.compile_fullgraph,
                             dynamic=cfg.train.compile_dynamic)
    opt = torch.optim.Adam(gen.parameters(), lr=1e-4)
    b, p = args.batch_size or cfg.train.batch_size, cfg.train.patch
    x = torch.randn(b, 1, p, p, device=device)
    y = torch.randn(b, 1, p, p, device=device)
    if use_cl:
        x = x.contiguous(memory_format=torch.channels_last)
        y = y.contiguous(memory_format=torch.channels_last)

    use_amp = cfg.train.amp and device.type == "cuda"
    dt = torch.bfloat16 if cfg.train.amp_dtype == "bfloat16" else torch.float16
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i in range(args.iters):
        with torch.autocast("cuda", dtype=dt, enabled=use_amp):
            fake = gen(x)
            g_loss, _ = LossBundle(cfg.loss).generator(fake, y, x, disc(fake))
            d_loss, _ = LossBundle(cfg.loss).discriminator(disc, y, fake)
        opt.zero_grad(set_to_none=True)
        (g_loss + d_loss).backward()
        opt.step()
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{args.iters} steps")
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_s = (time.time() - t0) / args.iters
    peak = (torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0)
    print(f"batch={b} patch={p} amp={use_amp}/{cfg.train.amp_dtype} "
          f"channels_last={use_cl} checkpoint_blocks={cfg.model.checkpoint_blocks}")
    print(f"  gen params   : {gen.num_parameters() / 1e6:.2f} M")
    print(f"  fwd+bwd step : {dt_s * 1e3:.1f} ms   ({b / dt_s:.1f} img/s)")
    print(f"  peak VRAM    : {peak:.2f} GB")
    return 0


COMMANDS = {
    "manifest": cmd_manifest,
    "prepare": cmd_prepare,
    "train": cmd_train,
    "validate": cmd_validate,
    "train-ae": cmd_train_ae,
    "eval-ae": cmd_eval_ae,
    "export": cmd_export,
    "benchmark": cmd_benchmark,
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="nextrt-cbct", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(name: str, help_text: str):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("-c", "--config", default="", help="experiment YAML")
        p.add_argument("--device", default="auto")
        return p

    p = common("manifest", "scan the dataset and write the frozen split")
    p.add_argument("--force", action="store_true")

    p = common("prepare", "build the float16 normalization cache")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    p.add_argument("--force", action="store_true")

    p = common("train", "train the model")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--resume", default="")
    p.add_argument("--no-validate", action="store_true")
    p.add_argument("--val-limit", type=int, default=0)

    p = common("validate", "score a checkpoint in HU space")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save-nifti", default="")
    p.add_argument("--no-ema", action="store_true")

    p = common("train-ae", "train the CT-domain autoencoder (perceptual loss)")
    p.add_argument("--out", default="")
    p.add_argument("--workers", type=int, default=None)

    p = common("eval-ae", "score a trained AE on held-out CT (recon MAE-HU/PSNR)")
    p.add_argument("--ckpt", default="")
    p.add_argument("--slices", type=int, default=8)

    p = common("export", "export a checkpoint to ONNX")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--id", default="model")
    p.add_argument("--name", default="")
    p.add_argument("--spec", action="store_true", help="also write the model card")
    p.add_argument("--no-ema", action="store_true")

    p = common("benchmark", "measure fwd/bwd time and peak VRAM")
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--iters", type=int, default=30)
    return ap


def main(argv: Optional[list] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
