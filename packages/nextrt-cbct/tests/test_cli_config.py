"""Config round-trip and CLI wiring: cheap tests that catch import/typos early."""

import dataclasses
import os

import pytest
import yaml

from nextrt.cbct.cli import COMMANDS, build_parser
from nextrt.cbct.config import Config


def test_default_config_roundtrips_through_yaml():
    cfg = Config()
    restored = Config.from_dict(yaml.safe_load(cfg.to_yaml()))
    assert restored == cfg


def test_yaml_overrides_are_typed_and_validated(tmp_path):
    p = tmp_path / "exp.yaml"
    p.write_text(yaml.safe_dump({
        "data": {"root": "/tmp/x", "hu_clip": [-500.0, 1500.0],
                 "anatomies": ["AB"]},
        "train": {"patch": 96, "batch_size": 2, "amp": False},
        "loss": {"lambda_ngf": 0},
    }))
    cfg = Config.from_yaml(str(p))
    assert cfg.data.hu_clip == (-500.0, 1500.0)
    assert cfg.data.anatomies == ("AB",)
    assert cfg.train.patch == 96 and cfg.train.amp is False
    assert cfg.loss.lambda_ngf == 0.0
    assert cfg.train.batch_size == 2


def test_unknown_key_fails_loudly(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"train": {"pathc": 96}}))
    with pytest.raises(KeyError) as e:
        Config.from_yaml(str(p))
    assert "pathc" in str(e.value)


def test_cache_paths_resolve_absolute_and_relative(tmp_path):
    cfg = Config()
    cfg.data.root = str(tmp_path / "Task2")
    cfg.data.cache_dir = "nextrt_cache"
    assert cfg.cache_root == str(tmp_path / "Task2" / "nextrt_cache")
    assert cfg.manifest_path.endswith("manifest.json")
    cfg.data.cache_dir = "/elsewhere/cache"
    assert cfg.cache_root == "/elsewhere/cache"


def test_shipped_configs_parse(tmp_path):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("smoke.yaml", "rrdb2d_abthhn.yaml"):
        path = os.path.join(repo, "configs", name)
        cfg = Config.from_yaml(path)
        assert cfg.model.name == "rrdb2d"
        assert cfg.train.patch > 0
        assert isinstance(cfg.data.hu_clip, tuple) and len(cfg.data.hu_clip) == 2


def test_cli_exposes_every_command():
    ap = build_parser()
    ns = ap.parse_args(["manifest", "-c", "x.yaml"])
    assert ns.command in COMMANDS
    for cmd in ("prepare", "train", "validate", "export", "benchmark"):
        assert cmd in COMMANDS
    ns = ap.parse_args(["validate", "-c", "x.yaml", "--ckpt", "m.pt",
                        "--split", "test"])
    assert ns.split == "test" and ns.ckpt == "m.pt"
