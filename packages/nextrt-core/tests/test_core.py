"""Tests for `nextrt-core` unified CLI router and LaTIM-SNAP model card specs."""

import json

from nextrt.core.cli import main as nextrt_main
from nextrt.core.spec import write_onnx_i2i_spec, write_smore_spec


def test_nextrt_info_and_help():
    assert nextrt_main(["--help"]) == 0
    assert nextrt_main(["info"]) == 0
    assert nextrt_main(["smore", "--help"]) == 0


def test_write_onnx_i2i_spec(tmp_path):
    p = tmp_path / "cbct2ct.json"
    write_onnx_i2i_spec(
        str(p),
        model_id="cbct2ct_rrdb",
        name="CBCT to CT (RRDB 2D)",
        onnx_filename="/some/dir/cbct2ct_rrdb.onnx",
        hu_clip=(-1000.0, 3000.0),
    )
    data = json.loads(p.read_text())
    assert data["framework"] == "onnx"
    assert data["suite"] == "nextrt-cbct"
    assert data["model"]["onnx_path"] == "cbct2ct_rrdb.onnx"
    assert data["spatial"]["changes_geometry"] is False


def test_write_smore_spec(tmp_path):
    p = tmp_path / "smore_mri.json"
    write_smore_spec(
        str(p),
        model_id="smore_abdo_mri",
        name="Abdominal MRI 3mm->1.25mm SR",
        weight_dir_rel="smore_abdo_mri",
        backbone="nafnet",
        pipeline="aa_sr",
        trained_slice_separation=2.4,
        dc_iters=5,
    )
    data = json.loads(p.read_text())
    assert data["framework"] == "nextrt_smore"
    assert data["suite"] == "nextrt-smore"
    assert data["spatial"]["changes_geometry"] is True
    assert data["model"]["weight_dir"] == "smore_abdo_mri"
    assert data["postprocessing"]["dc_iters"] == 5
