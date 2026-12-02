"""Tests for activation-aware expert folding and patch application."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from dense2moe import fold as fold_mod
from dense2moe import oracle, patch_apply, st_io, surgery


@pytest.fixture(scope="module")
def tiny_moe(tmp_path_factory):
    """A converted 2-layer / 4-expert model built from the bundled generator."""
    out = tmp_path_factory.mktemp("tiny")
    dense = out / "dense"
    moe = out / "moe"
    from examples.make_tiny_dense import main as make_dense

    assert make_dense([str(dense), "--layers", "2"]) in (0, None)
    from dense2moe.__main__ import main as cli_main

    assert cli_main(["convert", "--src", str(dense), "--out", str(moe),
                     "--experts", "4", "--top-k", "4", "--force"]) == 0
    return str(moe)


def test_fold_writes_k_experts_and_config(tiny_moe, tmp_path):
    out = tmp_path / "folded"
    res = fold_mod.fold_dir(tiny_moe, str(out), keep=2, allow_synthetic=True,
                            tokens=128, force=True)
    assert res["keep"] == 2
    assert len(res["layers"]) == 2
    for rep in res["layers"]:
        assert rep["K"] == 2
        assert rep["E"] == 4
        assert 0.0 <= rep["folded_rel_error"] <= 10.0

    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["num_local_experts"] == 2
    assert cfg["num_experts_per_tok"] == 2

    files, ordered, shards = surgery.discover(str(out))
    names = [n for f in files for n in ordered[f]]
    experts = {int(n.split(".experts.")[1].split(".")[0])
               for n in names if ".mlp.experts." in n}
    assert experts == {0, 1}


def test_fold_is_unscaled_by_default(tiny_moe, tmp_path):
    out = tmp_path / "folded"
    fold_mod.fold_dir(tiny_moe, str(out), keep=2, allow_synthetic=True,
                      tokens=64, force=True)
    bundle = oracle.load_layer(str(out), 0)
    h = np.random.default_rng(0).normal(size=(8, bundle.H)).astype(np.float32)
    y_sum = np.zeros((8, bundle.H), dtype=np.float64)
    for w in bundle.experts:
        from dense2moe import refmlp
        y_sum += refmlp.mlp_forward(w, h, act=bundle.act, gate=bundle.gate)
    # unscaled fold keeps the K experts summing to (approximately) the dense FFN,
    # so the checkpoint's own reassembled dense matches that sum
    y_dense = oracle.dense_output(bundle, h)
    rel = float(np.linalg.norm(y_sum - y_dense) / np.linalg.norm(y_dense))
    assert rel < 1e-4


def test_apply_patches_roundtrip(tiny_moe, tmp_path):
    folded = tmp_path / "folded"
    fold_mod.fold_dir(tiny_moe, str(folded), keep=2, allow_synthetic=True,
                      tokens=64, force=True)
    files, ordered, shards = surgery.discover(str(folded))
    target = next(n for f in files for n in ordered[f] if ".mlp.experts.0.up_proj.weight" in n)
    patch_dir = tmp_path / "patch"
    patch_dir.mkdir()
    arr = np.full((1, 1), 1.0, dtype=np.float32)
    st_io.write_file(str(patch_dir / "fmoe_trained.layer0.safetensors"),
                     {target: arr})

    res = patch_apply.apply_patches(str(folded), str(patch_dir))
    assert res["applied"] == 1
    assert res["unmatched_patches"] == []

    files, ordered, shards = surgery.discover(str(folded))
    where = {n: shards[f] for f in files for n in ordered[f]}
    assert np.asarray(where[target].get(target)).shape == (1, 1)


def test_apply_patches_reports_unmatched(tiny_moe, tmp_path):
    folded = tmp_path / "folded"
    fold_mod.fold_dir(tiny_moe, str(folded), keep=2, allow_synthetic=True,
                      tokens=64, force=True)
    patch_dir = tmp_path / "patch"
    patch_dir.mkdir()
    st_io.write_file(str(patch_dir / "fmoe_trained.layer9.safetensors"),
                     {"model.layers.9.mlp.experts.0.up_proj.weight":
                      np.zeros((2, 2), dtype=np.float32)})
    res = patch_apply.apply_patches(str(folded), str(patch_dir))
    assert res["applied"] == 0
    assert res["unmatched_patches"]


def test_fold_prefers_fold_over_naive(tiny_moe, tmp_path):
    """On structured weights the fold must beat plain top-k selection."""
    out = tmp_path / "folded"
    res = fold_mod.fold_dir(tiny_moe, str(out), keep=2, allow_synthetic=True,
                            tokens=512, force=True)
    assert res["mean_folded_rel_error"] <= res["mean_naive_rel_error"] + 1e-3


def test_fold_distributed_runs_and_writes_k_experts(tiny_moe, tmp_path):
    """--method distributed: exhaustive subset search + joint least squares."""
    out = tmp_path / "folded_dist"
    res = fold_mod.fold_dir(tiny_moe, str(out), keep=2, allow_synthetic=True,
                            tokens=192, force=True, method="distributed",
                            max_fit=128, max_guard=48, max_eval=48)
    assert res["method"] == "distributed"
    assert res["keep"] == 2
    assert len(res["layers"]) == 2
    for rep in res["layers"]:
        assert rep["K"] == 2
        assert "subset" in rep and len(rep["subset"]) == 2
        assert 0.0 <= rep["folded_rel_error"] <= 10.0
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["num_local_experts"] == 2
    assert cfg["num_experts_per_tok"] == 2
    files, ordered, shards = surgery.discover(str(out))
    names = [n for f in files for n in ordered[f]]
    experts = {int(n.split(".experts.")[1].split(".")[0])
               for n in names if ".mlp.experts." in n}
    assert experts == {0, 1}


def test_fold_layer_distributed_rejects_bad_method():
    with pytest.raises(ValueError):
        fold_mod.fold_layer(None, None, 2, method="bogus")

