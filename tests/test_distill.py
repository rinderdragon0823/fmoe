"""Unit tests for the batched distillation helpers (no GPU/model needed)."""

from __future__ import annotations

import math

import pytest

from dense2moe import distill


def test_parse_token_spec_weights_are_normalised():
    spec = distill.parse_token_spec("a.npy|0.6, b.npy|0.4")
    assert [p for p, _ in spec] == ["a.npy", "b.npy"]
    assert spec[0][1] == pytest.approx(0.6)
    assert spec[1][1] == pytest.approx(0.4)


def test_parse_token_spec_accepts_pairs_and_defaults_to_one():
    spec = distill.parse_token_spec([("x.npy", 2.0), ("y.npy", 2.0)])
    assert spec[0][1] == pytest.approx(0.5)
    assert spec[1][1] == pytest.approx(0.5)
    spec = distill.parse_token_spec("only.npy")
    assert spec == [("only.npy", 1.0)]


def test_parse_token_spec_rejects_zero_weights():
    with pytest.raises(ValueError):
        distill.parse_token_spec("a.npy|0,b.npy|0")


def test_lr_multiplier_warmup_and_min_ratio():
    assert distill.lr_multiplier(0, steps=100, warmup=10) == pytest.approx(0.1)
    assert distill.lr_multiplier(9, steps=100, warmup=10) == pytest.approx(1.0)
    assert distill.lr_multiplier(10, steps=100, warmup=10) == pytest.approx(1.0)
    end = distill.lr_multiplier(100, steps=100, warmup=10, min_ratio=0.1)
    assert end == pytest.approx(0.1)
    mid = distill.lr_multiplier(50, steps=100, warmup=10)
    assert 0.1 < mid < 1.0
    # must be monotonically decreasing after warmup (a multiplier, not a rate)
    vals = [distill.lr_multiplier(s, 100, 10) for s in range(10, 101)]
    assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:]))


def test_forward_logits_requires_torch_when_missing(monkeypatch):
    # only meaningful on torch-less installs; on torch installs this is a no-op
    if distill.torch is not None:
        pytest.skip("torch is installed in this environment")
    monkeypatch.setattr(distill, "torch", None)
    with pytest.raises(ImportError):
        distill.forward_logits(None, None)


class _FakeTeacher:
    class _Mlp:
        def __init__(self, is_moe):
            self.is_moe = is_moe

    class _Layer:
        def __init__(self, is_moe):
            self.mlp = _FakeTeacher._Mlp(is_moe)

    def __init__(self, is_moe):
        self.layers = [_FakeTeacher._Layer(is_moe)]


def test_teacher_logits_dispatches_on_model_kind(monkeypatch):
    """Original dense model and converted MoE dir teachers take different paths."""
    from dense2moe import distill_moe, forward

    sentinel_dense = object()
    sentinel_moe = object()
    monkeypatch.setattr(distill_moe, "_dense_logits_torch",
                        lambda model, ids: sentinel_dense)
    monkeypatch.setattr(distill, "forward_logits",
                        lambda model, ids, experts=None: sentinel_moe)
    assert distill_moe.teacher_logits(_FakeTeacher(False), None) is sentinel_dense
    assert distill_moe.teacher_logits(_FakeTeacher(True), None) is sentinel_moe


def test_write_sparse_dir_refuses_existing_output(tmp_path):
    """materialize-sparse must not delete an existing --out directory by accident."""
    from dense2moe import distill_moe

    out = tmp_path / "hf"
    out.mkdir()
    (out / "keep.txt").write_text("do not delete", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        distill_moe.write_sparse_dir(str(tmp_path / "base"), str(tmp_path / "x.npz"),
                                     str(out), k=7)
    assert (out / "keep.txt").read_text(encoding="utf-8") == "do not delete"

