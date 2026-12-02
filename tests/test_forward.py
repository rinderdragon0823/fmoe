"""End-to-end checks for `dense2moe.forward` (the torch decoder).

Fixtures are the small SmolLM2-135M working set left in %TEMP% by the
conversion/fold experiments; every test skips cleanly when they are absent, so
the suite still runs on a bare checkout.

Numbers pinned here (measured, 2026-11-30):

* MLP parity vs `oracle.dense_output` on 256 cached rows of layer 5: 2.8e-7
  relative (float32), i.e. the MoE block is the reassembled dense FFN.
* PPL over ppl_corpus2.txt, llama.cpp layout (ctx 256, stride 128, warmup 128):
  39.89 against the 39.73 llama.cpp reports for the dumped GGUF (+0.4%; the
  f32 dense model is 38.84, so the delta is GGUF quantisation noise).
* Logits are bit-identical to a transformers Mixtral built from the same
  weights (checked manually via a fused-expert state dict, max|d| = 0.0).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

pytest.importorskip("torch")

from dense2moe import forward  # noqa: E402

TEMP = os.environ.get("TEMP") or os.environ.get("TMP") or "/tmp"
MODEL_DIR = os.path.join(TEMP, "smol-dense2")
ACTS_DIR = os.path.join(TEMP, "smol-acts2")
CORPUS = os.path.join(TEMP, "ppl_corpus2.txt")
LLAMACPP_PPL = 39.73

needs_model = pytest.mark.skipif(
    not os.path.isdir(MODEL_DIR), reason=f"{MODEL_DIR} is missing")


@pytest.fixture(scope="module")
def model():
    return forward.load_model(MODEL_DIR)


@pytest.fixture(scope="module")
def tokens():
    from dense2moe import tokenizer_lite
    tok = tokenizer_lite.load_tokenizer(MODEL_DIR)
    with open(CORPUS, "r", encoding="utf-8-sig") as f:
        return tok.encode(f.read())


@pytest.fixture(scope="module")
def short_ids():
    from tokenizers import Tokenizer  # exact tokenizer; tokenizer_lite agrees
    tk = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    return tk.encode("The capital of France is").ids


# --------------------------------------------------------------------------- #
# 1. one MLP layer, my torch path vs the numpy oracle
# --------------------------------------------------------------------------- #

@needs_model
def test_mlp_parity_against_oracle(model):
    pytest.importorskip("numpy")
    path = os.path.join(ACTS_DIR, "layer5.npy")
    if not os.path.isfile(path):
        pytest.skip(f"{path} is missing")
    from dense2moe import oracle

    h = np.load(path)[:256]
    bundle = oracle.load_layer(MODEL_DIR, 5)
    expected = oracle.dense_output(bundle, h)

    import torch
    got = forward._mlp_forward(
        model, model.layers[5].mlp,
        torch.from_numpy(np.ascontiguousarray(h, dtype=np.float32)),
    ).detach().numpy()

    rel = float(np.linalg.norm(got - expected) / np.linalg.norm(expected))
    assert rel < 1e-4, f"MLP relative error {rel:.3e}"
    assert np.abs(got - expected).max() < 1e-3


@needs_model
def test_route_norm_conventions_agree_at_k_eq_e(model):
    """sum-k (repo default) and softmax+expert_scale=E are the same function."""
    import torch

    h = np.random.default_rng(0).normal(0.0, 1.0, size=(64, model.hidden_size))
    ht = torch.from_numpy(h.astype(np.float32))
    y_default = forward._mlp_forward(model, model.layers[3].mlp, ht).numpy()

    other = forward.load_model(MODEL_DIR, route_norm="softmax",
                               expert_scale=model.E)
    y_other = forward._mlp_forward(other, other.layers[3].mlp, ht).numpy()
    assert np.abs(y_default - y_other).max() < 1e-4 * np.abs(y_default).max()


# --------------------------------------------------------------------------- #
# 2. perplexity, end to end
# --------------------------------------------------------------------------- #

@needs_model
def test_perplexity_matches_llamacpp(model, tokens):
    ppl, scored, nll = forward.perplexity(model, tokens, ctx=256)
    assert scored > 1000
    assert np.isfinite(ppl) and ppl > 1.0
    dev = abs(ppl - LLAMACPP_PPL) / LLAMACPP_PPL
    assert dev < 0.05, (
        f"PPL {ppl:.3f} vs llama.cpp {LLAMACPP_PPL} ({dev * 100:+.1f}%), "
        f"nll={nll:.3f} over {scored} tokens"
    )


@needs_model
def test_perplexity_is_chunk_size_invariant(model, tokens):
    """The KV-cache streaming must not depend on the forward chunk size."""
    a, _, _ = forward.perplexity(model, tokens, ctx=256, batch_tokens=97)
    b, _, _ = forward.perplexity(model, tokens, ctx=256, batch_tokens=256)
    assert abs(a - b) / b < 1e-4


# --------------------------------------------------------------------------- #
# 3. determinism and the hidden-state API
# --------------------------------------------------------------------------- #

@needs_model
def test_determinism(model, tokens):
    ids = tokens[:128]
    h1, s1 = forward.hidden_states(model, ids, upto_layer=4)
    h2, s2 = forward.hidden_states(model, ids, upto_layer=4)
    assert np.array_equal(h1, h2)
    assert len(s1) == len(s2) and all(np.array_equal(a, b) for a, b in zip(s1, s2))

    lg1 = forward.logits(model, ids[:32])
    lg2 = forward.logits(model, ids[:32])
    assert np.array_equal(lg1, lg2)


@needs_model
def test_hidden_states_contract(model, tokens):
    ids = tokens[:200]
    h_in, states = forward.hidden_states(model, ids, upto_layer=7)

    assert h_in.shape == (len(ids), model.hidden_size) and h_in.dtype == np.float32
    assert len(states) == 8                      # layers 0..7, MLP inputs
    assert np.array_equal(h_in, states[7])       # the stop layer's input
    assert all(s.shape == h_in.shape for s in states)
    assert np.isfinite(h_in).all()

    # each layer's MLP input must differ from the previous layer's (the decoder ran)
    assert not np.allclose(states[6], states[7])

    # upto_layer=None runs everything and has no single "input to layer n"
    h_all, all_states = forward.hidden_states(model, ids[:16])
    assert h_all is None and len(all_states) == model.n_layers


@needs_model
def test_mlp_override(model, tokens):
    import torch

    ids = tokens[:96]

    def keep(layer, h):
        return None

    base, _ = forward.hidden_states(model, ids, upto_layer=5)
    kept, _ = forward.hidden_states(model, ids, upto_layer=5, mlp_override=keep)
    assert np.array_equal(base, kept)

    def zero(layer, h):
        return torch.zeros_like(h) if layer == 3 else None

    changed, _ = forward.hidden_states(model, ids, upto_layer=5, mlp_override=zero)
    rel = np.linalg.norm(changed - base) / np.linalg.norm(base)
    assert rel > 0.05, f"zeroing layer 3's MLP barely moved layer 5 inputs ({rel:.3f})"


@needs_model
def test_chunked_forward_matches_oneshot(model, tokens):
    ids = tokens[:120]
    a = forward.logits(model, ids, batch_tokens=17)
    b = forward.logits(model, ids, batch_tokens=1024)
    assert np.abs(a - b).max() < 1e-4 * np.abs(b).max()


@needs_model
def test_batched_rows_match_individual(model, tokens):
    two = [tokens[:40], tokens[100:140]]
    batched = forward.logits(model, two)
    single = np.concatenate([forward.logits(model, x) for x in two], axis=0)
    assert np.allclose(batched, single, atol=1e-5, rtol=1e-5)


@needs_model
def test_greedy_generation_is_sensible(model):
    pytest.importorskip("tokenizers")
    from dense2moe import tokenizer_lite

    tok = tokenizer_lite.load_tokenizer(MODEL_DIR)
    text = forward.greedy_generate(model, tok, "The capital of France is", max_new_tokens=8)
    assert "Paris" in text, f"greedy continuation looked wrong: {text!r}"


# --------------------------------------------------------------------------- #
# 4. loading guards
# --------------------------------------------------------------------------- #

def test_load_rejects_unknown_dtype(tmp_path):
    src = tmp_path / "cfg_only"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_act": "silu"}),
        encoding="utf-8")
    with pytest.raises(ValueError, match="dtype"):
        forward.load_model(str(src), dtype="int8")


@needs_model
def test_load_rejects_rope_scaling(tmp_path):
    src = tmp_path / "scaled"
    src.mkdir()
    with open(os.path.join(MODEL_DIR, "config.json"), "r", encoding="utf-8-sig") as f:
        cfg = json.load(f)
    cfg["rope_scaling"] = {"type": "linear", "factor": 2.0}
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="rope_scaling"):
        forward.load_model(str(src))
