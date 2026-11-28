"""A small, dependency-free reader for HuggingFace ``tokenizer.json``.

`train.py` accepts text (`--text-corpus`) as a convenience next to cached
activations (`--hidden-dir`).  Turning text into token ids normally needs
`tokenizers`/`transformers`; this module implements just enough of the format in
pure Python so the training entry point stays installable with numpy alone:

* ``model.type == "BPE"``      - vocab + merges, with ``ByteLevel`` or
  ``Metaspace`` pre-tokenisation.
* ``model.type == "Unigram"``  - vocab pieces + scores, Viterbi segmentation
  (this is what sentencepiece emits).
* `added_tokens` are matched literally (longest first) before the model runs.

What this is **not**: a bit-compatible clone of the HF fast tokenizer.  The
normalizer (NFKC, lower-casing) is ignored, the ByteLevel pre-tokenizer regex is
approximated with an ASCII/unicode-character-class pattern, `ignore_merges`,
`unicodedata`-based cleanup and the full `pre_tokenizer` chain are not
implemented.  Token counts therefore differ slightly from the reference
tokenizer.  Because these ids are only used to pick *which* hidden states to
train on (and because the embedding-proxy path is already approximate), that is
acceptable and is stated in the docs; for exact work pass pre-tokenized
``--tokens`` produced by the real tokenizer.

Unknown characters fall back to ``<0xXX>`` byte tokens when the vocab has them,
otherwise to the model's unk id.
"""

from __future__ import annotations

import json
import os
import re

__all__ = ["TokenizerLite", "load_tokenizer", "bytes_to_unicode", "TokenizerError"]


class TokenizerError(ValueError):
    """Raised when tokenizer.json cannot be understood."""


# --------------------------------------------------------------------------- #
# GPT-2 byte <-> unicode mapping (the canonical table, not an approximation)
# --------------------------------------------------------------------------- #

def bytes_to_unicode() -> dict:
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER = bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# Deliberately conservative: this is the GPT-2 shape, with \p{L}/\p{N} replaced
# by explicit classes because Python's `re` has no unicode property support.
_PRETOKEN_RE = re.compile(
    r"'(?:s|t|re|ve|m|ll|d)"
    r"| ?[^\W\d_]+"
    r"| ?\d+"
    r"| ?[^\s\w]+"
    r"|\s+",
    re.UNICODE,
)

_UNK_CANDIDATES = ("<unk>", "[UNK]", "<|unk|>", "<unk>")


def _iter_nodes(node):
    """Yield every dict in a (possibly nested) pre_tokenizer spec."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _iter_nodes(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _iter_nodes(value)


class TokenizerLite:
    """``tokenizer.json`` -> ``encode(text) -> list[int]``."""

    def __init__(self, *, kind: str, vocab: dict, scores: dict | None = None,
                 merges: list | None = None, added: list | None = None,
                 byte_fallback: bool = False, pre_tokenizer=None,
                 source: str = "<memory>"):
        self.kind = kind
        self.vocab = dict(vocab)                 # piece -> id
        self.scores = dict(scores or {})         # piece -> log prob (Unigram)
        self.merges = list(merges or [])
        self.added = list(added or [])
        self.byte_fallback = bool(byte_fallback)
        self.source = source

        self.id_to_piece = {i: p for p, i in self.vocab.items()}
        self.unk_id = self._find_unk(added)
        self.max_piece = max((len(p) for p in self.vocab), default=1)

        self.merge_rank = {}
        for i, pair in enumerate(self.merges):
            if isinstance(pair, str):
                a, _, b = pair.partition(" ")
            else:
                a, b = str(pair[0]), str(pair[1])
            self.merge_rank.setdefault((a, b), i)

        nodes = list(_iter_nodes(pre_tokenizer))
        types = {str(n.get("type")) for n in nodes}
        self.byte_level = "ByteLevel" in types
        self.metaspace = next((n for n in nodes if str(n.get("type")) == "Metaspace"), None)
        self.replacement = (str((self.metaspace or {}).get("replacement")) or "\u2581")
        self.prefix_space = bool((self.metaspace or {}).get("add_prefix_space", True))
        if not self.byte_level and not self.metaspace and self.kind == "BPE":
            # No pre-tokenizer: still split on whitespace so BPE does not merge
            # across word boundaries.
            self.prefix_space = False

        self._added_ids = {a["content"]: a["id"] for a in self.added}
        if self.added:
            pattern = "|".join(re.escape(c) for c in
                               sorted(self._added_ids, key=len, reverse=True))
            self._added_re = re.compile(pattern)
        else:
            self._added_re = None

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #

    def _find_unk(self, added):
        for cand in _UNK_CANDIDATES:
            if cand in self.vocab:
                return self.vocab[cand]
        for a in added or []:
            if a.get("special") and str(a.get("content", "")).lower() in ("<unk>", "[unk]"):
                return int(a["id"])
        return 0

    @classmethod
    def from_dict(cls, raw: dict, source: str = "<memory>") -> "TokenizerLite":
        if not isinstance(raw, dict):
            raise TokenizerError(f"{source}: tokenizer.json is not an object")
        model = raw.get("model") or {}
        kind = str(model.get("type") or "").lower()
        if kind == "bpe":
            vocab = model.get("vocab") or {}
            if not isinstance(vocab, dict):
                raise TokenizerError(f"{source}: BPE model.vocab must be a mapping")
            merges = model.get("merges") or []
            if isinstance(merges, dict):
                merges = [f"{a} {b}" for a, b in merges.items()]
            added = [a for a in (raw.get("added_tokens") or [])
                     if isinstance(a, dict) and "content" in a and "id" in a]
            # ByteLevel BPE keeps byte tokens as ordinary vocab entries; an
            # explicit byte_fallback is a Unigram/sentencepiece concept.
            return cls(kind="bpe", vocab={str(k): int(v) for k, v in vocab.items()},
                       merges=merges, added=added,
                       byte_fallback=bool(model.get("byte_fallback", False)),
                       pre_tokenizer=raw.get("pre_tokenizer"), source=source)
        if kind == "unigram":
            vocab = model.get("vocab") or []
            if isinstance(vocab, dict):
                vocab = [[p, s] for p, s in vocab.items()]
            table, scores = {}, {}
            for entry in vocab:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    table[str(entry[0])] = len(table)
                    scores[str(entry[0])] = float(entry[1])
                elif isinstance(entry, str):
                    table[entry] = len(table)
                    scores[entry] = 0.0
            added = [a for a in (raw.get("added_tokens") or [])
                     if isinstance(a, dict) and "content" in a and "id" in a]
            # Unigram ids in tokenizer.json are explicit; rebuild from order.
            return cls(kind="unigram", vocab=table, scores=scores, added=added,
                       byte_fallback=bool(model.get("byte_fallback", True)),
                       pre_tokenizer=raw.get("pre_tokenizer"), source=source)
        raise TokenizerError(
            f"{source}: unsupported model.type {model.get('type')!r}; "
            "tokenizer_lite supports 'BPE' and 'Unigram'. Pass --tokens instead."
        )

    @classmethod
    def from_file(cls, path) -> "TokenizerLite":
        with open(str(path), "r", encoding="utf-8-sig") as f:
            raw = json.load(f)
        return cls.from_dict(raw, source=os.path.abspath(str(path)))

    # ------------------------------------------------------------------ #
    # encode
    # ------------------------------------------------------------------ #

    def encode(self, text: str) -> list:
        text = str(text)
        if not text:
            return []
        out = []
        pos = 0
        if self._added_re is not None:
            for m in self._added_re.finditer(text):
                if m.start() > pos:
                    out.extend(self._encode_plain(text[pos:m.start()]))
                out.append(int(self._added_ids[m.group(0)]))
                pos = m.end()
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    __call__ = encode

    def _encode_plain(self, text: str) -> list:
        if not text:
            return []
        if self.kind == "unigram":
            return self._unigram(text)
        return self._bpe(text)

    # ---- BPE ---------------------------------------------------------- #

    def _pretokenize(self, text: str) -> list:
        if self.byte_level:
            return _PRETOKEN_RE.findall(text)
        if self.metaspace is not None:
            body = text.replace(" ", self.replacement)
            if self.prefix_space and not body.startswith(self.replacement):
                body = self.replacement + body
            parts = body.split(self.replacement)
            out = []
            for i, p in enumerate(parts):
                if i == 0 and p == "":
                    continue
                out.append(self.replacement + p if p else self.replacement)
            return out
        return [p for p in re.split(r"\s+", text) if p]

    def _encode_piece(self, piece: str) -> list:
        if self.byte_level:
            syms = [_BYTE_ENCODER[b] for b in piece.encode("utf-8")]
        else:
            syms = list(piece)
        syms = self._merge(syms)
        ids = []
        for s in syms:
            tid = self.vocab.get(s)
            if tid is not None:
                ids.append(tid)
                continue
            ids.extend(self._fallback(s))
        return ids

    def _merge(self, syms: list) -> list:
        if len(syms) < 2 or not self.merge_rank:
            return syms
        while len(syms) > 1:
            best = None
            best_rank = None
            for i in range(len(syms) - 1):
                r = self.merge_rank.get((syms[i], syms[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            syms = syms[:best] + [syms[best] + syms[best + 1]] + syms[best + 2:]
        return syms

    def _bpe(self, text: str) -> list:
        ids = []
        for pt in self._pretokenize(text):
            ids.extend(self._encode_piece(pt))
        return ids

    # ---- Unigram ------------------------------------------------------ #

    def _unigram(self, text: str) -> list:
        body = text.replace(" ", self.replacement)
        if self.prefix_space and not body.startswith(self.replacement):
            body = self.replacement + body
        n = len(body)
        neg_inf = float("-inf")
        best = [neg_inf] * (n + 1)
        back = [(-1, None)] * (n + 1)
        best[0] = 0.0
        max_piece = max(1, self.max_piece)
        for i in range(1, n + 1):
            lo = max(0, i - max_piece)
            for start in range(i - 1, lo - 1, -1):
                if best[start] == neg_inf:
                    continue
                piece = body[start:i]
                score = self.scores.get(piece)
                if score is None:
                    continue
                cand = best[start] + score
                if cand > best[i]:
                    best[i] = cand
                    back[i] = (start, piece)
        # Unresolved spans become unk (or byte fallback tokens).
        ids = []
        i = n
        spans = []
        while i > 0:
            start, piece = back[i]
            if start < 0:
                start, piece = i - 1, None
            spans.append((start, i, piece))
            i = start
        for start, end, piece in reversed(spans):
            if piece is None:
                for ch in body[start:end]:
                    ids.extend(self._fallback(ch))
            else:
                ids.append(self.vocab[piece])
        return ids

    def _fallback(self, symbol: str) -> list:
        if self.byte_fallback:
            out = []
            for b in symbol.encode("utf-8"):
                tok = self.vocab.get(f"<0x{b:02X}>")
                out.append(int(tok) if tok is not None else self.unk_id)
            return out
        return [self.unk_id]

    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"TokenizerLite(kind={self.kind!r}, vocab={len(self.vocab)}, "
                f"merges={len(self.merges)}, byte_level={self.byte_level}, "
                f"source={self.source!r})")


def load_tokenizer(path_or_dir) -> TokenizerLite:
    """Load ``tokenizer.json`` from a file or a checkpoint directory."""
    p = str(path_or_dir)
    if os.path.isdir(p):
        p = os.path.join(p, "tokenizer.json")
    if not os.path.isfile(p):
        raise TokenizerError(
            f"no tokenizer.json at {p}; pass --tokens (pre-tokenized ids) instead"
        )
    return TokenizerLite.from_file(p)
