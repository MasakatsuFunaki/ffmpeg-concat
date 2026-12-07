"""FFMS v2 binary container codec, shard manager, and C++-parity WordPiece tokenizer."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
from typing import Iterable, Sequence
import zlib

import numpy as np

FFMS_MAGIC = b"FFMS"
FFMS_VERSION = 2
EMBED_DIM = 512
HEADER_V2_STRUCT = struct.Struct("<4s11IQ2I16s")
assert HEADER_V2_STRUCT.size == 80

FLAG_UNCOMPRESSED = 0
FLAG_ZLIB = 1
DEFAULT_MAX_SHARD_BYTES = 40 * 1024 * 1024  # 40 MiB (41,943,040 B <= 42 MB)

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SPECIAL_TOKENS: tuple[str, ...] = ("[PAD]", "[UNK]", "[BOS]", "[EOS]")

ASCII_SPACE = frozenset(" \t\r\n\x0b\x0c")
ASCII_PUNCT = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


@dataclass(frozen=True)
class StrikeMambaConfig:
    """Hyperparameter header contract shared between StrikeMamba-XL and CUDA PTX loader."""

    d_model: int = 512
    embed_dim: int = EMBED_DIM
    n_heads: int = 8
    d_ff: int = 2048
    n_vis_layers: int = 12
    n_txt_layers: int = 6
    n_mamba_layers: int = 4
    vocab_size: int = 16384
    max_seq_len: int = 64

    def validate(self) -> None:
        if not (64 <= self.d_model <= 1024 and self.d_model % 16 == 0):
            raise ValueError(f"Invalid d_model={self.d_model}")
        if self.embed_dim != EMBED_DIM:
            raise ValueError(f"embed_dim={self.embed_dim} != {EMBED_DIM}")
        if self.n_heads < 1 or self.d_model != self.n_heads * 64:
            raise ValueError(f"d_model={self.d_model} must equal n_heads({self.n_heads}) * 64")
        if self.d_ff < 64 or self.d_ff % 16 != 0:
            raise ValueError(f"Invalid d_ff={self.d_ff}")
        if self.n_vis_layers < 1 or self.n_txt_layers < 1 or self.n_mamba_layers < 1:
            raise ValueError("Layer counts must be >= 1")
        if not (4 <= self.vocab_size <= 65536):
            raise ValueError(f"vocab_size={self.vocab_size} outside [4, 65536]")
        if not (8 <= self.max_seq_len <= 256):
            raise ValueError(f"max_seq_len={self.max_seq_len} outside [8, 256]")

    def canonical_tensor_specs(self) -> list[tuple[str, tuple[int, ...]]]:
        """Return exact ordered list of (name, shape) matching the FFMS v2 CUDA PTX loader."""
        d = self.d_model
        d_ff = self.d_ff
        d_in = 2 * d
        specs: list[tuple[str, tuple[int, ...]]] = [
            ("cls_strike", (d,)),
            ("cls_sem", (d,)),
            ("motion_proj.w", (d, 4)),
            ("motion_proj.b", (d,)),
            ("patch_proj.w", (d, 768)),
            ("patch_proj.b", (d,)),
            ("global_pos", (144, d)),
            ("fov_proj.w", (d, 768)),
            ("fov_proj.b", (d,)),
            ("fov_pos", (576, d)),
        ]
        for i in range(self.n_vis_layers):
            p = f"vis.{i}"
            specs.extend([
                (f"{p}.ln1.w", (d,)),
                (f"{p}.ln1.b", (d,)),
                (f"{p}.qkv.w", (3 * d, d)),
                (f"{p}.qkv.b", (3 * d,)),
                (f"{p}.out.w", (d, d)),
                (f"{p}.out.b", (d,)),
                (f"{p}.ln2.w", (d,)),
                (f"{p}.ln2.b", (d,)),
                (f"{p}.fc1.w", (d_ff, d)),
                (f"{p}.fc1.b", (d_ff,)),
                (f"{p}.fc2.w", (d, d_ff)),
                (f"{p}.fc2.b", (d,)),
            ])
        specs.extend([
            ("vis_final_ln.w", (d,)),
            ("vis_final_ln.b", (d,)),
            ("vis_sem_proj.w", (self.embed_dim, d)),
            ("tok_embed", (self.vocab_size, d)),
            ("txt_pos", (self.max_seq_len, d)),
        ])
        for i in range(self.n_txt_layers):
            p = f"txt.{i}"
            specs.extend([
                (f"{p}.ln1.w", (d,)),
                (f"{p}.ln1.b", (d,)),
                (f"{p}.qkv.w", (3 * d, d)),
                (f"{p}.qkv.b", (3 * d,)),
                (f"{p}.out.w", (d, d)),
                (f"{p}.out.b", (d,)),
                (f"{p}.ln2.w", (d,)),
                (f"{p}.ln2.b", (d,)),
                (f"{p}.fc1.w", (d_ff, d)),
                (f"{p}.fc1.b", (d_ff,)),
                (f"{p}.fc2.w", (d, d_ff)),
                (f"{p}.fc2.b", (d,)),
            ])
        specs.extend([
            ("txt_final_ln.w", (d,)),
            ("txt_final_ln.b", (d,)),
            ("txt_sem_proj.w", (self.embed_dim, d)),
            ("cross_q.w", (d, d)),
            ("cross_q.b", (d,)),
            ("cross_k.w", (d, d)),
            ("cross_k.b", (d,)),
            ("cross_v.w", (d, d)),
            ("cross_v.b", (d,)),
            ("cross_out.w", (d, d)),
            ("cross_out.b", (d,)),
            ("cross_score.w", (1, d)),
            ("cross_score.b", (1,)),
            ("delta_tau_proj.w", (d, 2)),
            ("delta_tau_proj.b", (d,)),
        ])
        for i in range(self.n_mamba_layers):
            p = f"mamba.{i}"
            specs.extend([
                (f"{p}.ln.w", (d,)),
                (f"{p}.ln.b", (d,)),
            ])
            for direction in ("fwd", "bwd"):
                b = f"{p}.{direction}"
                specs.extend([
                    (f"{b}.in_proj.w", (2 * d_in, d)),
                    (f"{b}.in_proj.b", (2 * d_in,)),
                    (f"{b}.conv1d.w", (d_in, 3)),
                    (f"{b}.conv1d.b", (d_in,)),
                    (f"{b}.ssm_proj.w", (d_in + 32, d_in)),
                    (f"{b}.ssm_proj.b", (d_in + 32,)),
                    (f"{b}.A_log", (d_in, 16)),
                    (f"{b}.D", (d_in,)),
                ])
            specs.extend([
                (f"{p}.out_proj.w", (d, d_in)),
                (f"{p}.out_proj.b", (d,)),
            ])
        specs.extend([
            ("mamba_final_ln.w", (d,)),
            ("mamba_final_ln.b", (d,)),
            ("attr_head.w", (3, d)),
            ("attr_head.b", (3,)),
        ])
        return specs

    def total_elements(self) -> int:
        total = 0
        for _, shape in self.canonical_tensor_specs():
            prod = 1
            for dim in shape:
                prod *= dim
            total += prod
        return total


@dataclass(frozen=True)
class FfmsV2Bundle:
    """Validated in-memory FFMS v2 bundle."""

    config: StrikeMambaConfig
    vocab: tuple[str, ...]
    tensors_fp16: np.ndarray  # flat 1-D '<f2' array of length config.total_elements()


def _ascii_lower_and_split(text: str) -> list[str]:
    words: list[str] = []
    buf: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x41 <= code <= 0x5A:
            ch = chr(code + 32)
        if ch in ASCII_SPACE:
            if buf:
                words.append("".join(buf))
                buf.clear()
        elif ch in ASCII_PUNCT:
            if buf:
                words.append("".join(buf))
                buf.clear()
            words.append(ch)
        else:
            buf.append(ch)
    if buf:
        words.append("".join(buf))
    return words


class WordPieceTokenizer:
    """Deterministic greedy longest-prefix WordPiece tokenizer matching C++ FrameScorer."""

    def __init__(self, vocab: Sequence[str], max_seq_len: int = 64) -> None:
        if len(vocab) < 4 or tuple(vocab[:4]) != SPECIAL_TOKENS:
            raise ValueError("Vocabulary must start with [PAD], [UNK], [BOS], [EOS]")
        if not (8 <= max_seq_len <= 256):
            raise ValueError(f"Invalid max_seq_len={max_seq_len}")
        self.vocab: tuple[str, ...] = tuple(vocab)
        self.max_seq_len = max_seq_len
        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.vocab)}
        if len(self.token_to_id) != len(self.vocab):
            raise ValueError("Vocabulary contains duplicate entries")

    def encode(self, text: str) -> list[int]:
        words = _ascii_lower_and_split(text)
        piece_ids: list[int] = []
        lookup = self.token_to_id
        limit = self.max_seq_len - 2
        for word in words:
            if len(piece_ids) >= limit:
                break
            word_pieces: list[int] = []
            start = 0
            n = len(word)
            failed = False
            while start < n:
                end = n
                matched_id = -1
                while end > start:
                    sub = word[start:end] if start == 0 else f"##{word[start:end]}"
                    tok_id = lookup.get(sub, -1)
                    if tok_id >= 0:
                        matched_id = tok_id
                        break
                    end -= 1
                if matched_id < 0:
                    failed = True
                    break
                word_pieces.append(matched_id)
                start = end
            if failed:
                piece_ids.append(UNK_ID)
            else:
                piece_ids.extend(word_pieces)

        framed = [BOS_ID, *piece_ids[:limit], EOS_ID]
        if len(framed) < self.max_seq_len:
            framed.extend([PAD_ID] * (self.max_seq_len - len(framed)))
        return framed

    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray([self.encode(t) for t in texts], dtype=np.int64)


def build_wordpiece_vocab(texts: Iterable[str], vocab_size: int = 16384) -> list[str]:
    """Build deterministic ASCII-safe WordPiece vocabulary of exact vocab_size."""
    if not (4 <= vocab_size <= 65536):
        raise ValueError(f"vocab_size={vocab_size} outside [4, 65536]")

    vocab: list[str] = list(SPECIAL_TOKENS)
    seen: set[str] = set(vocab)

    def _add(tok: str) -> None:
        if (
            tok
            and tok not in seen
            and len(vocab) < vocab_size
            and all(0x21 <= ord(c) <= 0x7E for c in tok)
        ):
            seen.add(tok)
            vocab.append(tok)

    for ch in sorted(ASCII_PUNCT):
        _add(ch)
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789":
        _add(ch)
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789":
        _add(f"##{ch}")

    word_counts: Counter[str] = Counter()
    for text in texts:
        for word in _ascii_lower_and_split(text):
            if word not in ASCII_PUNCT and all(0x21 <= ord(c) <= 0x7E for c in word):
                word_counts[word] += 1

    subword_counts: Counter[str] = Counter()
    for word, count in word_counts.items():
        if len(word) <= 20:
            subword_counts[word] += count * 4
        for length in (2, 3, 4, 5, 6, 7):
            if len(word) > length:
                subword_counts[word[:length]] += count
                for pos in range(1, len(word) - length + 1):
                    subword_counts[f"##{word[pos : pos + length]}"] += count

    for tok, _ in subword_counts.most_common():
        if len(vocab) >= vocab_size:
            break
        _add(tok)

    idx = 0
    while len(vocab) < vocab_size:
        _add(f"##wp{idx:05d}")
        idx += 1

    return vocab


def validate_v2_bundle(bundle: FfmsV2Bundle) -> None:
    bundle.config.validate()
    if len(bundle.vocab) != bundle.config.vocab_size:
        raise ValueError(f"vocab len {len(bundle.vocab)} != {bundle.config.vocab_size}")
    if tuple(bundle.vocab[:4]) != SPECIAL_TOKENS:
        raise ValueError("First 4 vocabulary entries must be [PAD], [UNK], [BOS], [EOS]")
    if any((not t or "\n" in t or "\r" in t) for t in bundle.vocab):
        raise ValueError("Vocabulary entries must be non-empty single-line strings")
    expected_elems = bundle.config.total_elements()
    if bundle.tensors_fp16.ndim != 1 or bundle.tensors_fp16.shape[0] != expected_elems:
        raise ValueError(f"tensors_fp16 shape {bundle.tensors_fp16.shape} != ({expected_elems},)")
    if not np.all(np.isfinite(bundle.tensors_fp16)):
        raise ValueError("Non-finite NaN/Inf detected in FP16 model weights")


def pack_ffms_v2(bundle: FfmsV2Bundle, compress_zlib: bool = True, zlib_level: int = 6) -> bytes:
    """Serialize validated FfmsV2Bundle into 80-byte FFMS v2 header + uncompressed or zlib payload."""
    validate_v2_bundle(bundle)
    vocab_blob = "\n".join(bundle.vocab).encode("utf-8")
    tensor_blob = np.ascontiguousarray(bundle.tensors_fp16, dtype="<f2").tobytes()

    uncompressed = vocab_blob + tensor_blob
    if compress_zlib:
        flags = FLAG_ZLIB
        stored_body = struct.pack("<Q", len(uncompressed)) + zlib.compress(uncompressed, level=zlib_level)
    else:
        flags = FLAG_UNCOMPRESSED
        stored_body = uncompressed

    digest16 = hashlib.sha256(stored_body).digest()[:16]
    cfg = bundle.config
    header = HEADER_V2_STRUCT.pack(
        FFMS_MAGIC,
        FFMS_VERSION,
        cfg.d_model,
        cfg.embed_dim,
        cfg.n_heads,
        cfg.d_ff,
        cfg.n_vis_layers,
        cfg.n_txt_layers,
        cfg.n_mamba_layers,
        cfg.vocab_size,
        cfg.max_seq_len,
        len(vocab_blob),
        len(tensor_blob),
        flags,
        0,  # reserved == 0
        digest16,
    )
    return header + stored_body


def unpack_ffms_v2(raw: bytes) -> FfmsV2Bundle:
    """Parse, checksum-verify, and decompress FFMS v2 container bytes."""
    if len(raw) < HEADER_V2_STRUCT.size:
        raise ValueError(f"Truncated FFMS v2 header: {len(raw)} < 80")

    (
        magic,
        version,
        d_model,
        embed_dim,
        n_heads,
        d_ff,
        n_vis_layers,
        n_txt_layers,
        n_mamba_layers,
        vocab_size,
        max_seq_len,
        vocab_blob_bytes,
        tensor_blob_bytes,
        flags,
        reserved,
        digest16,
    ) = HEADER_V2_STRUCT.unpack_from(raw, 0)

    if magic != FFMS_MAGIC:
        raise ValueError(f"Invalid magic {magic!r}")
    if version != FFMS_VERSION:
        raise ValueError(f"Unsupported version {version}")
    if reserved != 0:
        raise ValueError(f"Non-zero reserved header field {reserved}")
    if flags not in (FLAG_UNCOMPRESSED, FLAG_ZLIB):
        raise ValueError(f"Invalid flags {flags}")

    cfg = StrikeMambaConfig(
        d_model=d_model,
        embed_dim=embed_dim,
        n_heads=n_heads,
        d_ff=d_ff,
        n_vis_layers=n_vis_layers,
        n_txt_layers=n_txt_layers,
        n_mamba_layers=n_mamba_layers,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
    )
    cfg.validate()

    expected_tensor_bytes = cfg.total_elements() * 2
    if tensor_blob_bytes != expected_tensor_bytes:
        raise ValueError(f"tensor_blob_bytes {tensor_blob_bytes} != expected {expected_tensor_bytes}")

    stored_body = memoryview(raw)[80:]
    if hashlib.sha256(stored_body).digest()[:16] != digest16:
        raise ValueError("FFMS v2 SHA-256 prefix mismatch")

    expected_uncompressed = vocab_blob_bytes + tensor_blob_bytes
    if flags == FLAG_UNCOMPRESSED:
        if len(stored_body) != expected_uncompressed:
            raise ValueError(f"Uncompressed payload size {len(stored_body)} != {expected_uncompressed}")
        payload = bytes(stored_body)
    else:
        if len(stored_body) < 8:
            raise ValueError("Truncated zlib uncompressed_size prefix")
        (declared_uncomp,) = struct.unpack_from("<Q", stored_body, 0)
        if declared_uncomp != expected_uncompressed:
            raise ValueError(f"Declared uncompressed size {declared_uncomp} != {expected_uncompressed}")
        payload = zlib.decompress(bytes(stored_body[8:]))
        if len(payload) != expected_uncompressed:
            raise ValueError(f"Decompressed length {len(payload)} != {expected_uncompressed}")

    vocab_str = payload[:vocab_blob_bytes].decode("utf-8")
    vocab = tuple(vocab_str.split("\n"))
    if len(vocab) != vocab_size:
        raise ValueError(f"Vocab token count {len(vocab)} != {vocab_size}")

    tensors = np.frombuffer(
        payload, dtype="<f2", count=cfg.total_elements(), offset=vocab_blob_bytes
    ).copy()
    bundle = FfmsV2Bundle(config=cfg, vocab=vocab, tensors_fp16=tensors)
    validate_v2_bundle(bundle)
    return bundle


def write_ffms_shards(
    ffms_bytes: bytes,
    output_dir: Path,
    stem: str = "striking_v1",
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
) -> list[Path]:
    """Split FFMS v2 container bytes into <= max_shard_bytes shards (.s00, .s01, ...)."""
    if max_shard_bytes <= 0 or max_shard_bytes > 42_000_000:
        raise ValueError(f"max_shard_bytes={max_shard_bytes} must be in (0, 42_000_000]")
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob(f"{stem}.s[0-9][0-9]"):
        stale.unlink()

    shards: list[Path] = []
    for idx, start in enumerate(range(0, len(ffms_bytes), max_shard_bytes)):
        shard_path = output_dir / f"{stem}.s{idx:02d}"
        shard_path.write_bytes(ffms_bytes[start : start + max_shard_bytes])
        shards.append(shard_path)
    return shards


def reassemble_ffms_shards(shard_paths: Sequence[Path]) -> bytes:
    """Concatenate ordered FFMS shard files and validate the reassembled FFMS v2 bundle."""
    ordered = sorted(shard_paths, key=lambda p: p.name)
    raw = b"".join(p.read_bytes() for p in ordered)
    unpack_ffms_v2(raw)
    return raw
