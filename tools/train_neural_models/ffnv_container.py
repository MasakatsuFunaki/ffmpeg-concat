"""FFNZ / FFNV v1 binary weight container packer, unpacker, and 16-byte alignment validator."""

from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import zlib

import numpy as np

FFNZ_MAGIC = b"FFNZ"
FFNV_MAGIC = b"FFNV"
CONTAINER_VERSION = 1


def pack_ffnv_raw_stream(tensors: dict[str, np.ndarray]) -> bytes:
    """Pack named tensors as IEEE-754 little-endian float16 into an FFNV v1 stream.

    Layout:
      b"FFNV" + uint32_le(1) + uint32_le(tensor_count)
      + entries [
          uint16_le name_len, utf8 name,
          uint8 ndim, uint32_le shape[ndim],
          uint64_le data_offset (16B-aligned offset from raw_stream[0]),
          uint64_le data_nbytes
        ]
      + zero-pad to 16B boundary
      + 16B-aligned IEEE-754 little-endian float16 tensor payloads.
    """
    ordered_items: list[tuple[bytes, tuple[int, ...], bytes]] = []
    header_table_nbytes = 4 + 4 + 4
    for name, arr in tensors.items():
        name_b = name.encode("utf-8")
        if len(name_b) == 0 or len(name_b) > 65535:
            raise ValueError(f"Invalid tensor name length: {name!r}")
        arr_f16 = np.ascontiguousarray(arr, dtype="<f2")
        if not np.all(np.isfinite(arr_f16)):
            raise ValueError(f"Non-finite values in tensor {name!r}")
        shape = tuple(int(d) for d in arr_f16.shape)
        if len(shape) == 0 or len(shape) > 255:
            raise ValueError(f"Invalid ndim for tensor {name!r}: {shape}")
        raw_bytes = arr_f16.tobytes(order="C")
        ordered_items.append((name_b, shape, raw_bytes))
        header_table_nbytes += 2 + len(name_b) + 1 + 4 * len(shape) + 8 + 8

    blob_start = (header_table_nbytes + 15) & ~15
    pad_after_entries = blob_start - header_table_nbytes

    out = bytearray()
    out += FFNV_MAGIC
    out += struct.pack("<II", CONTAINER_VERSION, len(ordered_items))

    cur_offset = blob_start
    payload = bytearray()
    for name_b, shape, raw_bytes in ordered_items:
        nbytes = len(raw_bytes)
        if cur_offset % 16 != 0:
            raise AssertionError("Misaligned tensor data_offset")
        out += struct.pack("<H", len(name_b))
        out += name_b
        out += struct.pack("<B", len(shape))
        out += struct.pack(f"<{len(shape)}I", *shape)
        out += struct.pack("<QQ", cur_offset, nbytes)

        payload += raw_bytes
        tail_pad = (-nbytes) % 16
        if tail_pad:
            payload += b"\x00" * tail_pad
        cur_offset += nbytes + tail_pad

    if len(out) != header_table_nbytes:
        raise AssertionError(f"Header size mismatch: {len(out)} != {header_table_nbytes}")
    if pad_after_entries:
        out += b"\x00" * pad_after_entries
    out += payload
    return bytes(out)


def pack_ffnz_bundle(tensors: dict[str, np.ndarray], output_path: str | Path, level: int = 6) -> dict[str, object]:
    """Pack FFNV v1 raw stream inside outer FFNZ v1 zlib envelope and write to disk."""
    raw_stream = pack_ffnv_raw_stream(tensors)
    raw_sha256 = hashlib.sha256(raw_stream).digest()
    compressed = zlib.compress(raw_stream, level=level)

    outer = bytearray()
    outer += FFNZ_MAGIC
    outer += struct.pack("<IQ", CONTAINER_VERSION, len(raw_stream))
    outer += raw_sha256
    outer += compressed

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    outer_bytes = bytes(outer)
    out_p.write_bytes(outer_bytes)

    return {
        "file_name": out_p.name,
        "ffnz_bytes": len(outer_bytes),
        "ffnz_sha256": hashlib.sha256(outer_bytes).hexdigest(),
        "uncompressed_bytes": len(raw_stream),
        "uncompressed_sha256": raw_sha256.hex(),
        "tensor_count": len(tensors),
    }


def unpack_ffnz_bundle(bundle_path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Verify and unpack FFNZ / FFNV v1 bundle back into float32 numpy arrays (exact FP16 values)."""
    buf = Path(bundle_path).read_bytes()
    if len(buf) < 48 or buf[:4] != FFNZ_MAGIC:
        raise ValueError("Invalid FFNZ header")
    version, uncomp_len = struct.unpack_from("<IQ", buf, 4)
    if version != CONTAINER_VERSION:
        raise ValueError(f"Unsupported FFNZ version: {version}")
    expected_sha = buf[16:48]
    raw_stream = zlib.decompress(buf[48:])
    if len(raw_stream) != uncomp_len:
        raise ValueError(f"Uncompressed length mismatch: {len(raw_stream)} != {uncomp_len}")
    if hashlib.sha256(raw_stream).digest() != expected_sha:
        raise ValueError("FFNZ uncompressed SHA-256 mismatch")

    if len(raw_stream) < 12 or raw_stream[:4] != FFNV_MAGIC:
        raise ValueError("Invalid inner FFNV magic")
    inner_ver, tensor_count = struct.unpack_from("<II", raw_stream, 4)
    if inner_ver != CONTAINER_VERSION:
        raise ValueError(f"Unsupported inner FFNV version: {inner_ver}")

    pos = 12
    tensors: dict[str, np.ndarray] = {}
    for _ in range(tensor_count):
        (name_len,) = struct.unpack_from("<H", raw_stream, pos)
        pos += 2
        name = raw_stream[pos : pos + name_len].decode("utf-8")
        pos += name_len
        (ndim,) = struct.unpack_from("<B", raw_stream, pos)
        pos += 1
        shape = struct.unpack_from(f"<{ndim}I", raw_stream, pos)
        pos += 4 * ndim
        data_offset, data_nbytes = struct.unpack_from("<QQ", raw_stream, pos)
        pos += 16
        if data_offset % 16 != 0:
            raise ValueError(f"Tensor {name!r} data_offset {data_offset} is not 16B-aligned")
        numel = 1
        for d in shape:
            numel *= int(d)
        if data_nbytes != numel * 2:
            raise ValueError(f"Tensor {name!r} byte count mismatch: {data_nbytes} != {numel * 2}")
        if data_offset + data_nbytes > len(raw_stream):
            raise ValueError(f"Tensor {name!r} slice out of bounds")
        arr_f16 = np.frombuffer(raw_stream, dtype="<f2", count=numel, offset=data_offset).reshape(shape)
        tensors[name] = arr_f16.astype(np.float32)

    meta = {
        "ffnz_bytes": len(buf),
        "ffnz_sha256": hashlib.sha256(buf).hexdigest(),
        "uncompressed_bytes": len(raw_stream),
        "uncompressed_sha256": expected_sha.hex(),
        "tensor_count": tensor_count,
    }
    return tensors, meta
