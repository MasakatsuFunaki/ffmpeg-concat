#!/usr/bin/env python3
"""Pack one or more binary asset shards into a Windows x64 COFF .obj (.rdata).

Emits two external C symbols (no leading underscore on x64 Windows COFF):
  - const unsigned char ffms_embedded_model_data[]
  - const uint64_t      ffms_embedded_model_size
"""

import argparse
import os
import shutil
import struct
import tempfile

IMAGE_FILE_MACHINE_AMD64 = 0x8664
IMAGE_SCN_CNT_INITIALIZED_DATA = 0x00000040
IMAGE_SCN_ALIGN_16BYTES = 0x00500000
IMAGE_SCN_MEM_READ = 0x40000000
RDATA_CHARACTERISTICS = (
    IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_ALIGN_16BYTES | IMAGE_SCN_MEM_READ
)
IMAGE_SYM_CLASS_EXTERNAL = 2
IMAGE_SYM_TYPE_NULL = 0


def pack_symbol(strtab_offset: int, value: int, section_number: int) -> bytes:
    data = struct.pack(
        "<IIIhHBB",
        0,
        strtab_offset,
        value,
        section_number,
        IMAGE_SYM_TYPE_NULL,
        IMAGE_SYM_CLASS_EXTERNAL,
        0,
    )
    assert len(data) == 18
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="Destination .obj file")
    parser.add_argument("shards", nargs="+", help="Ordered binary shard paths")
    args = parser.parse_args()

    total_payload = sum(os.path.getsize(p) for p in args.shards)
    if total_payload <= 0:
        raise RuntimeError("Total embedded model shard payload must be > 0 bytes")
    if total_payload > 0x7FFF_FF00:
        raise RuntimeError(f"Payload too large for single COFF section: {total_payload}")

    # Layout inside .rdata section (16-byte aligned):
    #   offset 0..7:   uint64_t ffms_embedded_model_size (= total_payload)
    #   offset 8..15:  zero padding so ffms_embedded_model_data is 16-byte aligned
    #   offset 16..16+total_payload-1: concatenated shard bytes
    data_offset_in_section = 16
    raw_section_size = data_offset_in_section + total_payload
    pad_after_data = (4 - (raw_section_size % 4)) % 4
    aligned_section_size = raw_section_size + pad_after_data

    file_header_size = 20
    section_header_size = 40
    raw_data_ptr = file_header_size + section_header_size
    symtab_ptr = raw_data_ptr + aligned_section_size

    sym1_name = b"ffms_embedded_model_size\x00"
    sym2_name = b"ffms_embedded_model_data\x00"
    sym1_str_off = 4
    sym2_str_off = sym1_str_off + len(sym1_name)
    strtab_total_len = 4 + len(sym1_name) + len(sym2_name)
    strtab = struct.pack("<I", strtab_total_len) + sym1_name + sym2_name

    symtab = pack_symbol(sym1_str_off, 0, 1) + pack_symbol(
        sym2_str_off, data_offset_in_section, 1
    )

    file_header = struct.pack(
        "<HHIIIHH",
        IMAGE_FILE_MACHINE_AMD64,
        1,  # NumberOfSections
        0,  # TimeDateStamp (deterministic)
        symtab_ptr,
        2,  # NumberOfSymbols
        0,  # SizeOfOptionalHeader
        0,  # Characteristics
    )
    assert len(file_header) == 20

    section_header = struct.pack(
        "<8sIIIIIIHHI",
        b".rdata\x00\x00",
        0,  # VirtualSize
        0,  # VirtualAddress
        aligned_section_size,
        raw_data_ptr,
        0,  # PointerToRelocations
        0,  # PointerToLinenumbers
        0,  # NumberOfRelocations
        0,  # NumberOfLinenumbers
        RDATA_CHARACTERISTICS,
    )
    assert len(section_header) == 40

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="ffms_blob_", suffix=".obj", dir=out_dir)
    try:
        with os.fdopen(fd, "wb") as out_f:
            out_f.write(file_header)
            out_f.write(section_header)
            out_f.write(struct.pack("<QQ", total_payload, 0))
            for shard_path in args.shards:
                with open(shard_path, "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)
            if pad_after_data:
                out_f.write(b"\x00" * pad_after_data)
            out_f.write(symtab)
            out_f.write(strtab)
        os.replace(tmp_path, args.output)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


if __name__ == "__main__":
    main()
