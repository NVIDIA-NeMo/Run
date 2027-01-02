# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared streaming tar/gzip primitives for NeMo Run packagers."""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from typing import BinaryIO

_TAR_BLOCK = 512
_ZERO_BLOCK = b"\x00" * _TAR_BLOCK
_EMPTY_TAR_TRAILER = _ZERO_BLOCK * 2
_STREAM_BUF_SIZE = 1024 * 1024
_GZIP_MAGIC = b"\x1f\x8b"


@contextmanager
def atomic_output_file(output_file: str) -> Iterator[BinaryIO]:
    """Open a temporary file alongside *output_file* and atomically replace it on success."""
    parent_dir = os.path.dirname(os.path.abspath(output_file))
    os.makedirs(parent_dir, exist_ok=True)
    base_name = os.path.basename(output_file)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{base_name}.", suffix=".tmp", dir=parent_dir)
    try:
        with os.fdopen(fd, "wb", buffering=_STREAM_BUF_SIZE) as tmp_fp:
            yield tmp_fp
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, output_file)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


@contextmanager
def open_tar_reader(archive_path: str) -> Iterator[BinaryIO]:
    """Stream uncompressed tar bytes from a ``.tar.gz`` or plain ``.tar`` archive."""
    with open(archive_path, "rb") as probe:
        magic = probe.read(2)

    if magic == _GZIP_MAGIC:
        proc = subprocess.Popen(
            ["gzip", "-dc", archive_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=_STREAM_BUF_SIZE,
        )
        assert proc.stdout is not None
        try:
            yield proc.stdout
        except BaseException:
            proc.stdout.close()
            proc.kill()
            proc.wait()
            raise
        else:
            proc.stdout.close()
            stderr = proc.stderr.read() if proc.stderr is not None else b""
            if proc.stderr is not None:
                proc.stderr.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(
                    f"gzip -dc failed for {archive_path!r} (exit {rc}): "
                    f"{stderr.decode('utf-8', errors='replace').strip()}"
                )
    else:
        with open(archive_path, "rb", buffering=_STREAM_BUF_SIZE) as raw_fp:
            yield raw_fp


@contextmanager
def open_gzip_tar_writer(raw_out: BinaryIO) -> Iterator[BinaryIO]:
    """Stream uncompressed tar bytes into a parallel ``gzip -c`` process."""
    proc = subprocess.Popen(
        ["gzip", "-c"],
        stdin=subprocess.PIPE,
        stdout=raw_out,
        stderr=subprocess.PIPE,
        bufsize=_STREAM_BUF_SIZE,
    )
    assert proc.stdin is not None
    try:
        yield proc.stdin
    except BaseException:
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.kill()
        proc.wait()
        raise
    else:
        proc.stdin.close()
        stderr = proc.stderr.read() if proc.stderr is not None else b""
        if proc.stderr is not None:
            proc.stderr.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"gzip -c failed (exit {rc}): {stderr.decode('utf-8', errors='replace').strip()}"
            )


def _read_exact_into(fp: BinaryIO, view: memoryview) -> int:
    """Fill *view* from *fp* unless EOF is reached at offset 0."""
    total = 0
    target = len(view)
    while total < target:
        got = fp.readinto(view[total:])
        if not got:
            break
        total += got
    return total


def _parse_tar_size(hdr: bytearray | bytes) -> int:
    raw_size = hdr[124:136]
    if raw_size[0] & 0x80:
        return int.from_bytes(raw_size, "big") & ((1 << 95) - 1)
    size_bytes = raw_size.rstrip(b"\x00 ")
    return int(size_bytes, 8) if size_bytes else 0


def _format_tar_size(size: int) -> bytes:
    return f"{size:011o}\x00".encode("ascii")


def _update_checksum(hdr: bytearray) -> None:
    hdr[148:156] = b"        "
    hdr[148:156] = f"{sum(hdr):06o}\x00 ".encode("ascii")


def _rewrite_tar_name_bytes(name: bytes, prefix: bytes) -> bytes:
    """Prefix a tar member path with *prefix* without corrupting dotfiles."""
    while name.startswith(b"./"):
        name = name[2:]
    if not name or name == b".":
        return prefix
    return prefix + b"/" + name


def _extract_header_name(hdr: bytes | bytearray) -> bytes:
    raw_name = bytes(hdr[0:100]).split(b"\x00", 1)[0]
    if hdr[257:263] == b"ustar\x00" and hdr[345] != 0:
        ustar_prefix = bytes(hdr[345:500]).split(b"\x00", 1)[0]
        if ustar_prefix:
            return ustar_prefix + b"/" + raw_name
    return raw_name


def _extract_header_linkname(hdr: bytes | bytearray) -> bytes:
    return bytes(hdr[157:257]).split(b"\x00", 1)[0]


def _set_header_name(hdr: bytearray, new_name: bytes) -> bool:
    """Write *new_name* into USTAR/GNU header name/prefix fields; return False if >255 bytes."""
    hdr[0:100] = b"\x00" * 100
    if hdr[257:263] == b"ustar\x00":
        hdr[345:500] = b"\x00" * 155

    if len(new_name) <= 100:
        hdr[0:100] = new_name.ljust(100, b"\x00")
        return True

    if hdr[257:263] == b"ustar\x00":
        split_idx = new_name.rfind(b"/", 0, len(new_name) - 1)
        if split_idx > 0 and split_idx <= 155 and (len(new_name) - split_idx - 1) <= 100:
            hdr[0:100] = new_name[split_idx + 1 :].ljust(100, b"\x00")
            hdr[345:500] = new_name[:split_idx].ljust(155, b"\x00")
            return True
    return False


def _build_pax_record(key: bytes, value: bytes) -> bytes:
    """Build a single PAX extended header record ``<len> <key>=<value>\\n``."""
    body = key + b"=" + value + b"\n"
    length = len(body) + 2  # 1 space + 1-digit length
    while True:
        record = f"{length} ".encode("ascii") + body
        if len(record) == length:
            return record
        length = len(record)


def _rewrite_pax_payload(
    payload: bytes, prefix: bytes, rewrite_linkpath: bool
) -> tuple[bytes, bool, bool]:
    """Rewrite ``path`` (and optionally ``linkpath``) records inside a PAX ``x`` payload."""
    out = bytearray()
    has_path = False
    has_linkpath = False
    pos = 0
    end = len(payload)
    while pos < end:
        sp = payload.find(b" ", pos)
        if sp == -1:
            break
        rec_len = int(payload[pos:sp])
        rec = payload[pos : pos + rec_len]
        pos += rec_len
        # rec is "<len> <key>=<value>\n"
        key_start = sp - (pos - rec_len) + 1
        eq = rec.find(b"=", key_start)
        if eq == -1:
            out.extend(rec)
            continue
        key = rec[key_start:eq]
        val = rec[eq + 1 : -1]  # strip trailing '\n'
        if key == b"path":
            has_path = True
            val = _rewrite_tar_name_bytes(val, prefix)
        elif key == b"linkpath" and rewrite_linkpath:
            has_linkpath = True
            val = _rewrite_tar_name_bytes(val, prefix)
        out.extend(_build_pax_record(key, val))
    return bytes(out), has_path, has_linkpath


def _encode_padded_blocks(data: bytes) -> tuple[int, bytes]:
    size = len(data)
    padded_len = ((size + _TAR_BLOCK - 1) // _TAR_BLOCK) * _TAR_BLOCK
    return size, data.ljust(padded_len, b"\x00")


def _copy_payload(
    in_fp: BinaryIO, out_fp: BinaryIO, padded_size: int, copy_view: memoryview
) -> None:
    rem = padded_size
    buf_cap = len(copy_view)
    while rem > 0:
        to_read = min(buf_cap, rem)
        got = in_fp.readinto(copy_view[:to_read])
        if not got:
            raise EOFError("Unexpected EOF while streaming tar entry payload")
        out_fp.write(copy_view[:got])
        rem -= got


def _write_tar_entry_header(
    out_fp: BinaryIO,
    hdr: bytearray,
    new_name: bytes,
    new_linkname: bytes | None = None,
    *,
    is_hardlink: bool = False,
    path_in_ext: bool = False,
    link_in_ext: bool = False,
) -> None:
    """Write a rewritten tar entry header, emitting a PAX ``x`` header only if needed."""
    extra_pax = bytearray()
    if not _set_header_name(hdr, new_name):
        if not path_in_ext:
            extra_pax.extend(_build_pax_record(b"path", new_name))
        hdr[0:100] = b"\x00" * 100
        if hdr[257:263] == b"ustar\x00":
            hdr[345:500] = b"\x00" * 155

    if is_hardlink and new_linkname is not None:
        if len(new_linkname) <= 100:
            hdr[157:257] = new_linkname.ljust(100, b"\x00")
        else:
            if not link_in_ext:
                extra_pax.extend(_build_pax_record(b"linkpath", new_linkname))
            hdr[157:257] = b"\x00" * 100

    if extra_pax:
        pax_hdr = bytearray(_ZERO_BLOCK)
        pax_hdr[0:100] = b"./PaxHeaders/rewrite".ljust(100, b"\x00")
        pax_hdr[100:108] = b"0000644\x00"
        pax_hdr[108:116] = b"0000000\x00"
        pax_hdr[116:124] = b"0000000\x00"
        pax_hdr[124:136] = _format_tar_size(len(extra_pax))
        pax_hdr[136:148] = b"00000000000\x00"
        pax_hdr[156:157] = b"x"
        pax_hdr[257:263] = b"ustar\x00"
        pax_hdr[263:265] = b"00"
        _update_checksum(pax_hdr)
        _, padded_pax = _encode_padded_blocks(bytes(extra_pax))
        out_fp.write(pax_hdr)
        out_fp.write(padded_pax)

    _update_checksum(hdr)
    out_fp.write(hdr)


def _rewrite_entry_block(
    in_fp: BinaryIO,
    out_fp: BinaryIO,
    hdr: bytearray,
    hdr_view: memoryview,
    copy_view: memoryview,
    prefix_bytes: bytes,
) -> None:
    """Transform and stream one tar entry (including any PAX/GNU extended headers)."""
    pending_ext: list[tuple[bytes, bytes, bytes]] = []
    while True:
        typeflag = bytes(hdr[156:157])
        if typeflag not in (b"x", b"L", b"K"):
            break
        ext_size = _parse_tar_size(hdr)
        ext_padded = ((ext_size + _TAR_BLOCK - 1) // _TAR_BLOCK) * _TAR_BLOCK
        ext_payload = bytearray(ext_padded)
        if ext_padded and _read_exact_into(in_fp, memoryview(ext_payload)) < ext_padded:
            raise EOFError("Unexpected EOF in extended tar header payload")
        pending_ext.append((typeflag, bytes(hdr), bytes(ext_payload[:ext_size])))
        if _read_exact_into(in_fp, hdr_view) < _TAR_BLOCK:
            raise EOFError("Unexpected EOF after extended tar header")

    is_hardlink = bytes(hdr[156:157]) == b"1"
    path_in_ext = False
    link_in_ext = False
    for ext_type, ext_hdr_bytes, ext_raw in pending_ext:
        ext_hdr = bytearray(ext_hdr_bytes)
        if ext_type == b"x":
            rewritten, has_path, has_linkpath = _rewrite_pax_payload(
                ext_raw, prefix_bytes, rewrite_linkpath=is_hardlink
            )
            path_in_ext = path_in_ext or has_path
            link_in_ext = link_in_ext or has_linkpath
            new_size, padded_rewritten = _encode_padded_blocks(rewritten)
            ext_hdr[124:136] = _format_tar_size(new_size)
            _update_checksum(ext_hdr)
            out_fp.write(ext_hdr)
            out_fp.write(padded_rewritten)
        elif ext_type == b"L" or (ext_type == b"K" and is_hardlink):
            if ext_type == b"L":
                path_in_ext = True
            else:
                link_in_ext = True
            raw_path = ext_raw.rstrip(b"\x00")
            rewritten = _rewrite_tar_name_bytes(raw_path, prefix_bytes) + b"\x00"
            new_size, padded_rewritten = _encode_padded_blocks(rewritten)
            ext_hdr[124:136] = _format_tar_size(new_size)
            _update_checksum(ext_hdr)
            out_fp.write(ext_hdr)
            out_fp.write(padded_rewritten)
        else:
            out_fp.write(ext_hdr)
            _, padded_orig = _encode_padded_blocks(ext_raw)
            out_fp.write(padded_orig)

    new_name = _rewrite_tar_name_bytes(_extract_header_name(hdr), prefix_bytes)
    new_link = (
        _rewrite_tar_name_bytes(_extract_header_linkname(hdr), prefix_bytes)
        if is_hardlink
        else None
    )
    entry_size = _parse_tar_size(hdr)
    entry_padded = ((entry_size + _TAR_BLOCK - 1) // _TAR_BLOCK) * _TAR_BLOCK
    _write_tar_entry_header(
        out_fp,
        hdr,
        new_name,
        new_linkname=new_link,
        is_hardlink=is_hardlink,
        path_in_ext=path_in_ext,
        link_in_ext=link_in_ext,
    )
    if entry_padded:
        _copy_payload(in_fp, out_fp, entry_padded, copy_view)


def stream_remap_tar(
    in_fp: BinaryIO,
    out_fp: BinaryIO,
    *,
    prefix: str | None = None,
) -> None:
    """Stream one uncompressed tar archive from *in_fp* to *out_fp* without disk extraction.

    Stops at the first 512-byte zero EOF block of *in_fp* so the caller can stream multiple
    sub-archives sequentially into a single combined tar stream before writing the final trailer.
    """
    hdr_buf = bytearray(_TAR_BLOCK)
    hdr_view = memoryview(hdr_buf)
    copy_buf = bytearray(_STREAM_BUF_SIZE)
    copy_view = memoryview(copy_buf)
    prefix_bytes = prefix.encode("utf-8") if prefix is not None else None

    while True:
        n = _read_exact_into(in_fp, hdr_view)
        if n == 0:
            break
        if n < _TAR_BLOCK:
            raise EOFError("Truncated tar header block in sub-archive")
        if hdr_buf == _ZERO_BLOCK:
            break

        entry_size = _parse_tar_size(hdr_buf)
        entry_padded = ((entry_size + _TAR_BLOCK - 1) // _TAR_BLOCK) * _TAR_BLOCK

        if prefix_bytes is None:
            out_fp.write(hdr_view)
            if entry_padded:
                _copy_payload(in_fp, out_fp, entry_padded, copy_view)
        else:
            _rewrite_entry_block(in_fp, out_fp, hdr_buf, hdr_view, copy_view, prefix_bytes)


def write_empty_tar(out_fp: BinaryIO) -> None:
    """Write a valid empty tar stream (two 512-byte zero blocks) to *out_fp*."""
    out_fp.write(_EMPTY_TAR_TRAILER)


__all__ = [
    "atomic_output_file",
    "open_gzip_tar_writer",
    "open_tar_reader",
    "stream_remap_tar",
    "write_empty_tar",
]
