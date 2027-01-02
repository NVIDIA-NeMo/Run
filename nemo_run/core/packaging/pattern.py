# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import glob
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from invoke.context import Context

from nemo_run.core.packaging._streaming import (
    atomic_output_file,
    open_gzip_tar_writer,
    write_empty_tar,
)
from nemo_run.core.packaging.base import Packager

_MAX_INLINE_ARGV_BYTES = 128_000
_MAX_DEV_FD_GROUPS = 64


def _deduplicate_roots(roots: list[str]) -> list[str]:
    """Normalize and prune roots already covered by an ancestor directory in *roots*."""
    normalized: list[str] = []
    for root in roots:
        cleaned = root.rstrip("/")
        normalized.append(cleaned if cleaned else "/")

    unique = sorted(set(normalized), key=lambda p: (p != ".", p.count("/"), len(p), p))
    kept: list[str] = []
    for root in unique:
        covered = False
        for parent in kept:
            if parent == root:
                covered = True
                break
            if parent == ".":
                covered = True
                break
            if parent == "/":
                if root.startswith("/"):
                    covered = True
                    break
            elif root.startswith(parent + "/"):
                covered = True
                break
        if not covered:
            kept.append(root)
    return kept


def _resolve_group_roots(rel_dir: str, patterns: list[str]) -> list[str]:
    """Resolve pattern entries relative to *rel_dir* into deduplicated roots for ``find``."""
    roots: list[str] = []
    for pat in patterns:
        rel_pat = os.path.relpath(pat, rel_dir)
        # Preserve legacy space-separated multi-pattern strings when the literal path does not exist
        if (
            not os.path.exists(os.path.join(rel_dir, rel_pat))
            and not glob.has_magic(rel_pat)
            and any(ch in rel_pat for ch in " \t")
        ):
            candidates = [tok for tok in rel_pat.split() if tok]
        else:
            candidates = [rel_pat]

        for cand in candidates:
            if glob.has_magic(cand):
                matches = sorted(
                    glob.glob(
                        cand,
                        root_dir=rel_dir,
                        recursive=True,
                        include_hidden=cand.startswith("."),
                    )
                )
                if not matches:
                    raise FileNotFoundError(
                        f"Pattern {pat!r} did not match any files in {rel_dir!r}"
                    )
                roots.extend(matches)
            else:
                roots.append(cand)

    return _deduplicate_roots(roots)


def _build_find_cmd(roots: list[str]) -> list[str]:
    safe_roots = [f"./{r}" if r.startswith("-") else r for r in roots]
    return ["find", *safe_roots, "-type", "f", "-print0"]


def _write_null_list_file(list_dir: str, name: str, roots: list[str]) -> str:
    safe_roots = [f"./{r}" if r.startswith("-") else r for r in roots]
    list_path = os.path.join(list_dir, f"{name}.list0")
    with open(list_path, "wb") as fp:
        fp.write(b"\x00".join(os.fsencode(r) for r in safe_roots))
        fp.write(b"\x00")
    return list_path


def _spawn_find(
    rel_dir: str,
    roots: list[str],
    *,
    stdout,
    list_dir: str | None = None,
    list_name: str = "roots",
) -> subprocess.Popen[bytes]:
    safe_roots = [f"./{r}" if r.startswith("-") else r for r in roots]
    total_argv_bytes = sum(len(r.encode("utf-8")) + 1 for r in safe_roots)
    if total_argv_bytes <= _MAX_INLINE_ARGV_BYTES:
        return subprocess.Popen(
            ["find", *safe_roots, "-type", "f", "-print0"],
            cwd=rel_dir,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.PIPE,
        )

    assert list_dir is not None
    list_path = _write_null_list_file(list_dir, list_name, roots)
    with open(list_path, "rb") as list_fp:
        return subprocess.Popen(
            ["xargs", "-0", "sh", "-c", 'exec find "$@" -type f -print0', "_"],
            cwd=rel_dir,
            stdin=list_fp,
            stdout=stdout,
            stderr=subprocess.PIPE,
        )


def _terminate_procs(procs: list[subprocess.Popen[bytes]]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
    for proc in procs:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        proc.wait()


def _check_proc(proc: subprocess.Popen[bytes], label: str) -> None:
    stderr = b""
    if proc.stderr is not None:
        stderr = proc.stderr.read()
        proc.stderr.close()
    rc = proc.wait()
    if rc != 0:
        msg = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{label} failed (exit {rc})" + (f": {msg}" if msg else ""))


def _stream_pattern_groups(
    groups: list[tuple[str, list[str]]],
    raw_out: BinaryIO,
    job_dir: str,
) -> None:
    if not groups:
        with open_gzip_tar_writer(raw_out) as gz_in:
            write_empty_tar(gz_in)
        return

    with open_gzip_tar_writer(raw_out) as gz_in:
        if len(groups) == 1:
            rel_dir, roots = groups[0]
            procs: list[subprocess.Popen[bytes]] = []
            try:
                tar_proc = subprocess.Popen(
                    ["tar", "-cf", "-", "--null", "-T", "-"],
                    cwd=rel_dir,
                    stdin=subprocess.PIPE,
                    stdout=gz_in,
                    stderr=subprocess.PIPE,
                )
                procs.append(tar_proc)
                assert tar_proc.stdin is not None

                find_proc = _spawn_find(rel_dir, roots, stdout=tar_proc.stdin)
                procs.append(find_proc)
                tar_proc.stdin.close()

                for proc, label in ((find_proc, "find"), (tar_proc, "tar")):
                    _check_proc(proc, label)
            except BaseException:
                _terminate_procs(procs)
                raise
            return

        fits_inline_argv = all(
            sum(len(r.encode("utf-8")) + 1 for r in roots) <= _MAX_INLINE_ARGV_BYTES
            for _, roots in groups
        )
        if len(groups) <= _MAX_DEV_FD_GROUPS and fits_inline_argv and os.path.isdir("/dev/fd"):
            procs = []
            tar_cmd = ["tar", "-cf", "-"]
            pass_fds: list[int] = []
            find_procs: list[subprocess.Popen[bytes]] = []
            try:
                for rel_dir, roots in groups:
                    find_proc = subprocess.Popen(
                        _build_find_cmd(roots),
                        cwd=rel_dir,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                    assert find_proc.stdout is not None
                    pfd = find_proc.stdout.fileno()
                    tar_cmd.extend(["-C", rel_dir, "--null", "-T", f"/dev/fd/{pfd}"])
                    pass_fds.append(pfd)
                    find_procs.append(find_proc)
                    procs.append(find_proc)

                tar_proc = subprocess.Popen(
                    tar_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=gz_in,
                    stderr=subprocess.PIPE,
                    pass_fds=pass_fds,
                )
                procs.append(tar_proc)

                gz_in.close()
                for fp in find_procs:
                    assert fp.stdout is not None
                    fp.stdout.close()

                for fp in find_procs:
                    _check_proc(fp, "find")
                _check_proc(tar_proc, "tar")
            except BaseException:
                _terminate_procs(procs)
                raise
            return

        # Fallback for many distinct relative_path groups or very large argument lists:
        # write compact NUL-delimited path lists and run one single-pass tar | gzip.
        with tempfile.TemporaryDirectory(dir=job_dir, prefix=".pattern_lists_") as list_dir:
            tar_cmd = ["tar", "-cf", "-"]
            for idx, (rel_dir, roots) in enumerate(groups):
                list_path = _write_null_list_file(list_dir, f"group_{idx}", roots)
                tar_cmd.extend(["-C", rel_dir, "--null", "-T", list_path])

            tar_proc = subprocess.Popen(
                tar_cmd,
                stdin=subprocess.DEVNULL,
                stdout=gz_in,
                stderr=subprocess.PIPE,
            )
            try:
                gz_in.close()
                _check_proc(tar_proc, "tar")
            except BaseException:
                _terminate_procs([tar_proc])
                raise


@dataclass(kw_only=True)
class PatternPackager(Packager):
    """
    Will package all the files from the specified pattern.
    """

    #: Include files in the archive which matches include_pattern
    #: This str will be included in the command as:
    #: find {include_pattern} -type f to get the list of extra files to include in the archive
    #: best to use an absolute path here and a proper relative path argument to pass to tar
    include_pattern: str | list[str]

    #: Relative path to use as tar -C option.
    relative_path: str | list[str]

    def package(self, path: Path, job_dir: str, name: str) -> str:
        output_file = os.path.join(job_dir, f"{name}.tar.gz")
        if os.path.exists(output_file):
            return output_file

        patterns = (
            [self.include_pattern]
            if isinstance(self.include_pattern, str)
            else list(self.include_pattern)
        )
        rel_paths = (
            [self.relative_path]
            if isinstance(self.relative_path, str)
            else list(self.relative_path)
        )

        if len(patterns) != len(rel_paths):
            raise ValueError("include_pattern and relative_path should have the same length")

        grouped: dict[str, list[str]] = {}
        for include_pattern, relative_path in zip(patterns, rel_paths):
            if include_pattern == "":
                continue
            grouped.setdefault(relative_path, []).append(include_pattern)

        resolved_groups = [
            (rel_dir, _resolve_group_roots(rel_dir, pats)) for rel_dir, pats in grouped.items()
        ]

        with atomic_output_file(output_file) as raw_out:
            _stream_pattern_groups(resolved_groups, raw_out, job_dir)

        return output_file


__all__ = ["Context", "PatternPackager"]
