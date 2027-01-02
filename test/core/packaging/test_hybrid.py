# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import filecmp
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from unittest.mock import MagicMock, patch

import pytest

from nemo_run.core.packaging.base import Packager
from nemo_run.core.packaging.hybrid import HybridPackager
from test.conftest import MockContext


@pytest.mark.parametrize("extract_at_root", [False, True])
@pytest.mark.parametrize("path_part", ["job_dir", "name", "subarchive"])
@pytest.mark.parametrize("special_name", ["training package", "user's package"])
@patch("nemo_run.core.packaging.hybrid.Context", MockContext)
def test_hybrid_packager_with_quoted_paths(tmp_path, extract_at_root, path_part, special_name):
    job_dir = tmp_path / (special_name if path_part == "job_dir" else "job")
    job_dir.mkdir()
    name = special_name if path_part == "name" else "training"
    source = tmp_path / "source"
    source.mkdir()
    sub_packagers = {}
    expected_files = {}
    subarchives = []
    for folder_name in ("code", "data"):
        filename = f"{folder_name}.txt"
        content = f"Content from {folder_name}".encode()
        (source / filename).write_bytes(content)
        archive_name = special_name if path_part == "subarchive" else "package"
        subarchive = tmp_path / f"{archive_name}_{folder_name}.tar.gz"
        with tarfile.open(subarchive, "w:gz") as archive:
            archive.add(source / filename, arcname=filename)
        subarchives.append(subarchive)
        packager = MagicMock(spec=Packager)
        packager.package.return_value = str(subarchive)
        sub_packagers[folder_name] = packager
        member_name = filename if extract_at_root else f"{folder_name}/{filename}"
        expected_files[member_name] = content

    hybrid = HybridPackager(sub_packagers=sub_packagers, extract_at_root=extract_at_root)

    output = hybrid.package(source, str(job_dir), name)

    assert output == str(job_dir / f"{name}.tar.gz")
    with tarfile.open(output) as archive:
        actual_files = {
            str(PurePosixPath(member.name)): archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }
    assert actual_files == expected_files
    assert list(job_dir.iterdir()) == [Path(output)]
    assert not any(subarchive.exists() for subarchive in subarchives)


@pytest.fixture
def mock_subpackager_one(tmp_path) -> Packager:
    """
    Creates a mocked Packager that packages a single file named file1.txt.
    """
    mock_packager = MagicMock(spec=Packager)
    # Prepare a small file to tar
    file_path = tmp_path / "file1.txt"
    file_path.write_text("Content from packager one")

    tar_path = str(tmp_path / "packager_one.tar.gz")
    subprocess.run(["tar", "-czf", tar_path, "-C", str(tmp_path), "file1.txt"], check=True)

    # Make the package() call return the path to this tar
    mock_packager.package.return_value = tar_path
    return mock_packager


@pytest.fixture
def mock_subpackager_two(tmp_path) -> Packager:
    """
    Creates a mocked Packager that packages a single file named file2.txt.
    """
    mock_packager = MagicMock(spec=Packager)
    # Prepare a small file to tar
    file_path = tmp_path / "file2.txt"
    file_path.write_text("Content from packager two")

    tar_path = str(tmp_path / "packager_two.tar.gz")
    subprocess.run(["tar", "-czf", tar_path, "-C", str(tmp_path), "file2.txt"], check=True)

    mock_packager.package.return_value = tar_path
    return mock_packager


@patch("nemo_run.core.packaging.hybrid.Context", MockContext)
def test_hybrid_packager(mock_subpackager_one, mock_subpackager_two, tmp_path):
    hybrid = HybridPackager(
        sub_packagers={
            "1": mock_subpackager_one,
            "2": mock_subpackager_two,
        }
    )
    with tempfile.TemporaryDirectory() as job_dir:
        output_tar = hybrid.package(Path(tmp_path), job_dir, "hybrid_test")

        assert os.path.exists(output_tar)

        # Extract the resulting tar to verify contents
        extract_dir = os.path.join(job_dir, "hybrid_extracted")
        os.makedirs(extract_dir, exist_ok=True)
        subprocess.run(["tar", "-xzf", output_tar, "-C", extract_dir], check=True)

        # Compare subfolder "1" for file1.txt
        cmp = filecmp.dircmp(
            os.path.dirname(mock_subpackager_one.package.return_value),
            os.path.join(extract_dir, "1"),
        )
        assert not cmp.diff_files

        # Compare subfolder "2" for file2.txt
        cmp = filecmp.dircmp(
            os.path.dirname(mock_subpackager_two.package.return_value),
            os.path.join(extract_dir, "2"),
        )
        assert not cmp.diff_files


@patch("nemo_run.core.packaging.hybrid.Context", MockContext)
def test_hybrid_packager_extract_at_root(mock_subpackager_one, mock_subpackager_two, tmp_path):
    hybrid = HybridPackager(
        sub_packagers={
            "1": mock_subpackager_one,
            "2": mock_subpackager_two,
        },
        extract_at_root=True,
    )
    with tempfile.TemporaryDirectory() as job_dir:
        output_tar = hybrid.package(Path(tmp_path), job_dir, "hybrid_test_extract")
        assert os.path.exists(output_tar)

        # Extract the tar and verify that files are extracted at the root
        extract_dir = os.path.join(job_dir, "hybrid_extracted")
        os.makedirs(extract_dir, exist_ok=True)
        subprocess.run(["tar", "-xzf", output_tar, "-C", extract_dir], check=True)

        file1 = os.path.join(extract_dir, "file1.txt")
        file2 = os.path.join(extract_dir, "file2.txt")
        assert os.path.exists(file1), f"Expected {file1} to exist, but it does not."
        assert os.path.exists(file2), f"Expected {file2} to exist, but it does not."

        with open(file1, "r") as f:
            content1 = f.read()
        with open(file2, "r") as f:
            content2 = f.read()

        assert content1 == "Content from packager one", f"Unexpected content in {file1}: {content1}"
        assert content2 == "Content from packager two", f"Unexpected content in {file2}: {content2}"


def _expected_member_name(prefix: str, rel: str) -> str:
    return f"{prefix}{rel}" if prefix else rel


@pytest.mark.parametrize("extract_at_root", [False, True])
@pytest.mark.parametrize("tar_format", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT])
def test_hybrid_packager_preserves_symlinks_hardlinks_dotfiles_and_modes(
    tmp_path, extract_at_root, tar_format
):
    src = tmp_path / "src"
    src.mkdir()
    script = src / "run.sh"
    script.write_bytes(b"#!/bin/sh\necho ok\n")
    script.chmod(0o755)
    (src / ".hidden").write_bytes(b"secret=1\n")
    os.link(script, src / "run_hard.sh")
    os.symlink("run.sh", src / "run_sym.sh")

    subarchive = tmp_path / "sub.tar.gz"
    with tarfile.open(subarchive, "w:gz", format=tar_format) as tf:
        tf.add(src, arcname=".")

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    folder_name = "v1.0+cuda,fp8"
    mock_pkg = MagicMock(spec=Packager)
    mock_pkg.package.return_value = str(subarchive)

    hybrid = HybridPackager(sub_packagers={folder_name: mock_pkg}, extract_at_root=extract_at_root)
    output = hybrid.package(src, str(job_dir), "bundle")

    assert list(job_dir.iterdir()) == [Path(output)]
    with tarfile.open(output, "r:gz") as tf:
        members = {str(PurePosixPath(m.name)): m for m in tf.getmembers()}

    prefix = "" if extract_at_root else f"{folder_name}/"
    assert _expected_member_name(prefix, ".hidden") in members
    assert members[_expected_member_name(prefix, "run.sh")].mode & 0o777 == 0o755

    sym = members[_expected_member_name(prefix, "run_sym.sh")]
    assert sym.issym()
    assert sym.linkname == "run.sh"

    hard = members[_expected_member_name(prefix, "run_hard.sh")]
    assert hard.islnk()
    assert str(PurePosixPath(hard.linkname)) == _expected_member_name(prefix, "run.sh")


@pytest.mark.parametrize("tar_format", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT])
def test_hybrid_packager_long_paths_pax_and_gnu(tmp_path, tar_format):
    src = tmp_path / "src"
    # Exceed 255-byte ustar limit after prefixing
    deep_dir = src / ("a" * 90) / ("b" * 90) / ("c" * 90)
    deep_dir.mkdir(parents=True)
    target = deep_dir / "target_file.txt"
    target.write_bytes(b"deep payload")
    long_sym = deep_dir / "long_sym.txt"
    long_target = "../" * 40 + "target_file.txt"
    os.symlink(long_target, long_sym)
    long_hard = deep_dir / "long_hard.txt"
    os.link(target, long_hard)

    subarchive = tmp_path / "deep.tar.gz"
    with tarfile.open(subarchive, "w:gz", format=tar_format) as tf:
        tf.add(src, arcname=".")

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    mock_pkg = MagicMock(spec=Packager)
    mock_pkg.package.return_value = str(subarchive)

    hybrid = HybridPackager(sub_packagers={"layer": mock_pkg}, extract_at_root=False)
    output = hybrid.package(src, str(job_dir), "deep_out")

    rel_dir = f"{'a' * 90}/{'b' * 90}/{'c' * 90}"
    rel_target = f"{rel_dir}/target_file.txt"
    rel_sym = f"{rel_dir}/long_sym.txt"
    rel_hard = f"{rel_dir}/long_hard.txt"

    with tarfile.open(output, "r:gz") as tf:
        members = {str(PurePosixPath(m.name)): m for m in tf.getmembers()}
        hard_member = members[f"layer/{rel_hard}"]
        target_member = members[f"layer/{rel_target}"]
        sym_member = members[f"layer/{rel_sym}"]

        # os.listdir order determines which of the two hardlinked paths holds the file payload
        if target_member.isfile():
            assert tf.extractfile(target_member).read() == b"deep payload"
            assert hard_member.islnk()
            assert hard_member.linkname == f"layer/{rel_target}"
            expected_target = f"layer/{rel_target}"
        else:
            assert hard_member.isfile()
            assert tf.extractfile(hard_member).read() == b"deep payload"
            assert target_member.islnk()
            assert target_member.linkname == f"layer/{rel_hard}"
            expected_target = f"layer/{rel_hard}"

    assert sym_member.issym()
    assert sym_member.linkname == long_target

    # Also verify end-to-end extraction with system tar
    extract_dir = tmp_path / "extracted"
    extract_dir.mkdir()
    subprocess.run(["tar", "-xzf", output, "-C", str(extract_dir)], check=True)
    assert (extract_dir / "layer" / rel_target).read_bytes() == b"deep payload"
    assert (extract_dir / "layer" / rel_hard).read_bytes() == b"deep payload"
    assert os.readlink(extract_dir / "layer" / rel_sym) == long_target
    assert expected_target.startswith("layer/")


def test_hybrid_packager_plain_tar_and_empty(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "plain.txt").write_bytes(b"uncompressed tar entry")
    plain_tar = tmp_path / "plain.tar"
    with tarfile.open(plain_tar, "w") as tf:
        tf.add(src / "plain.txt", arcname="plain.txt")

    gz_tar = tmp_path / "gz.tar.gz"
    (src / "gz.txt").write_bytes(b"compressed tar entry")
    with tarfile.open(gz_tar, "w:gz") as tf:
        tf.add(src / "gz.txt", arcname="gz.txt")

    p_plain = MagicMock(spec=Packager)
    p_plain.package.return_value = str(plain_tar)
    p_gz = MagicMock(spec=Packager)
    p_gz.package.return_value = str(gz_tar)

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    hybrid = HybridPackager(sub_packagers={"a": p_plain, "b": p_gz})
    output = hybrid.package(src, str(job_dir), "mixed")

    with tarfile.open(output, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers() if m.isfile()}
        assert set(members) == {"a/plain.txt", "b/gz.txt"}
        assert tf.extractfile(members["a/plain.txt"]).read() == b"uncompressed tar entry"
        assert tf.extractfile(members["b/gz.txt"]).read() == b"compressed tar entry"

    empty_job = tmp_path / "empty_job"
    empty_job.mkdir()
    empty_out = HybridPackager(sub_packagers={}).package(src, str(empty_job), "empty")
    with tarfile.open(empty_out, "r:gz") as tf:
        assert tf.getmembers() == []


def test_hybrid_packager_cleans_up_on_error(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "ok.txt").write_bytes(b"ok")
    sub1 = tmp_path / "sub1.tar.gz"
    with tarfile.open(sub1, "w:gz") as tf:
        tf.add(src / "ok.txt", arcname="ok.txt")

    job_dir = tmp_path / "job"
    job_dir.mkdir()

    p1 = MagicMock(spec=Packager)
    p1.package.return_value = str(sub1)
    p2 = MagicMock(spec=Packager)
    p2.package.side_effect = RuntimeError("boom")

    hybrid = HybridPackager(sub_packagers={"first": p1, "second": p2})
    with pytest.raises(RuntimeError, match="boom"):
        hybrid.package(src, str(job_dir), "fail_pkg")

    assert list(job_dir.iterdir()) == []
    assert not sub1.exists()
