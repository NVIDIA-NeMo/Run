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

import filecmp
import os
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from nemo_run.core.packaging.pattern import PatternPackager
from test.conftest import MockContext


@pytest.mark.parametrize("spaced_part", ["job_dir", "name"])
@patch("nemo_run.core.packaging.pattern.Context", MockContext)
def test_package_with_spaces_in_output_path(tmp_path, spaced_part):
    source = tmp_path / "source"
    source.mkdir()
    (source / "input.txt").write_text("training input")
    job_dir = tmp_path / ("job output" if spaced_part == "job_dir" else "job")
    job_dir.mkdir()
    name = "training package" if spaced_part == "name" else "training"
    packager = PatternPackager(include_pattern=str(source / "*"), relative_path=str(source))

    output = packager.package(source, str(job_dir), name)

    assert output == str(job_dir / f"{name}.tar.gz")
    with tarfile.open(output) as archive:
        assert archive.getnames() == ["input.txt"]
        assert archive.extractfile("input.txt").read() == b"training input"
    assert not Path(output + ".tmp").exists()


@patch("nemo_run.core.packaging.pattern.Context", MockContext)
def test_package_with_include_pattern_rel_path(tmpdir):
    # Create extra files in a separate directory
    (tmpdir / "extra").mkdir()
    with open(tmpdir / "extra" / "extra_file1.txt", "w") as f:
        f.write("Extra file 1")
    with open(tmpdir / "extra" / "extra_file2.txt", "w") as f:
        f.write("Extra file 2")

    packager = PatternPackager(include_pattern=str(tmpdir / "extra/*"), relative_path=str(tmpdir))
    with tempfile.TemporaryDirectory() as job_dir:
        output_file = packager.package(Path(tmpdir), job_dir, "test_package")
        assert os.path.exists(output_file)
        subprocess.check_call(shlex.split(f"mkdir -p {os.path.join(job_dir, 'extracted_output')}"))
        subprocess.check_call(
            shlex.split(
                f"tar -xvzf {output_file} -C {os.path.join(job_dir, 'extracted_output')} --ignore-zeros"
            ),
        )
        cmp = filecmp.dircmp(
            os.path.join(tmpdir, "extra"),
            os.path.join(job_dir, "extracted_output", "extra"),
        )
        assert cmp.left_list == cmp.right_list
        assert not cmp.diff_files


@patch("nemo_run.core.packaging.pattern.Context", MockContext)
def test_package_with_multi_include_pattern_rel_path(tmpdir):
    # Create extra files in a separate directory
    (tmpdir / "extra").mkdir()
    with open(tmpdir / "extra" / "extra_file1.txt", "w") as f:
        f.write("Extra file 1")
    with open(tmpdir / "extra" / "extra_file2.txt", "w") as f:
        f.write("Extra file 2")

    include_pattern = [str(tmpdir / "extra/extra_file1.txt"), str(tmpdir / "extra/extra_file2.txt")]
    relative_path = [str(tmpdir), str(tmpdir)]

    packager = PatternPackager(include_pattern=include_pattern, relative_path=relative_path)
    with tempfile.TemporaryDirectory() as job_dir:
        output_file = packager.package(Path(tmpdir), job_dir, "test_package")
        assert os.path.exists(output_file)
        subprocess.check_call(shlex.split(f"mkdir -p {os.path.join(job_dir, 'extracted_output')}"))
        subprocess.check_call(
            shlex.split(
                f"tar -xvzf {output_file} -C {os.path.join(job_dir, 'extracted_output')} --ignore-zeros"
            ),
        )
        cmp = filecmp.dircmp(
            os.path.join(tmpdir, "extra"),
            os.path.join(job_dir, "extracted_output", "extra"),
        )
        assert cmp.left_list == cmp.right_list
        assert not cmp.diff_files


def test_pattern_packager_does_not_mutate_fields(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("alpha")
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    packager = PatternPackager(include_pattern=str(source / "*.txt"), relative_path=str(source))
    assert isinstance(packager.include_pattern, str)
    assert isinstance(packager.relative_path, str)

    output = packager.package(source, str(job_dir), "immut")
    assert isinstance(packager.include_pattern, str)
    assert isinstance(packager.relative_path, str)
    with tarfile.open(output, "r:gz") as archive:
        assert archive.getnames() == ["a.txt"]


def test_pattern_packager_spaces_in_source_and_recursive_glob(tmp_path):
    source = tmp_path / "my source dir"
    sub = source / "sub dir"
    nested = sub / "nested"
    nested.mkdir(parents=True)
    (sub / "file 1.txt").write_text("one")
    (nested / "file 2.txt").write_text("two")
    job_dir = tmp_path / "job dir"
    job_dir.mkdir()

    packager = PatternPackager(include_pattern=f"{sub}/**", relative_path=str(source))
    output = packager.package(source, str(job_dir), "globbed")

    with tarfile.open(output, "r:gz") as archive:
        names = sorted(archive.getnames())
        assert names == ["sub dir/file 1.txt", "sub dir/nested/file 2.txt"]
        assert archive.extractfile("sub dir/file 1.txt").read() == b"one"
        assert archive.extractfile("sub dir/nested/file 2.txt").read() == b"two"


def test_pattern_packager_empty_directory_and_empty_pattern(tmp_path):
    source = tmp_path / "empty_src"
    source.mkdir()
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    p1 = PatternPackager(include_pattern=str(source / "*"), relative_path=str(source))
    with pytest.raises(FileNotFoundError):
        p1.package(source, str(job_dir), "no_match")
    assert list(job_dir.iterdir()) == []

    p2 = PatternPackager(include_pattern=str(source), relative_path=str(source))
    out2 = p2.package(source, str(job_dir), "empty_dir")
    with tarfile.open(out2, "r:gz") as archive:
        assert archive.getmembers() == []

    p3 = PatternPackager(include_pattern="", relative_path=str(source))
    out3 = p3.package(source, str(job_dir), "empty_pat")
    with tarfile.open(out3, "r:gz") as archive:
        assert archive.getmembers() == []


def test_pattern_packager_many_distinct_relative_paths_fallback(tmp_path):
    num_groups = 70
    rel_dirs = []
    for i in range(num_groups):
        d = tmp_path / f"dir_{i:03d}"
        d.mkdir()
        (d / f"f_{i:03d}.txt").write_text(f"content-{i}")
        rel_dirs.append(str(d))

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    packager = PatternPackager(
        include_pattern=[str(Path(d) / "*") for d in rel_dirs],
        relative_path=rel_dirs,
    )
    output = packager.package(tmp_path, str(job_dir), "many_groups")

    with tarfile.open(output, "r:gz") as archive:
        members = {
            m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()
        }
        assert len(members) == num_groups
        assert members["f_000.txt"] == b"content-0"
        assert members["f_069.txt"] == b"content-69"
    assert list(job_dir.iterdir()) == [Path(output)]
