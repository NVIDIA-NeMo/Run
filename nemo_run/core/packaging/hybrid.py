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

import os
from dataclasses import dataclass, field
from pathlib import Path

from invoke.context import Context

from nemo_run.core.packaging._streaming import (
    atomic_output_file,
    open_gzip_tar_writer,
    open_tar_reader,
    stream_remap_tar,
    write_empty_tar,
)
from nemo_run.core.packaging.base import Packager


@dataclass(kw_only=True)
class HybridPackager(Packager):
    """
    A packager that combines multiple other packagers into one final archive.
    Each subpackager is mapped to a target directory name, which will become
    the top-level folder under which that packager's content is placed.

    If `extract_at_root` is True, the contents of each sub-packager are extracted
    directly at the root of the final archive (i.e. without being nested in a subfolder).
    """

    sub_packagers: dict[str, Packager] = field(default_factory=dict)
    extract_at_root: bool = False

    def package(self, path: Path, job_dir: str, name: str) -> str:
        final_tar_gz = os.path.join(job_dir, f"{name}.tar.gz")
        if os.path.exists(final_tar_gz):
            return final_tar_gz

        with atomic_output_file(final_tar_gz) as raw_out, open_gzip_tar_writer(raw_out) as out_fp:
            for folder_name, packager in self.sub_packagers.items():
                subarchive_path = packager.package(path, job_dir, f"{name}_{folder_name}")
                if not subarchive_path:
                    continue

                prefix = None if self.extract_at_root else folder_name.rstrip("/")
                try:
                    with open_tar_reader(subarchive_path) as in_fp:
                        stream_remap_tar(in_fp, out_fp, prefix=prefix)
                finally:
                    if os.path.exists(subarchive_path):
                        os.remove(subarchive_path)

            write_empty_tar(out_fp)

        return final_tar_gz


__all__ = ["Context", "HybridPackager"]
