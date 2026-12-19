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

import os
from typing import Any, Optional

import jinja2

_WORKDIR_VOLUME_NAME = "nemo-run-workdir"


def with_pvc_volume(
    volumes: list[dict[str, Any]], claim_name: str
) -> tuple[list[dict[str, Any]], str]:
    """Return pod volumes that declare *claim_name*, and the declaring volume's name.

    A volume that already declares the claim is reused by name. Otherwise a new
    volume named ``nemo-run-workdir`` (suffixed ``-<n>`` when that name is taken)
    is appended. *volumes* itself is never mutated.

    Args:
        volumes: The pod's existing volume declarations.
        claim_name: The PersistentVolumeClaim the pod must declare.

    Returns:
        The volume list declaring *claim_name* and the name of that volume.
    """
    existing_name = next(
        (
            v["name"]
            for v in volumes
            if v.get("name") and v.get("persistentVolumeClaim", {}).get("claimName") == claim_name
        ),
        None,
    )
    if existing_name is not None:
        return list(volumes), existing_name
    taken = {v.get("name") for v in volumes}
    name, n = _WORKDIR_VOLUME_NAME, 0
    while name in taken:
        n += 1
        name = f"{_WORKDIR_VOLUME_NAME}-{n}"
    return [*volumes, {"name": name, "persistentVolumeClaim": {"claimName": claim_name}}], name


def fill_template(template_name: str, variables: dict, template_dir: Optional[str] = None) -> str:
    """Create a file from a Jinja template and return the filename."""
    assert template_name.endswith(".j2"), template_name
    template_dir = template_dir or os.path.join(os.path.dirname(__file__), "templates")
    template_path = os.path.join(template_dir, template_name)
    if not os.path.exists(template_path):
        raise FileNotFoundError(f'Template "{template_path}" does not exist.')
    with open(template_path, "r", encoding="utf-8") as fin:
        template = fin.read()

    j2_template = jinja2.Environment(
        loader=jinja2.FileSystemLoader(template_dir),
    ).from_string(template)
    content = j2_template.render(**variables)
    return content
