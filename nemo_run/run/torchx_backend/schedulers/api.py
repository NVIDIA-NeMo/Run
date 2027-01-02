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

import json
import logging
import os
import tempfile
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, Type

import fiddle as fdl
from torchx.specs import AppDef, AppDryRunInfo

from nemo_run.core.execution.base import Executor
from nemo_run.core.execution.dgxcloud import DGXCloudExecutor
from nemo_run.core.execution.docker import DockerExecutor
from nemo_run.core.execution.kubeflow import KubeflowExecutor
from nemo_run.core.execution.lepton import LeptonExecutor
from nemo_run.core.execution.local import LocalExecutor
from nemo_run.core.execution.nvcre import NvcreExecutor
from nemo_run.core.execution.skypilot import SkypilotExecutor
from nemo_run.core.execution.skypilot_jobs import SkypilotJobsExecutor
from nemo_run.core.execution.slurm import SlurmExecutor
from nemo_run.core.serialization.zlib_json import ZlibJSONSerializer

try:
    import fcntl
except ModuleNotFoundError:
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger(__name__)

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}


def _get_thread_lock(lock_path: str) -> threading.Lock:
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(lock_path)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[lock_path] = lock
        return lock


@contextmanager
def job_store_lock(path: str | os.PathLike[str]) -> Iterator[str]:
    """Serialize read-modify-replace on a JSON job store across threads and processes.

    Locks a dedicated sidecar ``<path>.lock`` file (plus a per-path in-process
    thread lock) so replacing the store atomically via ``os.replace`` never
    invalidates mutual exclusion on a swapped inode.
    """
    store_path = os.path.abspath(os.fspath(path))
    os.makedirs(os.path.dirname(store_path), exist_ok=True)
    lock_path = f"{store_path}.lock"

    with _get_thread_lock(lock_path):
        if fcntl is None:
            yield store_path
            return
        with open(lock_path, "a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield store_path
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)


def read_json_job_store(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a JSON job-registry file, returning an empty dict if missing or empty."""
    store_path = os.fspath(path)
    try:
        with open(store_path, "r") as f:
            raw = f.read()
        if not raw:
            return {}
        data = json.loads(raw)
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def update_json_job_store(
    path: str | os.PathLike[str],
    update_fn: Callable[[dict[str, Any]], bool],
) -> None:
    """Atomically read, update, and persist a JSON job-registry file.

    ``update_fn`` receives the current mapping and returns ``True`` to write
    the updated mapping atomically via a same-directory temp file and
    ``os.replace``, or ``False`` to skip disk I/O when nothing changed.
    """
    with job_store_lock(path) as store_path:
        apps = read_json_job_store(store_path)
        if not update_fn(apps):
            return

        payload = json.dumps(apps, separators=(",", ":"))
        parent = os.path.dirname(store_path)
        prefix = f".{os.path.basename(store_path)}."
        fd, temp_path = tempfile.mkstemp(dir=parent, prefix=prefix, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fp:
                fp.write(payload)
            os.replace(temp_path, store_path)
        except BaseException:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            raise


def deserialize_job_entries(
    data: dict[str, Any],
    app_id: Optional[str] = None,
) -> dict[str, Any]:
    """Deserialize serialized executor configs in a loaded job registry.

    When ``app_id`` is provided, only that entry is deserialized (O(1) instead
    of deserializing every historical job in the registry).
    """
    if app_id is not None:
        entry = data.get(app_id)
        if entry is None:
            return {}
        targets: dict[str, Any] = {app_id: entry}
    else:
        targets = data

    if not targets:
        return targets

    serializer = ZlibJSONSerializer()
    for entry in targets.values():
        if not isinstance(entry, dict):
            continue
        raw_executor = entry.get("executor")
        if raw_executor is None:
            continue
        try:
            entry["executor"] = fdl.build(serializer.deserialize(raw_executor))
        except Exception as e:
            log.debug("Failed to deserialize executor: %s", e)

    return targets


EXECUTOR_MAPPING: dict[Type[Executor], str] = {
    SlurmExecutor: "slurm_tunnel",
    SkypilotExecutor: "skypilot",
    SkypilotJobsExecutor: "skypilot_jobs",
    LocalExecutor: "local_persistent",
    DockerExecutor: "docker_persistent",
    DGXCloudExecutor: "dgx_cloud",
    LeptonExecutor: "lepton",
    KubeflowExecutor: "kubeflow",
    NvcreExecutor: "nvcre",
}

REVERSE_EXECUTOR_MAPPING: dict[str, Type[Executor]] = {
    "slurm_tunnel": SlurmExecutor,
    "skypilot": SkypilotExecutor,
    "skypilot_jobs": SkypilotJobsExecutor,
    "local_persistent": LocalExecutor,
    "docker_persistent": DockerExecutor,
    "dgx_cloud": DGXCloudExecutor,
    "lepton": LeptonExecutor,
    "kubeflow": KubeflowExecutor,
    "nvcre": NvcreExecutor,
}


def get_executor_str(executor: Executor) -> str:
    """
    Maps the executor config class to the underlying executor identifier.
    """
    return EXECUTOR_MAPPING[executor.__class__]


class SchedulerMixin:
    def submit_dryrun(self, app: AppDef, cfg: Executor) -> AppDryRunInfo:
        dryrun_info = self._submit_dryrun(app, cfg)  # type: ignore
        for role in app.roles:
            dryrun_info = role.pre_proc(self.backend, dryrun_info)  # type: ignore
        dryrun_info._app = app
        return dryrun_info
