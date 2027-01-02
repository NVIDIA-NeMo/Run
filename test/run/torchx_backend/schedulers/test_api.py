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

import pytest
from torchx.specs import AppDef, AppDryRunInfo, Role

from nemo_run.core.execution.base import Executor
from nemo_run.core.execution.docker import DockerExecutor
from nemo_run.core.execution.local import LocalExecutor
from nemo_run.core.execution.skypilot import SkypilotExecutor
from nemo_run.core.execution.slurm import SlurmExecutor
from nemo_run.run.torchx_backend.schedulers.api import (
    SchedulerMixin,
    get_executor_str,
)


class MockExecutor(Executor):
    def __init__(self, executor_str: str):
        self.executor_str = executor_str

    def __str__(self):
        return self.executor_str


# class MockRole:
#     def __init__(self, pre_proc_fn: Any = None):
#         self.pre_proc = pre_proc_fn


# class MockAppDef(AppDef):
#     def __init__(self, roles: list[MockRole]):
#         self.roles = roles


class MockSchedulerMixin(SchedulerMixin):
    backend: str = ""

    def _submit_dryrun(self, app: AppDef, cfg: Executor) -> AppDryRunInfo:
        return AppDryRunInfo(request="", fmt=repr)


@pytest.fixture
def mock_app_def():
    return AppDef(name="mock", roles=[Role(name="mock_role", image="")])


@pytest.mark.parametrize(
    "executor, expected_str",
    [
        (SlurmExecutor(account=""), "slurm_tunnel"),
        (SkypilotExecutor(job_dir=""), "skypilot"),
        (LocalExecutor(), "local_persistent"),
        (DockerExecutor(container_image=""), "docker_persistent"),
    ],
)
def test_get_executor_str(executor, expected_str):
    assert get_executor_str(executor) == expected_str


def test_submit_dryrun(mock_app_def):
    scheduler_mixin = MockSchedulerMixin()
    executor = MockExecutor("test_executor")
    dryrun_info = scheduler_mixin.submit_dryrun(mock_app_def, executor)
    assert dryrun_info._app == mock_app_def


def test_submit_dryrun_with_role_preproc(mock_app_def):
    def mock_preproc(backend, dryrun_info):
        return dryrun_info

    scheduler_mixin = MockSchedulerMixin()
    executor = MockExecutor("test_executor")
    dryrun_info = scheduler_mixin.submit_dryrun(mock_app_def, executor)
    assert dryrun_info._app == mock_app_def


def test_read_json_job_store_edge_cases(tmp_path):
    from nemo_run.run.torchx_backend.schedulers.api import read_json_job_store

    assert read_json_job_store(tmp_path / "missing.json") == {}

    empty = tmp_path / "empty.json"
    empty.write_text("")
    assert read_json_job_store(empty) == {}

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not-json")
    assert read_json_job_store(corrupt) == {}

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[1, 2, 3]")
    assert read_json_job_store(non_dict) == {}

    valid = tmp_path / "valid.json"
    valid.write_text('{"app1": {"job_status": "RUNNING"}}')
    assert read_json_job_store(valid) == {"app1": {"job_status": "RUNNING"}}


def test_update_json_job_store_skips_unchanged_writes(tmp_path):
    from nemo_run.run.torchx_backend.schedulers.api import (
        read_json_job_store,
        update_json_job_store,
    )

    store = tmp_path / ".jobs.json"
    update_json_job_store(store, lambda d: d.__setitem__("a", {"s": 1}) or True)
    mtime_before = store.stat().st_mtime_ns
    inode_before = store.stat().st_ino

    # Returning False skips disk write and temp file creation.
    update_json_job_store(store, lambda d: False)
    assert store.stat().st_mtime_ns == mtime_before
    assert store.stat().st_ino == inode_before
    assert read_json_job_store(store) == {"a": {"s": 1}}
    assert sorted(p.name for p in tmp_path.iterdir()) == [".jobs.json", ".jobs.json.lock"]


def test_update_json_job_store_cleans_temp_on_error(tmp_path):
    from nemo_run.run.torchx_backend.schedulers import api as sched_api

    store = tmp_path / ".jobs.json"
    sched_api.update_json_job_store(store, lambda d: d.__setitem__("a", {"v": 1}) or True)

    def failing_update(d):
        d["b"] = {"v": 2}
        return True

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            sched_api.json,
            "dumps",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        with pytest.raises(RuntimeError, match="boom"):
            sched_api.update_json_job_store(store, failing_update)

    assert sorted(p.name for p in tmp_path.iterdir()) == [".jobs.json", ".jobs.json.lock"]


def test_update_json_job_store_concurrent_threads_and_readers(tmp_path):
    import json
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from nemo_run.run.torchx_backend.schedulers.api import (
        read_json_job_store,
        update_json_job_store,
    )

    store = tmp_path / ".concurrent_jobs.json"
    stop_reader = threading.Event()
    reader_errors: list[Exception] = []
    reader_reads = 0

    def reader():
        nonlocal reader_reads
        while not stop_reader.is_set():
            if store.exists():
                try:
                    data = json.loads(store.read_text())
                    assert isinstance(data, dict)
                    reader_reads += 1
                except Exception as exc:
                    reader_errors.append(exc)

    def writer(tid: int):
        for i in range(15):
            key = f"t{tid}_{i}"
            update_json_job_store(store, lambda d, k=key: d.__setitem__(k, {"ok": True}) or True)

    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(writer, range(8)))
    finally:
        stop_reader.set()
        reader_thread.join(timeout=2)

    saved = read_json_job_store(store)
    assert len(saved) == 8 * 15
    assert reader_errors == []
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        ".concurrent_jobs.json",
        ".concurrent_jobs.json.lock",
    ]


def test_deserialize_job_entries_targeted_lookup():
    from unittest import mock

    import fiddle._src.experimental.dataclasses as fdl_dc

    from nemo_run.core.execution.dgxcloud import DGXCloudExecutor
    from nemo_run.core.serialization.zlib_json import ZlibJSONSerializer
    from nemo_run.run.torchx_backend.schedulers.api import deserialize_job_entries

    ex = DGXCloudExecutor(
        base_url="https://dgx.example.com",
        kube_apiserver_url="https://kube.dgx.example.com",
        client_id="cid",
        client_secret="csec",
        project_name="proj",
        container_image="img",
        pvc_nemo_run_dir="/workspace",
    )
    ser = ZlibJSONSerializer()
    serialized = ser.serialize(fdl_dc.convert_dataclasses_to_configs(ex, allow_post_init=True))
    data = {f"app_{i}": {"job_status": "RUNNING", "executor": serialized} for i in range(10)}
    data["bad_app"] = {"job_status": "RUNNING", "executor": "corrupt-payload"}

    # Missing app_id skips all deserialization.
    with mock.patch.object(ZlibJSONSerializer, "deserialize", wraps=ser.deserialize) as mock_deser:
        assert deserialize_job_entries(data, app_id="missing") == {}
        assert mock_deser.call_count == 0

    # Targeted app_id deserializes only that single entry.
    with mock.patch.object(ZlibJSONSerializer, "deserialize", wraps=ser.deserialize) as mock_deser:
        result = deserialize_job_entries(data, app_id="app_5")
        assert list(result.keys()) == ["app_5"]
        assert isinstance(result["app_5"]["executor"], DGXCloudExecutor)
        assert mock_deser.call_count == 1

    # Corrupt entry does not raise and preserves the key.
    corrupt_res = deserialize_job_entries(data, app_id="bad_app")
    assert "bad_app" in corrupt_res
    assert corrupt_res["bad_app"]["executor"] == "corrupt-payload"
