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

import tempfile
from unittest import mock
from unittest.mock import MagicMock

import pytest
from torchx.schedulers.api import AppDryRunInfo
from torchx.specs import AppDef, AppState, Role

from nemo_run.core.execution.dgxcloud import DGXCloudExecutor, DGXCloudState
from nemo_run.run.torchx_backend.schedulers.dgxcloud import (
    DGX_STATES,
    DGXCloudScheduler,
    create_scheduler,
)


@pytest.fixture
def mock_app_def():
    return AppDef(
        name="test_app", roles=[Role(name="test_role", image="nvcr.io/nvidia/nemo:latest")]
    )


@pytest.fixture
def dgx_cloud_executor():
    return DGXCloudExecutor(
        base_url="https://dgx.example.com",
        kube_apiserver_url="https://127.0.0.1:443",
        client_id="test_app_id",
        client_secret="test_secret",
        project_name="test_project",
        container_image="nvcr.io/nvidia/test:latest",
        pvc_nemo_run_dir="/workspace/nemo_run",
        job_dir=tempfile.mkdtemp(),
    )


@pytest.fixture
def dgx_cloud_scheduler():
    return create_scheduler(session_name="test_session")


def test_create_scheduler():
    scheduler = create_scheduler(session_name="test_session")
    assert isinstance(scheduler, DGXCloudScheduler)
    assert scheduler.session_name == "test_session"


def test_submit_dryrun(dgx_cloud_scheduler, mock_app_def, dgx_cloud_executor):
    # Mock any external calls that might be made
    with mock.patch.object(DGXCloudExecutor, "package") as mock_package:
        mock_package.return_value = None

        dryrun_info = dgx_cloud_scheduler._submit_dryrun(mock_app_def, dgx_cloud_executor)
        assert isinstance(dryrun_info, AppDryRunInfo)
        assert dryrun_info.request is not None


def test_dgx_cloud_scheduler_methods(dgx_cloud_scheduler):
    # Test that basic methods exist
    assert hasattr(dgx_cloud_scheduler, "_submit_dryrun")
    assert hasattr(dgx_cloud_scheduler, "schedule")
    assert hasattr(dgx_cloud_scheduler, "describe")
    assert hasattr(dgx_cloud_scheduler, "_cancel_existing")
    assert hasattr(dgx_cloud_scheduler, "_validate")


def test_schedule(dgx_cloud_scheduler, mock_app_def, dgx_cloud_executor):
    with (
        mock.patch.object(DGXCloudExecutor, "package") as mock_package,
        mock.patch.object(DGXCloudExecutor, "launch") as mock_launch,
    ):
        mock_package.return_value = None
        mock_launch.return_value = ("test_job_id", "RUNNING")

        # Set job_name and experiment_id on executor
        dgx_cloud_executor.job_name = "test_job"
        dgx_cloud_executor.experiment_id = "test_experiment"

        dryrun_info = dgx_cloud_scheduler._submit_dryrun(mock_app_def, dgx_cloud_executor)
        app_id = dgx_cloud_scheduler.schedule(dryrun_info)

        assert app_id == "test_experiment___test_role___test_job_id"
        mock_package.assert_called_once()
        mock_launch.assert_called_once()


def test_describe(dgx_cloud_scheduler, dgx_cloud_executor):
    with (
        mock.patch(
            "nemo_run.run.torchx_backend.schedulers.dgxcloud._get_job_dirs"
        ) as mock_get_job_dirs,
        mock.patch.object(DGXCloudExecutor, "status") as mock_status,
    ):
        mock_get_job_dirs.return_value = {
            "test_experiment___test_role___test_job_id": {
                "job_status": "RUNNING",
                "job_id": "test_job_id",
                "executor": dgx_cloud_executor,
            }
        }
        mock_status.return_value = "RUNNING"

        response = dgx_cloud_scheduler.describe("test_experiment___test_role___test_job_id")
        assert response is not None
        assert response.app_id == "test_experiment___test_role___test_job_id"
        assert len(response.roles) == 1
        assert response.roles[0].name == "test_role"


def test_cancel_existing(dgx_cloud_scheduler, dgx_cloud_executor):
    with (
        mock.patch(
            "nemo_run.run.torchx_backend.schedulers.dgxcloud._get_job_dirs"
        ) as mock_get_job_dirs,
        mock.patch.object(DGXCloudExecutor, "cancel") as mock_cancel,
    ):
        mock_get_job_dirs.return_value = {
            "test_experiment___test_role___test_job_id": {
                "job_status": "RUNNING",
                "job_id": "test_job_id",
                "executor": dgx_cloud_executor,
            }
        }

        dgx_cloud_scheduler._cancel_existing("test_experiment___test_role___test_job_id")
        mock_cancel.assert_called_once_with("test_job_id")


def test_save_and_get_job_dirs():
    with tempfile.TemporaryDirectory() as temp_dir:
        from nemo_run.config import set_nemorun_home

        set_nemorun_home(temp_dir)

        from nemo_run.run.torchx_backend.schedulers.dgxcloud import _get_job_dirs, _save_job_dir

        executor = DGXCloudExecutor(
            base_url="https://test.com",
            kube_apiserver_url="https://127.0.0.1:443",
            client_id="test_id",
            client_secret="test_secret",
            project_name="test_project",
            container_image="test:latest",
            job_dir=temp_dir,
            pvc_nemo_run_dir="/workspace/nemo_run",
        )

        _save_job_dir("test_app_id", "RUNNING", executor, job_id="actual_job_id")
        job_dirs = _get_job_dirs()

        assert "test_app_id" in job_dirs
        assert job_dirs["test_app_id"]["job_id"] == "actual_job_id"
        assert isinstance(job_dirs["test_app_id"]["executor"], DGXCloudExecutor)


def test_log_iter(dgx_cloud_scheduler, dgx_cloud_executor):
    with mock.patch(
        "nemo_run.run.torchx_backend.schedulers.dgxcloud._get_job_dirs"
    ) as mock_get_job_dirs:
        mock_get_job_dirs.return_value = {
            "test_session___test_role___test_container_id": {
                "job_status": "RUNNING",
                "job_id": "test_job_id",
                "executor": dgx_cloud_executor,
            }
        }

        dgx_cloud_executor.fetch_logs = MagicMock()
        dgx_cloud_executor.fetch_logs.return_value = ["log2", "log3"]

        logs = list(
            dgx_cloud_scheduler.log_iter(
                "test_session___test_role___test_container_id", "test_role"
            )
        )
        assert logs == ["log2", "log3"]


def test_describe_uses_stored_job_id_not_split(dgx_cloud_scheduler, dgx_cloud_executor):
    # Regression test: when a role name ends with '_', splitting app_id on '___'
    # produces a job_id with a spurious leading '_' (e.g. role 'W-foo_' + sep '___'
    # gives '____' which splits into 'role_' and '_job_id'). describe() must use
    # the job_id stored at schedule time, not re-derive it from the app_id string.
    real_job_id = "48db46d2-ae56-4c9d-9abd-ba0d873e50eb"
    # role name ending with '_' triggers the collision
    app_id = f"experiment___role_name___{real_job_id}"

    with (
        mock.patch(
            "nemo_run.run.torchx_backend.schedulers.dgxcloud._get_job_dirs"
        ) as mock_get_job_dirs,
        mock.patch.object(
            DGXCloudExecutor, "status", return_value=DGXCloudState.RUNNING
        ) as mock_status,
    ):
        mock_get_job_dirs.return_value = {
            app_id: {
                "job_status": "RUNNING",
                "job_id": real_job_id,
                "executor": dgx_cloud_executor,
            }
        }

        response = dgx_cloud_scheduler.describe(app_id)
        assert response is not None
        mock_status.assert_called_once_with(real_job_id)


def test_unknown_state_maps_to_pending_not_failed():
    # DGXCloudState.UNKNOWN must map to PENDING so transient API errors during
    # job startup do not cause wait_and_exit() to treat the job as terminal.
    assert DGX_STATES[DGXCloudState.UNKNOWN] == AppState.PENDING


def test_describe_returns_pending_when_status_is_none(dgx_cloud_scheduler, dgx_cloud_executor):
    # Regression test: executor.status() returns None when the auth token is
    # missing or the API call fails transiently right after job submission.
    # describe() must return PENDING so the wait loop keeps polling.
    with (
        mock.patch(
            "nemo_run.run.torchx_backend.schedulers.dgxcloud._get_job_dirs"
        ) as mock_get_job_dirs,
        mock.patch.object(DGXCloudExecutor, "status", return_value=None),
    ):
        mock_get_job_dirs.return_value = {
            "test_experiment___test_role___test_job_id": {
                "job_status": "RUNNING",
                "job_id": "test_job_id",
                "executor": dgx_cloud_executor,
            }
        }

        response = dgx_cloud_scheduler.describe("test_experiment___test_role___test_job_id")
        assert response is not None
        assert response.state == AppState.PENDING


def test_describe_returns_pending_when_status_is_unknown(dgx_cloud_scheduler, dgx_cloud_executor):
    # Regression test: the DGXCloud API transiently returns "Unknown" before a
    # job is visible (e.g. HTTP 404 right after submission). describe() must
    # return PENDING so the wait loop keeps polling instead of failing.
    with (
        mock.patch(
            "nemo_run.run.torchx_backend.schedulers.dgxcloud._get_job_dirs"
        ) as mock_get_job_dirs,
        mock.patch.object(DGXCloudExecutor, "status", return_value=DGXCloudState.UNKNOWN),
    ):
        mock_get_job_dirs.return_value = {
            "test_experiment___test_role___test_job_id": {
                "job_status": "RUNNING",
                "job_id": "test_job_id",
                "executor": dgx_cloud_executor,
            }
        }

        response = dgx_cloud_scheduler.describe("test_experiment___test_role___test_job_id")
        assert response is not None
        assert response.state == AppState.PENDING


def test_log_iter_str(dgx_cloud_scheduler, dgx_cloud_executor):
    with mock.patch(
        "nemo_run.run.torchx_backend.schedulers.dgxcloud._get_job_dirs"
    ) as mock_get_job_dirs:
        mock_get_job_dirs.return_value = {
            "test_session___test_role___test_container_id": {
                "job_status": "RUNNING",
                "job_id": "test_job_id",
                "executor": dgx_cloud_executor,
            }
        }

        dgx_cloud_executor.fetch_logs = MagicMock()
        dgx_cloud_executor.fetch_logs.return_value = "log2\nlog3"

        logs = list(
            dgx_cloud_scheduler.log_iter(
                "test_session___test_role___test_container_id", "test_role"
            )
        )
        assert logs == ["log2\n", "log3"]


def test_save_and_get_job_dirs_concurrent_and_targeted(dgx_cloud_executor, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from nemo_run.run.torchx_backend.schedulers.dgxcloud import _get_job_dirs, _save_job_dir

    store = tmp_path / ".dgx_jobs.json"
    store.write_text("")

    with mock.patch("nemo_run.run.torchx_backend.schedulers.dgxcloud.DGX_JOB_DIRS", str(store)):
        assert _get_job_dirs() == {}

        def worker(tid: int):
            for i in range(5):
                app_id = f"exp_{tid}___role___job_{i}"
                _save_job_dir(app_id, "RUNNING", dgx_cloud_executor, job_id=f"job_{i}")

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker, range(6)))

        all_jobs = _get_job_dirs()
        assert len(all_jobs) == 30

        target = "exp_2___role___job_3"
        one = _get_job_dirs(app_id=target)
        assert list(one.keys()) == [target]
        assert isinstance(one[target]["executor"], DGXCloudExecutor)
        assert _get_job_dirs(app_id="missing") == {}

        # No stray .tmp files left in directory.
        names = sorted(p.name for p in tmp_path.iterdir())
        assert names == [".dgx_jobs.json", ".dgx_jobs.json.lock"]


def test_unknown_app_id_does_not_raise_in_cancel_or_log_iter(dgx_cloud_scheduler):
    with mock.patch(
        "nemo_run.run.torchx_backend.schedulers.dgxcloud._get_job_dirs", return_value={}
    ):
        dgx_cloud_scheduler._cancel_existing("exp___role___job_0")
        assert dgx_cloud_scheduler.log_iter("exp___role___job_0", "role") == [""]
