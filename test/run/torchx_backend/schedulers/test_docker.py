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

import json
import os
import tempfile
from unittest import mock

import pytest
from torchx.schedulers.api import AppDryRunInfo
from torchx.specs import AppDef, Role
from torchx.specs.api import AppState

from nemo_run.core.execution.docker import DockerExecutor
from nemo_run.run.torchx_backend.schedulers.docker import (
    DockerContainer,
    DockerJobRequest,
    PersistentDockerScheduler,
    create_scheduler,
)


@pytest.fixture
def mock_app_def():
    return AppDef(name="test_app", roles=[Role(name="test_role", image="ubuntu:latest")])


@pytest.fixture
def docker_executor():
    return DockerExecutor(container_image="ubuntu:latest", job_dir=tempfile.mkdtemp())


@pytest.fixture
def docker_scheduler():
    with mock.patch("subprocess.check_output") as mock_check_output:
        mock_check_output.return_value = b"Docker version 20.10.0, build abcdef\n"
        scheduler = create_scheduler(session_name="test_session")
        yield scheduler


def test_create_scheduler():
    with mock.patch("subprocess.check_output") as mock_check_output:
        mock_check_output.return_value = b"Docker version 20.10.0, build abcdef\n"
        scheduler = create_scheduler(session_name="test_session")
        assert isinstance(scheduler, PersistentDockerScheduler)
        assert scheduler.session_name == "test_session"


def test_submit_dryrun(docker_scheduler, mock_app_def, docker_executor):
    with mock.patch.object(DockerExecutor, "package") as mock_package:
        mock_package.return_value = None

        dryrun_info = docker_scheduler._submit_dryrun(mock_app_def, docker_executor)
        assert isinstance(dryrun_info, AppDryRunInfo)
        assert dryrun_info.request is not None


def test_check_docker_version_success():
    with mock.patch("subprocess.check_output") as mock_check_output:
        mock_check_output.return_value = b"Docker version 20.10.0, build abcdef\n"

        scheduler = create_scheduler(session_name="test_session")
        assert isinstance(scheduler, PersistentDockerScheduler)


def test_docker_scheduler_methods(docker_scheduler):
    # Test that basic methods exist
    assert hasattr(docker_scheduler, "_submit_dryrun")
    assert hasattr(docker_scheduler, "schedule")
    assert hasattr(docker_scheduler, "describe")
    assert hasattr(docker_scheduler, "log_iter")
    assert hasattr(docker_scheduler, "close")


def test_cancel_existing_without_request_is_noop():
    docker_scheduler = object.__new__(PersistentDockerScheduler)
    docker_scheduler._DockerWorkspaceMixin__docker_client = mock.Mock()
    docker_scheduler._scheduled_reqs = []

    with mock.patch.object(DockerJobRequest, "load", return_value=None):
        docker_scheduler._cancel_existing("app-id")


def test_cancel_existing_persists_terminal_status(tmp_path):
    docker_scheduler = object.__new__(PersistentDockerScheduler)
    docker_scheduler._DockerWorkspaceMixin__docker_client = mock.Mock()
    docker_scheduler._scheduled_reqs = []
    container = mock.Mock(name="container")
    container.name = "task-1-0"
    request = mock.Mock()
    request.id = "app-id"
    request.executor.job_dir = str(tmp_path)
    request.containers = [container]

    with mock.patch.object(DockerJobRequest, "load", return_value=request):
        docker_scheduler._cancel_existing("app-id")

    container.delete.assert_called_once_with(client=docker_scheduler._docker_client, id="app-id")
    status = json.loads((tmp_path / "status_task-1-0.out").read_text())
    assert status == {"id": "app-id", "exit_code": "1"}


def test_schedule(docker_scheduler, mock_app_def, docker_executor):
    with (
        mock.patch.object(DockerExecutor, "package") as mock_package,
        mock.patch.object(DockerContainer, "run") as mock_run,
    ):
        mock_package.return_value = None
        mock_run.return_value = mock.Mock()

        # Set job_name on executor
        docker_executor.job_name = "test_job"

        dryrun_info = docker_scheduler._submit_dryrun(mock_app_def, docker_executor)
        docker_scheduler.schedule(dryrun_info)

        mock_package.assert_called_once()
        mock_run.assert_called_once()


@pytest.mark.parametrize("failure", ["launch", "save"])
def test_schedule_rolls_back_started_containers(docker_scheduler, docker_executor, failure):
    docker_scheduler._DockerWorkspaceMixin__docker_client = mock.Mock()
    containers = [
        DockerContainer(name=name, command=["train"], executor=docker_executor, extra_env={})
        for name in ("leader", "worker", "last")
    ]
    req = DockerJobRequest(id="train", executor=docker_executor, containers=containers)
    started = [mock.Mock(), mock.Mock()]
    # An auto-removed worker must not prevent rollback of the leader.
    started[1].remove.side_effect = RuntimeError("already gone")
    error = OSError(failure)
    if failure == "save":
        started.append(mock.Mock())

    with (
        mock.patch.object(DockerExecutor, "package"),
        mock.patch.object(DockerContainer, "run", side_effect=[*started, error]),
        mock.patch.object(req, "save", side_effect=error) as save,
        pytest.raises(OSError) as exc,
    ):
        docker_scheduler.schedule(AppDryRunInfo(req, repr))

    assert exc.value is error
    assert save.call_count == (1 if failure == "save" else 0)
    for container in started:
        container.remove.assert_called_once_with(force=True)
    assert not docker_scheduler._scheduled_reqs


def test_close_does_not_remove_a_replacement(docker_scheduler, docker_executor):
    from docker.errors import NotFound

    client = mock.Mock()
    docker_scheduler._DockerWorkspaceMixin__docker_client = client
    container = DockerContainer(
        name="worker", command=["train"], executor=docker_executor, extra_env={}
    )
    req = DockerJobRequest(id="train", executor=docker_executor, containers=[container])
    started = mock.Mock()
    replacement = mock.Mock()
    with (
        mock.patch.object(DockerExecutor, "package"),
        mock.patch.object(DockerContainer, "run", return_value=started),
        mock.patch.object(req, "save"),
    ):
        docker_scheduler.schedule(AppDryRunInfo(req, repr))

    # The worker auto-removed. Another scheduler retried the same dryrun,
    # so looking it up by job ID and name now returns a different container.
    started.remove.side_effect = NotFound("worker has exited")
    client.containers.list.return_value = [replacement]
    docker_scheduler.close()
    docker_scheduler.close()
    replacement.remove.assert_not_called()
    started.remove.assert_called_once_with(force=True)


def test_close_retries_only_failed_removals(docker_scheduler, docker_executor):
    docker_scheduler._DockerWorkspaceMixin__docker_client = mock.Mock()
    containers = [
        DockerContainer(name=name, command=["train"], executor=docker_executor, extra_env={})
        for name in ("leader", "worker")
    ]
    req = DockerJobRequest(id="train", executor=docker_executor, containers=containers)
    leader, worker = mock.Mock(), mock.Mock()
    client = docker_scheduler._docker_client
    client.containers.list.side_effect = [[leader], [worker], [], [worker]]
    worker.remove.side_effect = [RuntimeError("temporarily unavailable"), None]
    with (
        mock.patch.object(DockerExecutor, "package"),
        mock.patch.object(DockerContainer, "run", side_effect=[leader, worker]),
        mock.patch.object(req, "save"),
    ):
        docker_scheduler.schedule(AppDryRunInfo(req, repr))

    docker_scheduler.close()
    leader.remove.assert_called_once_with(force=True)
    worker.remove.assert_called_once_with(force=True)
    docker_scheduler.close()
    leader.remove.assert_called_once_with(force=True)
    assert worker.remove.call_args_list == [mock.call(force=True), mock.call(force=True)]
    client.containers.list.assert_not_called()
    assert not docker_scheduler._scheduled_reqs


def test_describe(docker_scheduler, docker_executor):
    with (
        mock.patch.object(DockerJobRequest, "load") as mock_load,
        mock.patch.object(DockerContainer, "get_container") as mock_get_container,
    ):
        mock_load.return_value = DockerJobRequest(
            id="test_session___test_role___test_container_id",
            executor=docker_executor,
            containers=[
                DockerContainer(
                    name="test_role",
                    command=["test"],
                    executor=docker_executor,
                    extra_env={},
                )
            ],
        )
        mock_get_container.return_value = None

        response = docker_scheduler.describe("test_session___test_role___test_container_id")
        assert response is not None
        assert response.app_id == "test_session___test_role___test_container_id"
        assert "UNKNOWN" in str(response.state)
        assert len(response.roles) == 1


def test_describe_running(docker_scheduler, docker_executor):
    with (
        mock.patch.object(DockerJobRequest, "load") as mock_load,
        mock.patch.object(DockerContainer, "get_container") as mock_get_container,
        mock.patch.object(PersistentDockerScheduler, "_get_app_state") as mock_get_app_state,
    ):
        container = DockerContainer(
            name="test_role",
            command=["test"],
            executor=docker_executor,
            extra_env={},
        )
        mock_load.return_value = DockerJobRequest(
            id="test_session___test_role___test_container_id",
            executor=docker_executor,
            containers=[container],
        )
        mock_get_container.return_value = container
        mock_get_app_state.return_value = AppState.RUNNING

        response = docker_scheduler.describe("test_session___test_role___test_container_id")
        assert response is not None
        assert response.app_id == "test_session___test_role___test_container_id"
        assert "RUNNING" in str(response.state)
        assert len(response.roles) == 1


def test_describe_failed(docker_scheduler, docker_executor):
    with (
        mock.patch.object(DockerJobRequest, "load") as mock_load,
        mock.patch.object(DockerContainer, "get_container") as mock_get_container,
        mock.patch.object(PersistentDockerScheduler, "_get_app_state") as mock_get_app_state,
    ):
        container = DockerContainer(
            name="test_role",
            command=["test"],
            executor=docker_executor,
            extra_env={},
        )
        req = DockerJobRequest(
            id="test_session___test_role___test_container_id",
            executor=docker_executor,
            containers=[container],
        )
        mock_load.return_value = req
        mock_get_container.return_value = container
        mock_get_app_state.return_value = None
        status_file = os.path.join(req.executor.job_dir, f"status_{req.containers[0].name}.out")

        with open(status_file, "w") as f:
            f.write(json.dumps({"exit_code": 1}))

        response = docker_scheduler.describe(req.id)
        assert response is not None
        assert response.app_id == req.id
        assert "FAILED" in str(response.state)
        assert len(response.roles) == 1


@pytest.mark.xfail
def test_describe_failure_not_detected(docker_scheduler, docker_executor):
    with (
        mock.patch.object(DockerJobRequest, "load") as mock_load,
        mock.patch.object(DockerContainer, "get_container") as mock_get_container,
        mock.patch.object(PersistentDockerScheduler, "_get_app_state") as mock_get_app_state,
    ):
        container = DockerContainer(
            name="test_role",
            command=["test"],
            executor=docker_executor,
            extra_env={},
        )
        req = DockerJobRequest(
            id="test_session___test_role___test_container_id",
            executor=docker_executor,
            containers=[container],
        )
        mock_load.return_value = req
        mock_get_container.return_value = container
        mock_get_app_state.return_value = None
        status_file = os.path.join(req.executor.job_dir, f"status_{req.containers[0].name}.out")

        with open(status_file, "w") as f:
            f.write(json.dumps({"exit_code": 1}))

        response = docker_scheduler.describe(req.id)
        assert response is not None
        assert response.app_id == req.id
        assert "SUCCEEDED" in str(response.state)
        assert len(response.roles) == 1


def test_save_and_get_job_dirs():
    with tempfile.TemporaryDirectory() as temp_dir:
        from nemo_run.config import set_nemorun_home

        set_nemorun_home(temp_dir)

        from nemo_run.run.torchx_backend.schedulers.docker import DockerJobRequest

        executor = DockerExecutor(
            container_image="test:latest",
            job_dir=temp_dir,
        )

        req = DockerJobRequest(
            id="test_app_id",
            executor=executor,
            containers=[
                DockerContainer(
                    name="test_role",
                    command=["test"],
                    executor=executor,
                    extra_env={},
                )
            ],
        )
        req.save()

        loaded_req = DockerJobRequest.load("test_app_id")
        assert loaded_req is not None
        assert loaded_req.id == "test_app_id"
        assert isinstance(loaded_req.executor, DockerExecutor)


def test_run_opts(docker_scheduler):
    opts = docker_scheduler._run_opts()
    assert "copy_env" in str(opts)
    assert "env" in str(opts)
    assert "privileged" in str(opts)


def test_log_iter(docker_scheduler, docker_executor):
    with (
        mock.patch.object(DockerJobRequest, "load") as mock_load,
        mock.patch.object(DockerContainer, "get_container") as mock_get_container,
    ):
        mock_load.return_value = DockerJobRequest(
            id="test_session___test_role___test_container_id",
            executor=docker_executor,
            containers=[
                DockerContainer(
                    name="test_role",
                    command=["test"],
                    executor=docker_executor,
                    extra_env={},
                )
            ],
        )
        container_mock = mock.Mock()
        container_mock.logs = mock.Mock(return_value=["log1", "log2"])
        mock_get_container.return_value = container_mock

        logs = list(
            docker_scheduler.log_iter("test_session___test_role___test_container_id", "test_role")
        )
        assert logs == ["log1", "log2"]
        assert mock_get_container.call_count == 1
        assert container_mock.logs.call_count == 1


def test_close(docker_scheduler):
    with mock.patch.object(DockerContainer, "delete") as mock_delete:
        docker_scheduler._scheduled_reqs = []  # No requests to clean up
        docker_scheduler.close()
        mock_delete.assert_not_called()  # No cleanup needed since no requests
