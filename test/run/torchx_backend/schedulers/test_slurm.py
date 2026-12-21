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

import csv
import json
import logging
import os
import tempfile
import threading
from unittest import mock

import pytest
from torchx.schedulers.api import AppDryRunInfo
from torchx.specs import AppDef, AppState, Role

from nemo_run.core.execution.slurm import SlurmBatchRequest, SlurmExecutor
from nemo_run.core.tunnel.client import LocalTunnel, SSHTunnel
from nemo_run.exceptions import PersistentSacctFailure
from nemo_run.run.torchx_backend.schedulers.slurm import (
    MAX_CONSECUTIVE_SACCT_FAILURES,
    SlurmTunnelScheduler,
    TunnelLogIterator,
    _get_job_dirs,
    create_scheduler,
)


@pytest.fixture
def mock_app_def():
    return AppDef(name="test_app", roles=[Role(name="test_role", image="")])


@pytest.fixture
def temp_dir():
    return tempfile.mkdtemp()


@pytest.fixture
def slurm_executor(temp_dir):
    return SlurmExecutor(
        account="test_account",
        job_dir=temp_dir,
        nodes=1,
        ntasks_per_node=1,
        tunnel=LocalTunnel(job_dir=temp_dir),
    )


@pytest.fixture
def slurm_scheduler():
    return create_scheduler(session_name="test_session")


@pytest.fixture
def temp_job_dirs_file():
    """Create a temporary file for SLURM_JOB_DIRS."""
    temp_dir = tempfile.mkdtemp()
    temp_file = os.path.join(temp_dir, "slurm_jobs")
    with open(temp_file, "w"):
        pass  # Create empty file
    yield temp_file
    # Cleanup
    try:
        os.unlink(temp_file)
        os.rmdir(temp_dir)
    except (OSError, FileNotFoundError) as e:
        logging.error(f"Error during cleanup: {e}")


def test_create_scheduler():
    scheduler = create_scheduler(session_name="test_session")
    assert isinstance(scheduler, SlurmTunnelScheduler)
    assert scheduler.session_name == "test_session"

    # Test with experiment parameter
    mock_exp = mock.MagicMock()
    scheduler = create_scheduler(session_name="test_session", experiment=mock_exp)
    assert scheduler.experiment == mock_exp


def test_initialize_tunnel(slurm_scheduler):
    # Test with new tunnel
    tunnel = LocalTunnel(job_dir=tempfile.mkdtemp())
    slurm_scheduler._initialize_tunnel(tunnel)
    assert slurm_scheduler.tunnel is tunnel  # Use 'is' instead of '=='

    # Test with existing tunnel in experiment
    exp = mock.MagicMock()
    exp.tunnels = {tunnel.key: tunnel}
    slurm_scheduler.experiment = exp

    # Use the same tunnel object to avoid comparison issues
    slurm_scheduler._initialize_tunnel(tunnel)
    assert slurm_scheduler.tunnel is tunnel

    # Test with same tunnel
    slurm_scheduler._initialize_tunnel(tunnel)
    assert slurm_scheduler.tunnel is tunnel


@mock.patch("nemo_run.core.execution.utils.fill_template")
def test_submit_dryrun(mock_fill_template, slurm_scheduler, mock_app_def, slurm_executor):
    mock_fill_template.return_value = "#!/bin/bash\n# Mock script content"

    with mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"):
        slurm_scheduler.tunnel = mock.MagicMock()

        with (
            mock.patch.object(SlurmExecutor, "package"),
            mock.patch("builtins.open", mock.mock_open()),
        ):
            # Use a mock for the actual AppDryRunInfo
            mock_dryrun_info = mock.MagicMock(spec=AppDryRunInfo)
            mock_dryrun_info.request = mock.MagicMock(spec=SlurmBatchRequest)

            with mock.patch.object(
                SlurmTunnelScheduler, "_submit_dryrun", return_value=mock_dryrun_info
            ):
                dryrun_info = slurm_scheduler._submit_dryrun(mock_app_def, slurm_executor)
                assert dryrun_info.request is not None


def test_schedule(slurm_scheduler, slurm_executor):
    mock_request = mock.MagicMock()
    mock_request.cmd = ["sbatch", "--requeue", "--parsable"]

    dryrun_info = mock.MagicMock()
    dryrun_info.request = mock_request
    slurm_executor.experiment_id = "test_exp_id"

    # Directly mock the tunnel.run method and patching the strip method's return value
    with (
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
        mock.patch("nemo_run.run.torchx_backend.schedulers.slurm._save_job_dir"),
        mock.patch.object(SlurmTunnelScheduler, "_poll_job_start_time"),
    ):
        # Create a fresh mock tunnel for each test to avoid interference
        mock_tunnel = mock.MagicMock()
        run_result = mock.MagicMock()
        # Use a simple string but with a mocked strip method
        run_result.stdout = mock.MagicMock()
        run_result.stdout.strip.return_value = "12345"
        mock_tunnel.run.return_value = run_result
        slurm_scheduler.tunnel = mock_tunnel

        result = slurm_scheduler.schedule(dryrun_info)
        assert result == "12345"
        # Verify the run was called with the expected arguments
        mock_tunnel.run.assert_called_once()


@pytest.fixture
def slurm_batch_request(slurm_executor):
    slurm_executor.experiment_id = "demo"
    slurm_executor.poll_estimated_start_time = False
    return SlurmBatchRequest(
        launch_cmd=["sbatch", "--parsable"],
        jobs=["train"],
        command_groups=[["echo", "train"]],
        executor=slurm_executor,
        max_retries=0,
        extra_env={},
    )


def test_cluster_qualified_handle(
    slurm_scheduler, slurm_executor, slurm_batch_request, tmp_path, mocker
):
    """The handle from sbatch --parsable includes the selected cluster."""
    mocker.patch(
        "nemo_run.run.torchx_backend.schedulers.slurm.SLURM_JOB_DIRS", str(tmp_path / "jobs")
    )
    slurm_executor.job_details.folder = str(tmp_path)

    with mock.patch.object(LocalTunnel, "run") as run:
        run.return_value.stdout = "12345;gpu-west\n"
        app_id = slurm_scheduler.schedule(AppDryRunInfo(slurm_batch_request, repr))
        assert app_id == "12345;gpu-west"
        assert app_id in _get_job_dirs()

        run.return_value.stdout = "JobID|State|JobName\n12345|RUNNING|train.worker\n"
        response = slurm_scheduler.describe(app_id)
        assert response.app_id == app_id
        assert response.state == AppState.RUNNING
        assert run.call_args.args[0].startswith("sacct --parsable2 --clusters=gpu-west -j 12345")

        run.return_value.stdout = "12345|2026-01-01T10:00:00|RUNNING"
        run.return_value.return_code = 0
        slurm_scheduler._poll_job_start_time(app_id, slurm_executor.tunnel, threading.Event())
        assert run.call_args.args[0] == (
            "squeue --start --noheader --clusters=gpu-west -j 12345 -o '%i|%S|%T'"
        )

        slurm_scheduler._cancel_existing(app_id)
        run.assert_called_with("scancel --clusters=gpu-west 12345", hide=False)


@pytest.mark.parametrize("clusters", [["west"], ["east", "west"]])
@pytest.mark.parametrize("state", ["RUNNING", ["RUNNING"]])
def test_list_preserves_registered_cluster(slurm_scheduler, tmp_path, mocker, clusters, state):
    """A listed handle must still select the job returned by sbatch."""
    tunnel = LocalTunnel(job_dir=str(tmp_path))
    slurm_scheduler.tunnel = tunnel
    jobs = {"314": (str(tmp_path), tunnel, "log-*"), "314;west": (str(tmp_path), tunnel, "log-*")}
    mocker.patch("nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs", return_value=jobs)
    rows = [{"job_id": 314, "cluster": c, "state": {"current": state}} for c in clusters]
    with mock.patch.object(LocalTunnel, "run") as run:
        run.return_value.stdout = json.dumps({"jobs": rows})
        apps = slurm_scheduler.list()
        assert [app.app_id for app in apps] == [f"314;{c}" for c in clusters]
        assert apps[-1].state == AppState.RUNNING
        slurm_scheduler._cancel_existing(apps[-1].app_id)
        run.assert_called_with("scancel --clusters=west 314", hide=False)


def test_list_single_cluster_preserves_bare_registration(slurm_scheduler, tmp_path, mocker):
    tunnel = LocalTunnel(job_dir=str(tmp_path))
    slurm_scheduler.tunnel = tunnel
    registry = mocker.patch(
        "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs",
        return_value={"314": (str(tmp_path), tunnel, "log-*")},
    )
    job = {"job_id": 314, "cluster": "west", "state": {"current": "RUNNING"}}
    with mock.patch.object(LocalTunnel, "run") as run:
        run.return_value.stdout = json.dumps({"jobs": [job]})
        assert slurm_scheduler.list()[0].app_id == "314"
        registry.side_effect = OSError("registry unavailable")
        assert slurm_scheduler.list()[0].app_id == "314;west"


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ({"host": "east"}, "314;west"),
        ({"user": "other"}, "314;west"),
        ({"port": 2222}, "314;west"),
        ({}, "314"),
    ],
)
def test_list_bare_id_is_local_to_login(slurm_scheduler, tmp_path, mocker, target, expected):
    login = {"host": "west", "user": "alice"}
    slurm_scheduler.tunnel = SSHTunnel(job_dir=str(tmp_path), **login)
    saved = SSHTunnel(job_dir=str(tmp_path / "old"), **(login | target))
    mocker.patch(
        "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs",
        return_value={"314": (saved.job_dir, saved, "log-*")},
    )
    job = {"job_id": 314, "cluster": "west", "state": {"current": "RUNNING"}}
    with mock.patch.object(SSHTunnel, "run") as run:
        run.return_value.stdout = json.dumps({"jobs": [job]})
        app = slurm_scheduler.list()[0]
        assert app.app_id == expected
        slurm_scheduler._cancel_existing(app.app_id)
        if expected == "314":
            run.assert_called_with("scancel 314", hide=False)
        else:
            # The only registration belongs to an unrelated job.
            run.assert_called_once()


def test_cluster_qualified_log_path(slurm_scheduler, slurm_executor, mocker):
    app_id = "12345;gpu-west"
    mocker.patch(
        "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs",
        return_value={app_id: ("/jobs/train", slurm_executor.tunnel, "log-*_%j.out")},
    )
    iterator = mocker.patch("nemo_run.run.torchx_backend.schedulers.slurm.TunnelLogIterator")
    slurm_scheduler.log_iter(app_id, "train")
    assert iterator.call_args.args[:2] == (app_id, "/jobs/train/sbatch_train_12345.out")

    # The remote glob also expands %j, while status needs the complete handle.
    scheduler = mock.Mock()
    scheduler.describe.return_value = mock.Mock(state=AppState.SUCCEEDED)
    scheduler.tunnel.run.return_value.stdout = "log-train_12345.out"
    logs = TunnelLogIterator(app_id, "out", "/jobs", scheduler, ls_term="log-*_%j.out")
    logs._check_finished()
    scheduler.describe.assert_called_once_with(app_id)
    scheduler.tunnel.run.assert_called_once_with("ls -1 log-*_12345.out 2> /dev/null", warn=True)


def test_cluster_qualified_dependency(slurm_executor):
    slurm_executor.dependencies = [
        "slurm_tunnel://run/12345;gpu-west",
        "slurm_tunnel://run/456;gpu-west",
    ]
    assert slurm_executor.parse_deps() == ["12345", "456"]


@pytest.mark.parametrize(
    "parent,clusters,expected_cluster",
    [
        ("314;west", "east,west", "west"),
        ("314;west", None, "west"),
        ("67108863;west", "all", "west"),
        ("67108865;west", "east,west", None),  # Federated job ID
        ("314", "east,west", None),
    ],
)
@pytest.mark.parametrize("ray", [False, True])
def test_dependency_placement(
    slurm_scheduler,
    slurm_executor,
    slurm_batch_request,
    mocker,
    parent,
    clusters,
    expected_cluster,
    ray,
):
    slurm_executor.dependencies = [f"slurm_tunnel://demo/{parent}"]
    options = {"clusters": clusters} if clusters else {}
    slurm_executor.additional_parameters = options.copy()
    if ray:
        from nemo_run.run.ray.slurm import SlurmRayRequest

        slurm_batch_request = SlurmRayRequest(
            name="train",
            cluster_dir=slurm_executor.job_dir,
            template_name="ray.sub.j2",
            executor=slurm_executor,
            launch_cmd=["sbatch", "--parsable"],
        )
    script = slurm_batch_request.materialize()
    assert f"#SBATCH --clusters={expected_cluster or clusters}\n" in script
    assert script.count("#SBATCH --clusters=") == 1
    save = mocker.patch("nemo_run.run.torchx_backend.schedulers.slurm._save_job_dir")
    if ray:
        # Another request may reuse this executor after the script was rendered.
        slurm_executor.job_details.folder = "/other/request"
    with mock.patch.object(LocalTunnel, "run") as run:
        run.return_value.stdout = "456;west"
        slurm_scheduler.schedule(AppDryRunInfo(slurm_batch_request, repr))
    if ray:
        assert save.call_args.args[0] == "456;west"
        assert save.call_args.args[3] == os.path.join(slurm_executor.job_dir, "logs", "log*")
    args = run.call_args.args[0].split()
    assert f"--dependency=afterok:{parent.partition(';')[0]}" in args
    assert [a for a in args if a.startswith("--clusters=")] == (
        [f"--clusters={expected_cluster}"] if expected_cluster else []
    )
    assert slurm_executor.additional_parameters == options


@pytest.mark.parametrize(
    "parents,clusters",
    [
        (["314;west", "314;east"], "west,east"),
        (["314;west", "315"], "west,east"),
        (["314;west"], "east"),
    ],
)
def test_conflicting_dependency_clusters(slurm_executor, slurm_batch_request, parents, clusters):
    slurm_executor.dependencies = [f"slurm_tunnel://demo/{parent}" for parent in parents]
    slurm_executor.additional_parameters = {"clusters": clusters}
    with pytest.raises(ValueError, match="cluster"):
        slurm_batch_request.materialize()


def test_cancel_existing(slurm_scheduler):
    # Test with non-existing app_id
    with mock.patch("nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs", return_value={}):
        result = slurm_scheduler._cancel_existing("non_existing_id")
        assert result is None

    # Test with existing app_id
    job_dirs = {"existing_id": ("/path/to/job", LocalTunnel(job_dir="/path/to/tunnel"), "log*")}
    with (
        mock.patch(
            "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs", return_value=job_dirs
        ),
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
    ):
        slurm_scheduler.tunnel = mock.MagicMock()
        slurm_scheduler._cancel_existing("existing_id")
        slurm_scheduler.tunnel.run.assert_called_with("scancel existing_id", hide=False)


def test_describe(slurm_scheduler):
    # Test with non-existing app_id
    with mock.patch("nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs", return_value={}):
        result = slurm_scheduler.describe("non_existing_id")
        assert result is None

    # Test with existing app_id but no output
    job_dirs = {"existing_id": ("/path/to/job", LocalTunnel(job_dir="/path/to/tunnel"), "log*")}
    with (
        mock.patch(
            "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs", return_value=job_dirs
        ),
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
    ):
        slurm_scheduler.tunnel = mock.MagicMock()
        slurm_scheduler.tunnel.run.return_value.stdout = "Header"

        result = slurm_scheduler.describe("existing_id")
        assert result is None

    # Test with proper output
    sacct_output = "JobID|State|JobName\nexisting_id|COMPLETED|test.test_app.test_role"
    with (
        mock.patch(
            "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs", return_value=job_dirs
        ),
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
        mock.patch.object(csv, "DictReader") as mock_reader,
    ):
        slurm_scheduler.tunnel = mock.MagicMock()
        slurm_scheduler.tunnel.run.return_value.stdout = sacct_output
        mock_reader.return_value = [
            {"JobID": "existing_id", "State": "COMPLETED", "JobName": "test.test_app.test_role"}
        ]

        result = slurm_scheduler.describe("existing_id")
        assert result is not None
        assert result.app_id == "existing_id"
        assert result.state == AppState.SUCCEEDED
        assert len(result.roles) == 1
        assert result.roles[0].name == "test_role"


def test_list(slurm_scheduler):
    slurm_scheduler.tunnel = mock.MagicMock()
    json_output = json.dumps({"jobs": [{"job_id": 12345, "state": {"current": "COMPLETED"}}]})
    slurm_scheduler.tunnel.run.return_value.stdout = json_output

    result = slurm_scheduler.list()
    assert len(result) == 1
    assert result[0].app_id == "12345"
    assert result[0].state == AppState.SUCCEEDED


def test_log_iter(slurm_scheduler):
    # Test with non-existing app_id
    with mock.patch("nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs", return_value={}):
        result = list(slurm_scheduler.log_iter("non_existing_id", "test_role"))
        assert len(result) == 1
        assert "Failed getting logs" in result[0]

    # Test with existing app_id
    job_dirs = {"existing_id": ("/path/to/job", LocalTunnel(job_dir="/path/to/tunnel"), "log*")}
    with (
        mock.patch(
            "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs", return_value=job_dirs
        ),
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
        mock.patch.object(
            TunnelLogIterator, "__iter__", return_value=iter(["log line 1", "log line 2"])
        ),
    ):
        slurm_scheduler.tunnel = mock.MagicMock()

        result = list(slurm_scheduler.log_iter("existing_id", "test_role"))
        assert len(result) == 2
        assert result[0] == "log line 1"
        assert result[1] == "log line 2"


def test_tunnel_log_iterator():
    # Create minimal mocks for faster testing
    scheduler = mock.Mock()
    app_id = "12345"
    log_file = "/path/to/log"
    remote_dir = "/remote/path"

    # Test init directly
    iterator = TunnelLogIterator(app_id, log_file, remote_dir, scheduler, should_tail=False)
    assert iterator._app_id == app_id
    assert iterator._log_file == log_file
    assert iterator._app_finished is True

    # Check app finished states in one test
    scheduler.describe.side_effect = [
        None,  # App not found
        mock.Mock(state=AppState.SUCCEEDED),  # Terminal state
        mock.Mock(state=AppState.RUNNING),  # Running state
    ]

    # Test app not found
    iterator._check_finished()
    assert iterator._app_finished is True

    # Test terminal state
    iterator._app_finished = False
    iterator._check_finished()
    assert iterator._app_finished is True

    # Test running state
    iterator._app_finished = False
    scheduler.tunnel = mock.Mock()
    scheduler.tunnel.run.return_value.stdout = "/remote/path/log.out"

    # Use patch without calling os.path
    with mock.patch("os.path.splitext", return_value=(".log", ".out")):
        iterator._check_finished()
        assert iterator._app_finished is False


@mock.patch("nemo_run.run.torchx_backend.schedulers.slurm.SLURM_JOB_DIRS", "mock_job_dirs_path")
def test_get_job_dirs():
    # Single test using direct file manipulation instead of complex mocks
    with tempfile.TemporaryDirectory() as temp_dir:
        job_dirs_file = os.path.join(temp_dir, "job_dirs")

        with mock.patch(
            "nemo_run.run.torchx_backend.schedulers.slurm.SLURM_JOB_DIRS", job_dirs_file
        ):
            # Test with no file
            assert _get_job_dirs() == {}

            # Test with valid content
            with open(job_dirs_file, "w") as f:
                f.write(
                    '12345 = log*,/path/to/job,LocalTunnel,{"job_dir": "/path/to/tunnel", "packaging_jobs": {}}\n'
                )

            # Mock json.loads only once
            with mock.patch(
                "json.loads", return_value={"job_dir": "/path/to/tunnel", "packaging_jobs": {}}
            ):
                result = _get_job_dirs()
                assert "12345" in result
                assert result["12345"][0] == "/path/to/job"
                assert isinstance(result["12345"][1], LocalTunnel)
                assert result["12345"][2] == "log*"

                # Test invalid line format
                with open(job_dirs_file, "w") as f:
                    f.write("invalid line\n")
                result = _get_job_dirs()
                assert result == {}

                # Test exception handling
                with open(job_dirs_file, "w") as f:
                    f.write('12345 = log*,/path/to/job,LocalTunnel,{"invalid": "json"}\n')

                with mock.patch("json.loads", side_effect=Exception("Invalid JSON")):
                    result = _get_job_dirs()
                    assert result == {}


def test_get_job_dirs_retries_on_permission_error(tmp_path, mocker):
    """Transient PermissionError should be retried with exponential backoff; success on 3rd attempt returns data."""
    mock_sleep = mocker.patch("time.sleep")
    mock_open = mocker.mock_open(read_data="")
    mock_open.side_effect = [
        PermissionError("[Errno 1] Operation not permitted"),
        PermissionError("[Errno 1] Operation not permitted"),
        mock_open.return_value,
    ]
    mocker.patch("builtins.open", mock_open)

    result = _get_job_dirs(retries=5)
    assert result == {}
    assert mock_open.call_count == 3
    # Exponential backoff: attempt 0 -> sleep(1), attempt 1 -> sleep(2)
    assert mock_sleep.call_args_list == [mock.call(1), mock.call(2)]


def test_get_job_dirs_raises_after_exhausting_retries(mocker):
    """PermissionError should be re-raised after all retries are exhausted."""
    mocker.patch("time.sleep")
    mocker.patch("builtins.open", side_effect=PermissionError("[Errno 1] Operation not permitted"))

    with pytest.raises(PermissionError):
        _get_job_dirs(retries=3)


def test_describe_returns_unknown_on_persistent_permission_error(slurm_scheduler, mocker):
    """describe() should return UNKNOWN state when _get_job_dirs() raises OSError, not propagate."""
    from torchx.specs import AppState

    mocker.patch(
        "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs",
        side_effect=PermissionError("[Errno 1] Operation not permitted"),
    )

    result = slurm_scheduler.describe("12345")
    assert result is not None
    assert result.state == AppState.UNKNOWN


def test_describe_returns_unknown_on_sacct_exception(slurm_scheduler, mocker):
    """Regression: transient sacct failure (e.g. after hours of polling) must not
    propagate an exception and kill the wait loop. describe() should return UNKNOWN
    (non-terminal) so polling continues until the job completes."""
    from torchx.specs import AppState

    job_dirs = {"12345": ("/path/to/job", LocalTunnel(job_dir="/path/to/tunnel"), "log*")}
    mocker.patch(
        "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs",
        return_value=job_dirs,
    )
    mocker.patch.object(SlurmTunnelScheduler, "_initialize_tunnel")

    slurm_scheduler.tunnel = mock.MagicMock()
    slurm_scheduler.tunnel.run.side_effect = Exception("sacct: command failed")

    result = slurm_scheduler.describe("12345")
    assert result is not None
    assert result.state == AppState.UNKNOWN


def test_describe_raises_persistent_sacct_failure_after_threshold(slurm_scheduler, mocker):
    """After MAX_CONSECUTIVE_SACCT_FAILURES consecutive sacct exceptions, describe() must
    raise PersistentSacctFailure so the caller can cancel the job instead of spinning forever."""
    job_dirs = {"12345": ("/path/to/job", LocalTunnel(job_dir="/path/to/tunnel"), "log*")}
    mocker.patch(
        "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs",
        return_value=job_dirs,
    )
    mocker.patch.object(SlurmTunnelScheduler, "_initialize_tunnel")

    slurm_scheduler.tunnel = mock.MagicMock()
    slurm_scheduler.tunnel.run.side_effect = Exception("sacct: command failed")

    for _ in range(MAX_CONSECUTIVE_SACCT_FAILURES - 1):
        result = slurm_scheduler.describe("12345")
        assert result.state == AppState.UNKNOWN

    with pytest.raises(PersistentSacctFailure, match="12345"):
        slurm_scheduler.describe("12345")


def test_describe_resets_sacct_failure_counter_on_success(slurm_scheduler, mocker):
    """A successful sacct call must reset the consecutive failure counter so that
    subsequent transient failures start fresh."""
    job_dirs = {"12345": ("/path/to/job", LocalTunnel(job_dir="/path/to/tunnel"), "log*")}
    mocker.patch(
        "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs",
        return_value=job_dirs,
    )
    mocker.patch.object(SlurmTunnelScheduler, "_initialize_tunnel")

    slurm_scheduler.tunnel = mock.MagicMock()

    # Fail just below the threshold
    slurm_scheduler.tunnel.run.side_effect = Exception("sacct: command failed")
    for _ in range(MAX_CONSECUTIVE_SACCT_FAILURES - 1):
        slurm_scheduler.describe("12345")

    # Recover — sacct returns valid output
    header = "JobID|JobName|State|ExitCode"
    row = "12345|exp.master|RUNNING|0:0"
    success_result = mock.MagicMock()
    success_result.stdout = f"{header}\n{row}"
    slurm_scheduler.tunnel.run.side_effect = None
    slurm_scheduler.tunnel.run.return_value = success_result
    slurm_scheduler.describe("12345")

    assert slurm_scheduler._consecutive_sacct_failures.get("12345", 0) == 0

    # Fail again — counter should restart from 1, not trigger threshold immediately
    slurm_scheduler.tunnel.run.side_effect = Exception("sacct: command failed")
    result = slurm_scheduler.describe("12345")
    assert result.state == AppState.UNKNOWN
    assert slurm_scheduler._consecutive_sacct_failures["12345"] == 1


def test_schedule_with_dependencies(slurm_scheduler, slurm_executor):
    mock_request = mock.MagicMock()
    mock_request.cmd = ["sbatch", "--requeue", "--parsable"]

    dryrun_info = mock.MagicMock()
    dryrun_info.request = mock_request
    slurm_executor.experiment_id = "test_exp_id"
    slurm_executor.dependencies = ["slurm://54321/master/0"]

    # Directly mock the methods we need instead of patching LocalTunnel.run
    with (
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
        mock.patch.object(SlurmExecutor, "parse_deps", return_value=["54321"]),
        mock.patch("nemo_run.run.torchx_backend.schedulers.slurm._save_job_dir"),
        mock.patch.object(SlurmTunnelScheduler, "_poll_job_start_time"),
    ):
        # Create a fresh mock tunnel for testing
        mock_tunnel = mock.MagicMock()
        run_result = mock.MagicMock()
        run_result.stdout = mock.MagicMock()
        run_result.stdout.strip.return_value = "12345"
        mock_tunnel.run.return_value = run_result
        slurm_scheduler.tunnel = mock_tunnel

        result = slurm_scheduler.schedule(dryrun_info)
        assert result == "12345"
        # Verify the run was called with the expected arguments
        mock_tunnel.run.assert_called_once()


def test_ray_template_executor(slurm_scheduler, slurm_executor, temp_dir):
    """Test that executor.ray_template selects the correct template."""
    from nemo_run.config import USE_WITH_RAY_CLUSTER_KEY
    from nemo_run.run.ray.slurm import SlurmRayRequest

    # Create a Ray-enabled app
    app_def = AppDef(
        name="test_ray_app",
        roles=[Role(name="test_role", image="", entrypoint="python", args=["script.py"])],
        metadata={USE_WITH_RAY_CLUSTER_KEY: True},
    )
    custom_template_path = os.path.join(temp_dir, "custom_ray.sub.j2")
    with open(custom_template_path, "w", encoding="utf-8") as f:
        f.write("#!/bin/bash\n# Custom template")

    with (
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
        mock.patch.object(SlurmExecutor, "package"),
        mock.patch("builtins.open", mock.mock_open()),
    ):
        slurm_scheduler.tunnel = mock.MagicMock()

        # Test default template name (ray.sub.j2)
        assert slurm_executor.ray_template == "ray.sub.j2"
        with mock.patch("nemo_run.core.execution.utils.fill_template") as mock_fill:
            mock_fill.return_value = "#!/bin/bash\n# Mock script"
            dryrun_info = slurm_scheduler._submit_dryrun(app_def, slurm_executor)
            assert isinstance(dryrun_info.request, SlurmRayRequest)
            assert dryrun_info.request.template_name == "ray.sub.j2"

        # Test custom template name via executor
        custom_executor = SlurmExecutor(
            account="test_account",
            job_dir=temp_dir,
            nodes=1,
            ntasks_per_node=1,
            tunnel=LocalTunnel(job_dir=temp_dir),
            ray_template="ray_enroot.sub.j2",
        )
        with mock.patch("nemo_run.core.execution.utils.fill_template") as mock_fill:
            mock_fill.return_value = "#!/bin/bash\n# Mock script"
            dryrun_info = slurm_scheduler._submit_dryrun(app_def, custom_executor)
            assert isinstance(dryrun_info.request, SlurmRayRequest)
            assert dryrun_info.request.template_name == "ray_enroot.sub.j2"

        path_executor = SlurmExecutor(
            account="test_account",
            job_dir=temp_dir,
            nodes=1,
            ntasks_per_node=1,
            tunnel=LocalTunnel(job_dir=temp_dir),
            ray_template=custom_template_path,
        )
        with mock.patch("nemo_run.core.execution.utils.fill_template") as mock_fill:
            mock_fill.return_value = "#!/bin/bash\n# Mock script"
            dryrun_info = slurm_scheduler._submit_dryrun(app_def, path_executor)
            assert isinstance(dryrun_info.request, SlurmRayRequest)
            assert dryrun_info.request.template_name == "custom_ray.sub.j2"
            assert dryrun_info.request.template_dir == temp_dir


def test_heterogeneous_ray_cluster_run_as_group(slurm_scheduler, temp_dir):
    """Test that run_as_group is automatically set for heterogeneous Ray clusters."""
    from nemo_run.config import USE_WITH_RAY_CLUSTER_KEY
    from nemo_run.run.ray.slurm import SlurmRayRequest

    # Create executor with heterogeneous job configuration
    executor = SlurmExecutor(
        account="test_account",
        job_dir=temp_dir,
        heterogeneous=True,
        tunnel=LocalTunnel(job_dir=temp_dir),
    )
    executor.resource_group = [
        SlurmExecutor.ResourceRequest(
            packager=mock.MagicMock(),
            nodes=2,
            ntasks_per_node=8,
            gpus_per_node=8,
            container_image="nvcr.io/nvidia/pytorch:24.01-py3",
            container_mounts=[],
            het_group_index=0,
        ),
        SlurmExecutor.ResourceRequest(
            packager=mock.MagicMock(),
            nodes=1,
            ntasks_per_node=1,
            gpus_per_node=0,
            container_image="nvcr.io/nvidia/pytorch:24.01-py3",
            container_mounts=[],
            het_group_index=1,
        ),
    ]

    # Create a Ray-enabled app with 2 roles (matching resource groups)
    app_def = AppDef(
        name="test_ray_het_app",
        roles=[
            Role(name="ray_cluster", image="", entrypoint="python", args=["train.py"]),
            Role(name="auxiliary", image="", entrypoint="python", args=["monitor.py"]),
        ],
        metadata={USE_WITH_RAY_CLUSTER_KEY: True},
    )

    with (
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
        mock.patch.object(SlurmExecutor, "package"),
        mock.patch("builtins.open", mock.mock_open()),
        mock.patch("nemo_run.core.execution.utils.fill_template") as mock_fill,
    ):
        slurm_scheduler.tunnel = mock.MagicMock()
        mock_fill.return_value = "#!/bin/bash\n# Mock script"

        # Initially run_as_group should not be set
        assert not hasattr(executor, "run_as_group") or not executor.run_as_group

        dryrun_info = slurm_scheduler._submit_dryrun(app_def, executor)

        # Verify run_as_group was automatically set
        assert executor.run_as_group is True
        assert isinstance(dryrun_info.request, SlurmRayRequest)
        assert dryrun_info.request.executor.heterogeneous is True
        assert len(dryrun_info.request.command_groups) == 2


def test_heterogeneous_ray_cluster_mismatched_groups_warning(slurm_scheduler, temp_dir, caplog):
    """Test that a warning is logged when roles don't match resource groups."""
    from nemo_run.config import USE_WITH_RAY_CLUSTER_KEY
    from nemo_run.run.ray.slurm import SlurmRayRequest

    # Create executor with 2 resource groups
    executor = SlurmExecutor(
        account="test_account",
        job_dir=temp_dir,
        heterogeneous=True,
        tunnel=LocalTunnel(job_dir=temp_dir),
    )
    executor.resource_group = [
        SlurmExecutor.ResourceRequest(
            packager=mock.MagicMock(),
            nodes=2,
            ntasks_per_node=8,
            gpus_per_node=8,
            container_image="nvcr.io/nvidia/pytorch:24.01-py3",
            container_mounts=[],
            het_group_index=0,
        ),
        SlurmExecutor.ResourceRequest(
            packager=mock.MagicMock(),
            nodes=1,
            ntasks_per_node=1,
            gpus_per_node=0,
            container_image="nvcr.io/nvidia/pytorch:24.01-py3",
            container_mounts=[],
            het_group_index=1,
        ),
    ]

    # Create a Ray-enabled app with 3 roles (mismatched with 2 resource groups)
    app_def = AppDef(
        name="test_ray_het_app",
        roles=[
            Role(name="ray_cluster", image="", entrypoint="python", args=["train.py"]),
            Role(name="auxiliary", image="", entrypoint="python", args=["monitor.py"]),
            Role(name="extra", image="", entrypoint="python", args=["extra.py"]),
        ],
        metadata={USE_WITH_RAY_CLUSTER_KEY: True},
    )

    with (
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
        mock.patch.object(SlurmExecutor, "package"),
        mock.patch("builtins.open", mock.mock_open()),
        mock.patch("nemo_run.core.execution.utils.fill_template") as mock_fill,
    ):
        slurm_scheduler.tunnel = mock.MagicMock()
        mock_fill.return_value = "#!/bin/bash\n# Mock script"

        with caplog.at_level(logging.WARNING):
            dryrun_info = slurm_scheduler._submit_dryrun(app_def, executor)

        # Verify warning was logged
        assert any("resource groups" in record.message for record in caplog.records)
        assert any("3 roles" in record.message for record in caplog.records)
        assert any("2 resource groups" in record.message for record in caplog.records)

        # Verify request was still created
        assert isinstance(dryrun_info.request, SlurmRayRequest)
        assert executor.run_as_group is True


def test_heterogeneous_ray_cluster_no_resource_group(slurm_scheduler, temp_dir):
    """Test that heterogeneous jobs without resource_group raise an AssertionError."""
    from nemo_run.config import USE_WITH_RAY_CLUSTER_KEY

    # Create executor with heterogeneous=True but no resource_group
    executor = SlurmExecutor(
        account="test_account",
        job_dir=temp_dir,
        heterogeneous=True,
        tunnel=LocalTunnel(job_dir=temp_dir),
    )
    # Don't set resource_group

    # Create a Ray-enabled app
    app_def = AppDef(
        name="test_ray_het_app",
        roles=[Role(name="ray_cluster", image="", entrypoint="python", args=["train.py"])],
        metadata={USE_WITH_RAY_CLUSTER_KEY: True},
    )

    with (
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
        mock.patch.object(SlurmExecutor, "package"),
        mock.patch("builtins.open", mock.mock_open()),
    ):
        slurm_scheduler.tunnel = mock.MagicMock()

        # Should raise AssertionError because resource_group is required for het jobs
        with pytest.raises(AssertionError, match="heterogeneous requires resource_group to be set"):
            slurm_scheduler._submit_dryrun(app_def, executor)


def test_non_heterogeneous_ray_cluster(slurm_scheduler, temp_dir):
    """Test that run_as_group is NOT set for non-heterogeneous clusters."""
    from nemo_run.config import USE_WITH_RAY_CLUSTER_KEY
    from nemo_run.run.ray.slurm import SlurmRayRequest

    # Create executor without heterogeneous
    executor = SlurmExecutor(
        account="test_account",
        job_dir=temp_dir,
        tunnel=LocalTunnel(job_dir=temp_dir),
    )

    # Create a Ray-enabled app
    app_def = AppDef(
        name="test_ray_app",
        roles=[Role(name="ray_cluster", image="", entrypoint="python", args=["train.py"])],
        metadata={USE_WITH_RAY_CLUSTER_KEY: True},
    )

    with (
        mock.patch.object(SlurmTunnelScheduler, "_initialize_tunnel"),
        mock.patch.object(SlurmExecutor, "package"),
        mock.patch("builtins.open", mock.mock_open()),
        mock.patch("nemo_run.core.execution.utils.fill_template") as mock_fill,
    ):
        slurm_scheduler.tunnel = mock.MagicMock()
        mock_fill.return_value = "#!/bin/bash\n# Mock script"

        dryrun_info = slurm_scheduler._submit_dryrun(app_def, executor)

        # Verify run_as_group was NOT set
        assert not hasattr(executor, "run_as_group") or not executor.run_as_group
        assert isinstance(dryrun_info.request, SlurmRayRequest)


# ---------------------------------------------------------------------------
# Tests for start-time polling feature
# ---------------------------------------------------------------------------


def test_poll_job_start_time_prints_while_pending(slurm_scheduler, mocker):
    job_id = "12345"
    stop_event = threading.Event()
    mock_tunnel = mock.MagicMock()
    mock_tunnel.run.return_value.stdout = f"{job_id}|2026-03-14T15:30:00|PENDING\n"
    mock_tunnel.run.return_value.return_code = 0

    mock_print = mocker.patch("builtins.print")

    # Stop after first iteration by setting the event inside wait
    def wait_once(timeout=None):
        stop_event.set()
        return True

    stop_event.wait = wait_once

    slurm_scheduler._poll_job_start_time(job_id, mock_tunnel, stop_event)
    mock_print.assert_called_once()
    printed = mock_print.call_args[0][0]
    assert job_id in printed
    assert "PENDING" in printed
    assert "2026-03-14T15:30:00" in printed
    assert "Current time:" in printed


def test_poll_job_start_time_stops_when_job_starts(slurm_scheduler, mocker):
    job_id = "12345"
    stop_event = threading.Event()
    mock_tunnel = mock.MagicMock()
    mock_tunnel.run.return_value.stdout = f"{job_id}|2026-03-14T15:30:00|RUNNING\n"
    mock_tunnel.run.return_value.return_code = 0

    mocker.patch("builtins.print")
    wait_called = []
    original_wait = stop_event.wait
    stop_event.wait = lambda t=None: wait_called.append(t) or original_wait(0)

    slurm_scheduler._poll_job_start_time(job_id, mock_tunnel, stop_event)
    assert len(wait_called) == 0  # returned immediately, no wait


def test_poll_job_start_time_stops_when_queue_empty(slurm_scheduler, mocker):
    job_id = "12345"
    stop_event = threading.Event()
    mock_tunnel = mock.MagicMock()
    mock_tunnel.run.return_value.stdout = ""
    mock_tunnel.run.return_value.return_code = 0

    mock_print = mocker.patch("builtins.print")
    slurm_scheduler._poll_job_start_time(job_id, mock_tunnel, stop_event)

    mock_print.assert_called_once()
    assert "no longer pending" in mock_print.call_args[0][0]


def test_poll_job_start_time_continues_on_exception(slurm_scheduler, mocker):
    job_id = "12345"
    stop_event = threading.Event()
    mock_tunnel = mock.MagicMock()
    # First call raises, second call returns empty to stop the loop
    second_result = mock.MagicMock()
    second_result.stdout = ""
    mock_tunnel.run.side_effect = [
        Exception("squeue failed"),
        second_result,
    ]

    mocker.patch("builtins.print")
    # Patch wait so the inter-poll sleep doesn't block the test (edge case #1)
    stop_event.wait = mock.MagicMock(return_value=False)

    slurm_scheduler._poll_job_start_time(job_id, mock_tunnel, stop_event)
    assert mock_tunnel.run.call_count == 2
    stop_event.wait.assert_called_once_with(30)


def test_poll_job_start_time_handles_none_stdout(slurm_scheduler, mocker):
    job_id = "12345"
    stop_event = threading.Event()
    mock_tunnel = mock.MagicMock()
    mock_tunnel.run.return_value.stdout = None

    mock_print = mocker.patch("builtins.print")
    slurm_scheduler._poll_job_start_time(job_id, mock_tunnel, stop_event)

    mock_print.assert_called_once()
    assert "no longer pending" in mock_print.call_args[0][0]


def test_poll_job_start_time_skips_nonzero_return_code(slurm_scheduler, mocker):
    job_id = "12345"
    stop_event = threading.Event()
    mock_tunnel = mock.MagicMock()
    mock_tunnel.run.return_value.stdout = "slurm_load_jobs error: Invalid job id specified"
    mock_tunnel.run.return_value.return_code = 1

    mock_print = mocker.patch("builtins.print")
    slurm_scheduler._poll_job_start_time(job_id, mock_tunnel, stop_event)

    mock_print.assert_called_once()
    assert "no longer pending" in mock_print.call_args[0][0]


def test_poll_job_start_time_deduplicates_array_job_lines(slurm_scheduler, mocker):
    job_id = "12345"
    stop_event = threading.Event()
    mock_tunnel = mock.MagicMock()
    mock_tunnel.run.return_value.stdout = (
        f"{job_id}_1|2026-03-14T15:30:00|PENDING\n{job_id}_2|2026-03-14T15:30:00|PENDING\n"
    )
    mock_tunnel.run.return_value.return_code = 0

    mock_print = mocker.patch("builtins.print")

    def wait_once(timeout=None):
        stop_event.set()
        return True

    stop_event.wait = wait_once

    slurm_scheduler._poll_job_start_time(job_id, mock_tunnel, stop_event)
    assert mock_print.call_count == 1


def test_schedule_starts_start_time_polling_thread(slurm_scheduler, mocker):
    job_id = "99999"
    dryrun_info = mock.MagicMock()

    mock_tunnel = mock.MagicMock()
    mock_tunnel.run.return_value.stdout = job_id
    slurm_scheduler.tunnel = mock_tunnel

    mocker.patch.object(SlurmTunnelScheduler, "_initialize_tunnel")
    mocker.patch("nemo_run.run.torchx_backend.schedulers.slurm._save_job_dir")

    # Block the polling thread so is_alive() is True when we check
    started = threading.Event()

    def blocking_poll(poll_job_id, poll_tunnel, stop_event):
        started.set()
        stop_event.wait()

    mocker.patch.object(SlurmTunnelScheduler, "_poll_job_start_time", side_effect=blocking_poll)

    slurm_scheduler.schedule(dryrun_info)

    started.wait(timeout=2)
    assert job_id in slurm_scheduler._start_time_threads
    thread = slurm_scheduler._start_time_threads[job_id]
    assert thread.daemon
    assert thread.is_alive()
    assert job_id in slurm_scheduler._start_time_stop_events

    # Cleanup
    slurm_scheduler._start_time_stop_events[job_id].set()


def test_schedule_stops_existing_thread_on_duplicate_job_id(slurm_scheduler, mocker):
    job_id = "99999"
    old_ev = threading.Event()
    slurm_scheduler._start_time_stop_events[job_id] = old_ev
    slurm_scheduler._start_time_threads[job_id] = mock.MagicMock()

    dryrun_info = mock.MagicMock()
    mock_tunnel = mock.MagicMock()
    mock_tunnel.run.return_value.stdout = job_id
    slurm_scheduler.tunnel = mock_tunnel

    mocker.patch.object(SlurmTunnelScheduler, "_initialize_tunnel")
    mocker.patch("nemo_run.run.torchx_backend.schedulers.slurm._save_job_dir")
    mocker.patch.object(SlurmTunnelScheduler, "_poll_job_start_time")

    slurm_scheduler.schedule(dryrun_info)

    assert old_ev.is_set()
    assert slurm_scheduler._start_time_stop_events[job_id] is not old_ev  # new event

    # Cleanup
    slurm_scheduler._start_time_stop_events[job_id].set()


def test_close_stops_all_polling_threads(slurm_scheduler):
    ev1, ev2 = threading.Event(), threading.Event()
    slurm_scheduler._start_time_stop_events = {"1": ev1, "2": ev2}
    slurm_scheduler.close()
    assert ev1.is_set()
    assert ev2.is_set()
    assert slurm_scheduler._start_time_threads == {}
    assert slurm_scheduler._start_time_stop_events == {}


def test_cancel_stops_polling_thread_for_job(slurm_scheduler, mocker):
    job_id = "12345"
    ev = threading.Event()
    slurm_scheduler._start_time_stop_events[job_id] = ev
    slurm_scheduler._start_time_threads[job_id] = mock.MagicMock()
    mocker.patch(
        "nemo_run.run.torchx_backend.schedulers.slurm._get_job_dirs",
        return_value={job_id: ("dir", mock.MagicMock(), "")},
    )
    slurm_scheduler.tunnel = mock.MagicMock()

    slurm_scheduler._cancel_existing(job_id)

    assert ev.is_set()
    assert job_id not in slurm_scheduler._start_time_stop_events


def test_schedule_skips_polling_thread_when_disabled(slurm_scheduler, mocker):
    """When poll_estimated_start_time=False on the executor, no thread is started."""
    job_id = "88888"
    dryrun_info = mock.MagicMock()
    dryrun_info.request.executor.poll_estimated_start_time = False
    dryrun_info.request.executor.job_dir = "/tmp/test"
    dryrun_info.request.executor.tunnel = mock.MagicMock()
    dryrun_info.request.executor.dependencies = []
    dryrun_info.request.executor.job_name = "test-job"
    dryrun_info.request.executor.job_details.ls_term = ""

    mock_tunnel = mock.MagicMock()
    mock_tunnel.run.return_value.stdout = job_id
    slurm_scheduler.tunnel = mock_tunnel

    mocker.patch.object(SlurmTunnelScheduler, "_initialize_tunnel")
    mocker.patch("nemo_run.run.torchx_backend.schedulers.slurm._save_job_dir")
    poll_mock = mocker.patch.object(SlurmTunnelScheduler, "_poll_job_start_time")

    slurm_scheduler.schedule(dryrun_info)

    poll_mock.assert_not_called()
    assert job_id not in slurm_scheduler._start_time_threads
    assert job_id not in slurm_scheduler._start_time_stop_events
