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

import getpass
from unittest.mock import MagicMock, patch

import pytest
from kubernetes.client.rest import ApiException

from nemo_run.core.execution.kubeflow import (
    _KUBE_CLIENT_REFRESH_SECONDS,
    KubeflowExecutor,
    KubeflowJobState,
)


class TestKubeflowExecutor:
    @pytest.fixture
    def mock_k8s_clients(self):
        with (
            patch("nemo_run.core.execution.kubeflow.config.load_kube_config"),
            patch("nemo_run.core.execution.kubeflow.client.CustomObjectsApi") as mock_custom,
            patch("nemo_run.core.execution.kubeflow.client.CoreV1Api") as mock_core,
        ):
            yield mock_custom.return_value, mock_core.return_value

    @pytest.fixture
    def executor(self, mock_k8s_clients):
        return KubeflowExecutor(
            image="nvcr.io/nvidia/nemo:26.02",
            num_nodes=3,
            gpus_per_node=8,
        )

    # ── Initialization ──────────────────────────────────────────────────────────

    def test_executor_defaults(self, executor):
        assert executor.namespace == "default"
        assert executor.restart_policy == "OnFailure"
        assert executor.nprocs_per_node is None  # unset; resolved at manifest build time

    def test_kubeconfig_fallback_to_incluster(self):
        with (
            patch("nemo_run.core.execution.kubeflow.config.load_kube_config") as mock_load,
            patch(
                "nemo_run.core.execution.kubeflow.config.load_incluster_config"
            ) as mock_incluster,
            patch("nemo_run.core.execution.kubeflow.client.CustomObjectsApi"),
            patch("nemo_run.core.execution.kubeflow.client.CoreV1Api"),
        ):
            mock_load.side_effect = Exception("no kubeconfig")
            KubeflowExecutor(image="test:latest")
            mock_incluster.assert_called_once()

    def test_kubeconfig_both_fail_raises(self):
        with (
            patch("nemo_run.core.execution.kubeflow.config.load_kube_config") as mock_load,
            patch(
                "nemo_run.core.execution.kubeflow.config.load_incluster_config"
            ) as mock_incluster,
            patch("nemo_run.core.execution.kubeflow.client.CustomObjectsApi"),
            patch("nemo_run.core.execution.kubeflow.client.CoreV1Api"),
        ):
            mock_load.side_effect = Exception("no kubeconfig")
            mock_incluster.side_effect = Exception("not in cluster")
            with pytest.raises(Exception, match="no kubeconfig"):
                KubeflowExecutor(image="test:latest")

    def test_nnodes(self, executor):
        assert executor.nnodes() == 3  # num_nodes=3 total

    def test_nproc_per_node_explicit(self, mock_k8s_clients):
        e = KubeflowExecutor(image="test:latest", nprocs_per_node=4)
        assert e.nproc_per_node() == 4

    def test_nproc_per_node_defaults_to_gpus(self, mock_k8s_clients):
        e = KubeflowExecutor(image="test:latest", gpus_per_node=8)
        assert e.nproc_per_node() == 8

    def test_nproc_per_node_defaults_to_1_when_no_gpu(self, mock_k8s_clients):
        e = KubeflowExecutor(image="test:latest")
        assert e.nproc_per_node() == 1

    def test_assign(self, executor):
        executor.assign("exp-1", "/tmp/exp", "task-0", "task-0")
        assert executor.experiment_id == "exp-1"
        assert executor.experiment_dir == "/tmp/exp"
        assert executor.job_dir == "/tmp/exp/task-0"

    # ── TrainJob manifest generation ─────────────────────────────────────────────

    def test_get_trainjob_body_structure(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="nvcr.io/nvidia/nemo:26.02",
            num_nodes=2,
            gpus_per_node=8,
        )
        body = e.get_job_body("my-trainjob", ["python", "train.py"])
        assert body["apiVersion"] == "trainer.kubeflow.org/v1alpha1"
        assert body["kind"] == "TrainJob"
        assert body["metadata"]["name"] == "my-trainjob"
        spec = body["spec"]
        assert spec["runtimeRef"] == {"name": "torch-distributed"}
        trainer = spec["trainer"]
        assert trainer["numNodes"] == 2
        assert trainer["numProcPerNode"] == 8  # defaults to gpus_per_node, int not str
        assert trainer["image"] == "nvcr.io/nvidia/nemo:26.02"
        assert trainer["command"] == ["python", "train.py"]

    def test_get_trainjob_body_resources(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            gpus_per_node=4,
            cpu_requests="8",
            memory_requests="32Gi",
        )
        body = e.get_job_body("res-job", ["echo"])
        resources = body["spec"]["trainer"]["resourcesPerNode"]
        assert resources["limits"]["nvidia.com/gpu"] == "4"
        assert resources["requests"]["cpu"] == "8"
        assert resources["requests"]["memory"] == "32Gi"

    def test_get_trainjob_body_custom_runtime_ref(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            runtime_ref="my-custom-runtime",
        )
        body = e.get_job_body("rt-job", ["echo"])
        assert body["spec"]["runtimeRef"] == {"name": "my-custom-runtime"}

    def test_get_trainjob_body_no_resources_when_no_gpu(self, mock_k8s_clients):
        e = KubeflowExecutor(image="test:latest")
        body = e.get_job_body("cpu-job", ["echo"])
        assert "resourcesPerNode" not in body["spec"]["trainer"]

    def test_get_trainjob_body_volumes_via_pod_template_overrides(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            volumes=[{"name": "data", "persistentVolumeClaim": {"claimName": "my-pvc"}}],
            volume_mounts=[{"name": "data", "mountPath": "/data"}],
        )
        body = e.get_job_body("vol-job", ["echo"])
        overrides = body["spec"]["podTemplateOverrides"]
        assert len(overrides) == 1
        assert overrides[0]["targetJobs"] == [{"name": "node"}]
        pod_spec = overrides[0]["spec"]
        assert pod_spec["volumes"] == [
            {"name": "data", "persistentVolumeClaim": {"claimName": "my-pvc"}}
        ]
        containers = pod_spec["containers"]
        assert containers[0]["name"] == "node"
        assert containers[0]["volumeMounts"] == [{"name": "data", "mountPath": "/data"}]

    def test_get_trainjob_body_image_pull_secrets_via_pod_template_overrides(
        self, mock_k8s_clients
    ):
        e = KubeflowExecutor(
            image="test:latest",
            image_pull_secrets=["my-secret"],
        )
        body = e.get_job_body("secret-job", ["echo"])
        pod_spec = body["spec"]["podTemplateOverrides"][0]["spec"]
        assert pod_spec["imagePullSecrets"] == [{"name": "my-secret"}]

    def test_get_trainjob_body_no_overrides_when_no_volumes(self, mock_k8s_clients):
        e = KubeflowExecutor(image="test:latest")
        body = e.get_job_body("plain-job", ["echo"])
        assert "podTemplateOverrides" not in body["spec"]

    def test_get_trainjob_body_tolerations_and_affinity(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            tolerations=[{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}],
            affinity={"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {}}},
        )
        body = e.get_job_body("tol-job", ["echo"])
        pod_spec = body["spec"]["podTemplateOverrides"][0]["spec"]
        assert pod_spec["tolerations"] == [
            {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
        ]
        assert "nodeAffinity" in pod_spec["affinity"]

    def test_get_trainjob_body_env_list(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            env_vars={"SIMPLE": "value"},
            env_list=[
                {
                    "name": "SECRET_KEY",
                    "valueFrom": {"secretKeyRef": {"name": "my-secret", "key": "key"}},
                }
            ],
        )
        body = e.get_job_body("env-job", ["echo"])
        env = body["spec"]["trainer"]["env"]
        env_by_name = {e["name"]: e for e in env}
        assert env_by_name["SIMPLE"]["value"] == "value"
        assert "valueFrom" in env_by_name["SECRET_KEY"]

    def test_get_trainjob_body_pod_spec_overrides(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            pod_spec_overrides={
                "resourceClaims": [
                    {"name": "imex-channel", "resourceClaimTemplateName": "my-template"}
                ]
            },
        )
        body = e.get_job_body("rc-job", ["echo"])
        pod_spec = body["spec"]["podTemplateOverrides"][0]["spec"]
        assert pod_spec["resourceClaims"][0]["name"] == "imex-channel"

    def test_get_trainjob_body_all_overrides_in_single_entry(self, mock_k8s_clients):
        # volumes, tolerations, affinity, imagePullSecrets, pod_spec_overrides
        # must all land in ONE podTemplateOverrides entry, not multiple.
        e = KubeflowExecutor(
            image="test:latest",
            volumes=[{"name": "data", "emptyDir": {}}],
            tolerations=[{"key": "gpu", "operator": "Exists"}],
            image_pull_secrets=["my-secret"],
            pod_spec_overrides={"resourceClaims": [{"name": "imex"}]},
        )
        body = e.get_job_body("merged-job", ["echo"])
        overrides = body["spec"]["podTemplateOverrides"]
        assert len(overrides) == 1
        pod_spec = overrides[0]["spec"]
        assert "volumes" in pod_spec
        assert "tolerations" in pod_spec
        assert "imagePullSecrets" in pod_spec
        assert "resourceClaims" in pod_spec

    # ── get_job_body(): code dir mounted at /nemo_run via subPath ─────────────

    @staticmethod
    def _pod_volumes(body: dict) -> tuple[list[dict], list[dict]]:
        overrides = body["spec"]["podTemplateOverrides"]
        mounts = []
        for override in overrides:
            node_mounts = override["spec"]["containers"][0]["volumeMounts"]
            assert len({vm["name"] for vm in node_mounts}) == len(node_mounts)
            mounts.extend(node_mounts)
        return overrides[0]["spec"].get("volumes", []), mounts

    def test_split_workspace_override_after_package(self, mock_k8s_clients, tmp_path):
        volumes = [
            {"name": "dshm", "emptyDir": {"medium": "Memory"}},
            {"name": "model-cache", "persistentVolumeClaim": {"claimName": "model-cache"}},
        ]
        mounts = [
            {"name": "dshm", "mountPath": "/dev/shm"},
            {"name": "model-cache", "mountPath": "/nemo-workspace"},
        ]
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="model-cache",
            workdir_pvc_path="/nemo-workspace",
            volumes=volumes,
            volume_mounts=mounts,
            pod_labels={"team": "test"},
            pod_annotations={"key": "value"},
            pod_spec_overrides={"nodeSelector": {"pool": "train"}},
        )
        for exp_id in ("exp-1", "exp-2"):
            e.assign(exp_id, str(tmp_path), "train", "train")
            with patch.object(e, "copy_to_workspace") as copy:
                e.package(e.packager, "train")
            subpath = f"{getpass.getuser()}/{exp_id}/train/code"
            assert e.code_dir == f"/nemo-workspace/{subpath}"
            copy.assert_called_once_with(e.job_dir, e.code_dir, label="train")
            body = e.get_job_body("train", ["bash", f"{e.code_dir}/launch.sh"])
            first, second = body["spec"]["podTemplateOverrides"]
            assert first["targetJobs"] == [{"name": "node"}]
            assert first["metadata"] == {
                "labels": {"team": "test"},
                "annotations": {"key": "value"},
            }
            assert first["spec"] == {
                "volumes": volumes,
                "containers": [{"name": "node", "volumeMounts": mounts}],
                "nodeSelector": {"pool": "train"},
            }
            code = {"name": "model-cache", "mountPath": "/nemo_run", "subPath": subpath}
            assert second == {
                "targetJobs": [{"name": "node"}],
                "spec": {"containers": [{"name": "node", "volumeMounts": [code]}]},
            }
            assert self._pod_volumes(body) == (volumes, [*mounts, code])
            assert e.volume_mounts == mounts
            assert len(volumes) == len(mounts) == 2

    @pytest.mark.parametrize("path", ["/nemo_run", "/workspace"])
    def test_implicit_workspace_after_package(self, mock_k8s_clients, tmp_path, path):
        mounts = []
        e = KubeflowExecutor(
            image="test:latest", workdir_pvc="ws", workdir_pvc_path=path, volume_mounts=mounts
        )
        e.assign("exp", str(tmp_path), "task", "task")
        with patch.object(e, "copy_to_workspace"):
            e.package(e.packager, "task")
        body = e.get_job_body("task", ["bash", f"{e.code_dir}/launch.sh"])
        volumes, rendered = self._pod_volumes(body)
        assert mounts == []
        assert len(volumes) == 1
        name = volumes[0]["name"]
        expected = [{"name": name, "mountPath": path}]
        if path != "/nemo_run":
            expected.append(
                {
                    "name": name,
                    "mountPath": "/nemo_run",
                    "subPath": f"{getpass.getuser()}/exp/task/code",
                }
            )
        assert rendered == expected
        assert len(body["spec"]["podTemplateOverrides"]) == len(expected)

    def test_custom_overrides_take_precedence(self, mock_k8s_clients):
        containers = [{"name": "node", "args": ["custom"]}]
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="ws",
            volumes=[{"name": "ws", "persistentVolumeClaim": {"claimName": "ws"}}],
            volume_mounts=[{"name": "ws", "mountPath": "/workspace"}],
            pod_spec_overrides={"containers": containers},
        )
        (override,) = e.get_job_body("task", ["echo"])["spec"]["podTemplateOverrides"]
        assert override["spec"]["containers"] == containers
        e.pod_spec_overrides = {}
        e.spec_kwargs = {"podTemplateOverrides": []}
        assert e.get_job_body("task", ["echo"])["spec"]["podTemplateOverrides"] == []

    def test_get_trainjob_body_reuses_workdir_pvc_volume_for_code_mount(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            workdir_pvc_path="/nemo-workspace",
            volumes=[{"name": "ws", "persistentVolumeClaim": {"claimName": "my-pvc"}}],
            volume_mounts=[{"name": "ws", "mountPath": "/nemo-workspace"}],
        )
        e.assign("exp-1", "/local/exp-1", "task-1", "task-1")

        volumes, mounts = self._pod_volumes(e.get_job_body("code-job", ["echo"]))

        subpath = f"{getpass.getuser()}/exp-1/task-1/code"
        assert volumes == [{"name": "ws", "persistentVolumeClaim": {"claimName": "my-pvc"}}]
        assert mounts == [
            {"name": "ws", "mountPath": "/nemo-workspace"},
            {"name": "ws", "mountPath": "/nemo_run", "subPath": subpath},
        ]
        assert e.code_dir == f"/nemo-workspace/{subpath}"

    @pytest.mark.parametrize("path", ["/nemo-workspace/", "/data"])
    def test_code_mount_inherits_read_only_workspace(self, mock_k8s_clients, path):
        workspace_mount = {"name": "ws", "mountPath": path, "readOnly": True}
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            workdir_pvc_path="/nemo-workspace",
            volumes=[{"name": "ws", "persistentVolumeClaim": {"claimName": "my-pvc"}}],
            volume_mounts=[dict(workspace_mount)],
        )

        _, mounts = self._pod_volumes(e.get_job_body("code-job", ["echo"]))

        assert mounts == [
            workspace_mount,
            {
                "name": "ws",
                "mountPath": "/nemo_run",
                "subPath": f"{getpass.getuser()}/code",
                "readOnly": True,
            },
        ]
        assert e.volume_mounts == [workspace_mount]

    @pytest.mark.parametrize(
        "workspace_mount",
        [
            {"name": "ws", "mountPath": "/nemo-workspace"},
            {"name": "ws", "mountPath": "/nemo-workspace", "readOnly": False},
        ],
    )
    def test_get_trainjob_body_code_mount_omits_read_only_otherwise(
        self, mock_k8s_clients, workspace_mount
    ):
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            workdir_pvc_path="/nemo-workspace",
            volumes=[{"name": "ws", "persistentVolumeClaim": {"claimName": "my-pvc"}}],
            volume_mounts=[workspace_mount],
        )

        _, mounts = self._pod_volumes(e.get_job_body("code-job", ["echo"]))

        assert mounts[0] == workspace_mount
        assert "readOnly" not in mounts[1]

    def test_get_trainjob_body_declares_workdir_pvc_volume_when_missing(self, mock_k8s_clients):
        e = KubeflowExecutor(image="test:latest", workdir_pvc="my-pvc")

        volumes, mounts = self._pod_volumes(e.get_job_body("code-job", ["echo"]))

        assert volumes == [
            {"name": "nemo-run-workdir", "persistentVolumeClaim": {"claimName": "my-pvc"}}
        ]
        assert mounts == [
            {
                "name": "nemo-run-workdir",
                "mountPath": "/nemo_run",
                "subPath": f"{getpass.getuser()}/code",
            }
        ]

    def test_get_trainjob_body_workdir_volume_name_avoids_collision(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            volumes=[{"name": "nemo-run-workdir", "emptyDir": {}}],
        )

        volumes, mounts = self._pod_volumes(e.get_job_body("code-job", ["echo"]))

        assert [v["name"] for v in volumes] == ["nemo-run-workdir", "nemo-run-workdir-1"]
        assert mounts[0]["name"] == "nemo-run-workdir-1"

    def test_get_trainjob_body_no_code_mount_without_workdir_pvc(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            volume_mounts=[{"name": "data", "mountPath": "/data"}],
        )

        volumes, mounts = self._pod_volumes(e.get_job_body("plain-job", ["echo"]))

        assert volumes == []
        assert mounts == [{"name": "data", "mountPath": "/data"}]

    def test_get_trainjob_body_keeps_caller_rundir_mount(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            volumes=[{"name": "ws", "persistentVolumeClaim": {"claimName": "my-pvc"}}],
            volume_mounts=[{"name": "ws", "mountPath": "/nemo_run/"}],
        )

        volumes, mounts = self._pod_volumes(e.get_job_body("code-job", ["echo"]))

        assert volumes == [{"name": "ws", "persistentVolumeClaim": {"claimName": "my-pvc"}}]
        assert mounts == [{"name": "ws", "mountPath": "/nemo_run/"}]

    def test_get_trainjob_body_does_not_mutate_executor(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            volume_mounts=[{"name": "data", "mountPath": "/data"}],
        )

        first = e.get_job_body("code-job", ["echo"])
        second = e.get_job_body("code-job", ["echo"])

        assert first == second
        assert e.volumes == []
        assert e.volume_mounts == [{"name": "data", "mountPath": "/data"}]

    # ── Launch / status / cancel ─────────────────────────────────────────────────

    def test_launch_success(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.create_namespaced_custom_object.return_value = {}

        job_name, state = executor.launch("test-job", ["/bin/bash", "-c", "echo hi"])
        # TrainJob names are <base>-<uuid6> (RFC-1123 safe, unique per launch)
        assert job_name.startswith("test-job-") and len(job_name) == len("test-job-") + 6
        assert state == KubeflowJobState.CREATED
        mock_custom.create_namespaced_custom_object.assert_called_once()

    def test_launch_wait_until_running(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.create_namespaced_custom_object.return_value = {}
        mock_custom.get_namespaced_custom_object.side_effect = [
            {"status": {"jobsStatus": [{"active": 0, "ready": 0, "succeeded": 0, "failed": 0}]}},
            {"status": {"jobsStatus": [{"active": 2, "ready": 2, "succeeded": 0, "failed": 0}]}},
        ]

        with patch("time.sleep"):
            job_name, state = executor.launch(
                "test-job", ["/bin/bash", "-c", "echo hi"], wait=True, timeout=30
            )
        assert state == KubeflowJobState.RUNNING

    def test_launch_wait_timeout(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.create_namespaced_custom_object.return_value = {}
        mock_custom.get_namespaced_custom_object.return_value = {
            "status": {"jobsStatus": [{"active": 0, "ready": 0, "succeeded": 0, "failed": 0}]}
        }

        with patch("time.sleep"):
            with pytest.raises(RuntimeError, match="did not reach RUNNING"):
                executor.launch("test-job", ["echo"], wait=True, timeout=-1)

    def test_launch_conflict_recreates(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        # A 409 means a stale TrainJob from a prior attempt lingers; launch cancels
        # it and recreates so the caller's retry makes progress (idempotent launch).
        mock_custom.create_namespaced_custom_object.side_effect = [ApiException(status=409), {}]

        with patch.object(executor, "cancel") as mock_cancel:
            _, state = executor.launch("test-job", ["/bin/bash", "-c", "echo hi"])

        mock_cancel.assert_called_once()
        assert mock_custom.create_namespaced_custom_object.call_count == 2
        assert state == KubeflowJobState.CREATED

    def test_status_running(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.get_namespaced_custom_object.return_value = {
            "status": {"jobsStatus": [{"active": 2, "ready": 2, "succeeded": 0, "failed": 0}]}
        }
        assert executor.status("test-job") == KubeflowJobState.RUNNING

    def test_status_succeeded(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.get_namespaced_custom_object.return_value = {
            "status": {"jobsStatus": [{"active": 0, "ready": 0, "succeeded": 3, "failed": 0}]}
        }
        assert executor.status("test-job") == KubeflowJobState.SUCCEEDED

    def test_status_failed(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.get_namespaced_custom_object.return_value = {
            "status": {"jobsStatus": [{"active": 0, "ready": 0, "succeeded": 0, "failed": 1}]}
        }
        assert executor.status("test-job") == KubeflowJobState.FAILED

    def test_status_not_found(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.get_namespaced_custom_object.side_effect = ApiException(status=404)
        assert executor.status("missing-job") is None

    def test_status_api_error(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.get_namespaced_custom_object.side_effect = ApiException(status=500)
        assert executor.status("bad-job") is None

    def test_cancel(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.delete_namespaced_custom_object.return_value = {}
        # Should not raise
        executor.cancel("test-job")
        mock_custom.delete_namespaced_custom_object.assert_called_once()

    def test_cancel_already_deleted(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.delete_namespaced_custom_object.side_effect = ApiException(status=404)
        result = executor.cancel("gone-job")
        assert result is None  # handled gracefully

    def test_cancel_with_wait(self, executor, mock_k8s_clients):
        mock_custom, mock_core = mock_k8s_clients
        mock_custom.delete_namespaced_custom_object.return_value = {}
        # CR is gone on first poll
        mock_custom.get_namespaced_custom_object.side_effect = ApiException(status=404)
        mock_core.list_namespaced_pod.return_value = MagicMock(items=[])

        with patch("time.sleep"):
            result = executor.cancel("test-job", wait=True, timeout=30, poll_interval=0)
        assert result is True

    def test_cancel_with_wait_timeout(self, executor, mock_k8s_clients):
        mock_custom, mock_core = mock_k8s_clients
        mock_custom.delete_namespaced_custom_object.return_value = {}
        # CR never disappears
        mock_custom.get_namespaced_custom_object.return_value = {"metadata": {"name": "test-job"}}

        with patch("time.sleep"):
            result = executor.cancel("test-job", wait=True, timeout=-1, poll_interval=0)
        assert result is False

    # ── Logs ─────────────────────────────────────────────────────────────────────

    def test_fetch_logs_no_follow(self, executor, mock_k8s_clients, tmp_path):
        executor.job_dir = str(tmp_path)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout="line1\nline2\n")
            list(executor.fetch_logs("my-job", stream=False, lines=50))

        # the kubectl logs call (distinct from the pod-index lookup) targets the
        # jobset and does not follow.
        log_cmd = next(c.args[0] for c in mock_run.call_args_list if "logs" in c.args[0])
        assert "jobset.sigs.k8s.io/jobset-name=my-job" in " ".join(log_cmd)
        assert "--tail" in log_cmd and "-f" not in log_cmd
        # every rank is persisted to the all-ranks log
        assert (tmp_path / "log-allranks_0.out").read_text() == "line1\nline2\n"

    def test_fetch_logs_follow(self, executor, mock_k8s_clients, tmp_path):
        import io

        executor.job_dir = str(tmp_path)
        mock_proc = MagicMock()
        mock_proc.stdout = io.StringIO("line1\nline2\n")
        mock_proc.poll.return_value = None  # still running; loop exits when readline() hits EOF

        with (
            patch("subprocess.Popen", return_value=mock_proc) as mock_popen,
            patch("time.sleep"),
            patch.object(executor, "status", return_value=KubeflowJobState.SUCCEEDED),
        ):
            list(executor.fetch_logs("my-job", stream=True, lines=100))

        assert "-f" in mock_popen.call_args.args[0]
        # every rank is persisted to the all-ranks log
        assert (tmp_path / "log-allranks_0.out").read_text() == "line1\nline2\n"

    def test_status_unknown_when_empty(self, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        e = KubeflowExecutor(image="test:latest")
        mock_custom.get_namespaced_custom_object.return_value = {"status": {}}
        assert e.status("test-job") == KubeflowJobState.UNKNOWN

    # ── Workdir sync ──────────────────────────────────────────────────────────

    @pytest.fixture
    def workdir_executor(self, mock_k8s_clients, tmp_path):
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            workdir_pvc_path="/nemo_run",
        )
        e.job_dir = str(tmp_path)
        return e

    def _make_watch_events(self, phase: str):
        pod = MagicMock()
        pod.status.phase = phase
        return [{"object": pod}]

    def test_package_noop_without_workdir_pvc(self, mock_k8s_clients, tmp_path):
        e = KubeflowExecutor(image="test:latest")
        e.job_dir = str(tmp_path)
        mock_custom, mock_core = mock_k8s_clients
        e.package(MagicMock(), "test-job")
        mock_core.create_namespaced_pod.assert_not_called()

    def test_package_syncs_to_pvc(self, workdir_executor, mock_k8s_clients):
        _, mock_core = mock_k8s_clients
        mock_core.create_namespaced_pod.return_value = MagicMock()
        mock_core.delete_namespaced_pod.return_value = MagicMock()
        mock_core.read_namespaced_pod.side_effect = ApiException(status=404)

        with (
            patch("kubernetes.watch.Watch") as mock_watch_cls,
            patch("subprocess.check_call") as mock_check_call,
        ):
            mock_watch = MagicMock()
            mock_watch_cls.return_value = mock_watch
            mock_watch.stream.return_value = self._make_watch_events("Running")

            workdir_executor.package(MagicMock(), "test-job")

        mock_core.create_namespaced_pod.assert_called_once()
        assert mock_check_call.call_count == 2  # mkdir + rsync
        # workdir PVC auto-added to volumes/volume_mounts
        assert any(
            v.get("persistentVolumeClaim", {}).get("claimName") == "my-pvc"
            for v in workdir_executor.volumes
        )
        assert any(vm.get("mountPath") == "/nemo_run" for vm in workdir_executor.volume_mounts)

    def test_package_auto_add_volume_idempotent(self, workdir_executor, mock_k8s_clients):
        """Calling package() twice should not duplicate volumes."""
        _, mock_core = mock_k8s_clients
        mock_core.create_namespaced_pod.return_value = MagicMock()
        mock_core.delete_namespaced_pod.return_value = MagicMock()
        mock_core.read_namespaced_pod.side_effect = ApiException(status=404)

        with (
            patch("kubernetes.watch.Watch") as mock_watch_cls,
            patch("subprocess.check_call"),
        ):
            mock_watch = MagicMock()
            mock_watch_cls.return_value = mock_watch
            mock_watch.stream.return_value = self._make_watch_events("Running")
            workdir_executor.package(MagicMock(), "test-job")
            workdir_executor.package(MagicMock(), "test-job")

        pvc_vols = [
            v
            for v in workdir_executor.volumes
            if v.get("persistentVolumeClaim", {}).get("claimName") == "my-pvc"
        ]
        assert len(pvc_vols) == 1

    def test_pull_results_syncs_from_pvc(self, workdir_executor, mock_k8s_clients):
        _, mock_core = mock_k8s_clients
        mock_core.create_namespaced_pod.return_value = MagicMock()
        mock_core.delete_namespaced_pod.return_value = MagicMock()
        mock_core.read_namespaced_pod.side_effect = ApiException(status=404)

        with (
            patch("kubernetes.watch.Watch") as mock_watch_cls,
            patch("subprocess.check_call") as mock_check_call,
        ):
            mock_watch = MagicMock()
            mock_watch_cls.return_value = mock_watch
            mock_watch.stream.return_value = self._make_watch_events("Running")

            workdir_executor.pull_results("test-job")

        mock_core.create_namespaced_pod.assert_called_once()
        assert mock_check_call.call_count == 1  # kubectl cp only (no mkdir for pull)
        cp_args = mock_check_call.call_args[0][0]
        # kubectl cp <ns>/<pod>:<remote> <local>; the data-mover pod is named off the
        # <base>-<uuid6> TrainJob name.
        assert "kubectl" in cp_args
        assert "cp" in cp_args
        dm = next(a for a in cp_args if "-data-mover:" in a)
        assert dm.startswith("test-job-") and dm.endswith(
            f"-data-mover:{workdir_executor.code_dir}"
        )

    def test_pull_results_noop_without_workdir_pvc(self, mock_k8s_clients):
        e = KubeflowExecutor(image="test:latest")
        _, mock_core = mock_k8s_clients
        e.pull_results("test-job")
        mock_core.create_namespaced_pod.assert_not_called()

    def test_data_mover_pod_inherits_tolerations_affinity_pull_secrets(
        self, mock_k8s_clients, tmp_path
    ):
        _, mock_core = mock_k8s_clients
        mock_core.create_namespaced_pod.return_value = MagicMock()
        mock_core.delete_namespaced_pod.return_value = MagicMock()
        mock_core.read_namespaced_pod.side_effect = ApiException(status=404)

        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            workdir_pvc_path="/nemo_run",
            tolerations=[{"key": "gpu", "operator": "Exists"}],
            affinity={"nodeAffinity": {"key": "val"}},
            image_pull_secrets=["my-secret"],
        )
        e.job_dir = str(tmp_path)

        with (
            patch("kubernetes.watch.Watch") as mock_watch_cls,
            patch("subprocess.check_call"),
        ):
            mock_watch_cls.return_value.stream.return_value = self._make_watch_events("Running")
            e.package(MagicMock(), "test-job")

        pod_body = mock_core.create_namespaced_pod.call_args[1]["body"]
        spec = pod_body["spec"]
        assert spec["tolerations"] == [{"key": "gpu", "operator": "Exists"}]
        assert spec["affinity"] == {"nodeAffinity": {"key": "val"}}
        assert spec["imagePullSecrets"] == [{"name": "my-secret"}]

    # ── ImportError when kubernetes unavailable ──────────────────────────────

    def test_import_error_when_kubernetes_unavailable(self):
        import sys

        kf_module = sys.modules["nemo_run.core.execution.kubeflow"]
        original = kf_module._KUBERNETES_AVAILABLE
        try:
            kf_module._KUBERNETES_AVAILABLE = False
            with pytest.raises(ImportError, match="kubernetes package is required"):
                with (
                    patch("nemo_run.core.execution.kubeflow.config.load_kube_config"),
                    patch("nemo_run.core.execution.kubeflow.client.CustomObjectsApi"),
                    patch("nemo_run.core.execution.kubeflow.client.CoreV1Api"),
                ):
                    KubeflowExecutor.__post_init__(KubeflowExecutor.__new__(KubeflowExecutor))
        finally:
            kf_module._KUBERNETES_AVAILABLE = original

    # ── _build_resources with cpu_limits and memory_limits ───────────────────

    def test_build_resources_with_cpu_and_memory_limits(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            cpu_limits="32",
            memory_limits="128Gi",
        )
        resources = e._build_resources()
        assert resources["limits"]["cpu"] == "32"
        assert resources["limits"]["memory"] == "128Gi"

    # ── TrainJob metadata labels and annotations ─────────────────────────────

    def test_get_trainjob_body_labels_and_annotations(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            labels={"team": "nemo"},
            annotations={"owner": "ci"},
        )
        body = e.get_job_body("labeled-trainjob", ["echo"])
        assert body["metadata"]["labels"] == {"team": "nemo"}
        assert body["metadata"]["annotations"] == {"owner": "ci"}

    # ── launch() with non-409 ApiException ───────────────────────────────────

    def test_launch_reraises_non_409_api_exception(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.create_namespaced_custom_object.side_effect = ApiException(status=500)
        with pytest.raises(ApiException):
            executor.launch("test-job", ["echo"])

    # ── launch(wait=True) exits early on SUCCEEDED / FAILED ──────────────────

    def test_launch_wait_exits_on_succeeded(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.create_namespaced_custom_object.return_value = {}
        mock_custom.get_namespaced_custom_object.return_value = {
            "status": {"jobsStatus": [{"active": 0, "ready": 0, "succeeded": 3, "failed": 0}]}
        }
        with patch("time.sleep"):
            _, state = executor.launch("test-job", ["echo"], wait=True, timeout=30)
        assert state == KubeflowJobState.SUCCEEDED

    def test_launch_wait_exits_on_failed(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.create_namespaced_custom_object.return_value = {}
        mock_custom.get_namespaced_custom_object.return_value = {
            "status": {"jobsStatus": [{"active": 0, "ready": 0, "succeeded": 0, "failed": 1}]}
        }
        with patch("time.sleep"):
            _, state = executor.launch("test-job", ["echo"], wait=True, timeout=30)
        assert state == KubeflowJobState.FAILED

    # ── fetch_logs streaming: retry until terminal state ─────────────────────

    def test_fetch_logs_stream_retries_until_terminal_state(
        self, executor, mock_k8s_clients, tmp_path
    ):
        """First Popen yields nothing and job is RUNNING; second yields a line and job is
        SUCCEEDED — loop exits on terminal status."""
        import io

        executor.job_dir = str(tmp_path)
        empty_proc = MagicMock()
        empty_proc.stdout = io.StringIO("")
        empty_proc.poll.return_value = None
        empty_proc.returncode = 1

        output_proc = MagicMock()
        output_proc.stdout = io.StringIO("some output\n")
        output_proc.poll.return_value = None
        output_proc.returncode = 0

        with (
            patch("subprocess.Popen", side_effect=[empty_proc, output_proc]),
            # no pods listable -> the rank-resolve barrier is a no-op (hermetic: no real kubectl)
            patch("subprocess.run", return_value=MagicMock(stdout='{"items": []}')),
            patch("time.sleep"),
            patch.object(
                executor,
                "status",
                side_effect=[KubeflowJobState.RUNNING, KubeflowJobState.SUCCEEDED],
            ),
        ):
            list(executor.fetch_logs("my-job", stream=True))

        # forwarded stdout is rank-0/last only, but every rank lands in the all-ranks log
        assert "some output" in (tmp_path / "log-allranks_0.out").read_text()

    def test_fetch_logs_stream_handles_exception(self, executor, mock_k8s_clients, tmp_path):
        """Exception inside the readline loop is caught; loop exits when job is terminal."""

        executor.job_dir = str(tmp_path)
        mock_proc = MagicMock()
        mock_proc.stdout.readline.side_effect = OSError("read error")
        mock_proc.poll.return_value = None
        mock_proc.returncode = 1

        with (
            patch("subprocess.Popen", return_value=mock_proc),
            patch("time.sleep"),
            patch.object(executor, "status", return_value=KubeflowJobState.FAILED),
        ):
            lines = list(executor.fetch_logs("my-job", stream=True))

        assert lines == []

    # ── cancel() non-404 ApiException reraises ───────────────────────────────

    def test_cancel_reraises_non_404_api_exception(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.delete_namespaced_custom_object.side_effect = ApiException(status=500)
        with pytest.raises(ApiException):
            executor.cancel("test-job")

    # ── cancel(wait=True): CR still present on first poll, then gone ─────────

    def test_cancel_with_wait_cr_present_then_gone(self, executor, mock_k8s_clients):
        mock_custom, mock_core = mock_k8s_clients
        mock_custom.delete_namespaced_custom_object.return_value = {}
        # First get: CR still present; second get: 404 (gone)
        mock_custom.get_namespaced_custom_object.side_effect = [
            {"metadata": {"name": "test-job"}},  # still present → continue
            ApiException(status=404),  # gone
        ]
        mock_core.list_namespaced_pod.return_value = MagicMock(items=[])

        with patch("time.sleep"):
            result = executor.cancel("test-job", wait=True, timeout=60, poll_interval=0)
        assert result is True

    def test_cancel_with_wait_non_404_get_continues(self, executor, mock_k8s_clients):
        """Non-404 ApiException on the CR get should be treated as 'still present' (continue)."""
        mock_custom, mock_core = mock_k8s_clients
        mock_custom.delete_namespaced_custom_object.return_value = {}
        # Non-404 on get → continue; then CR gone with pods still present
        mock_custom.get_namespaced_custom_object.side_effect = ApiException(status=503)

        with patch("time.sleep"):
            result = executor.cancel("test-job", wait=True, timeout=-1, poll_interval=0)
        assert result is False

    def test_cancel_with_wait_pods_still_present(self, executor, mock_k8s_clients):
        """When CR is gone but pods are still present, keep waiting until timeout."""
        mock_custom, mock_core = mock_k8s_clients
        mock_custom.delete_namespaced_custom_object.return_value = {}
        mock_custom.get_namespaced_custom_object.side_effect = ApiException(status=404)
        # pods still present
        mock_core.list_namespaced_pod.return_value = MagicMock(items=[MagicMock()])

        with patch("time.sleep"):
            result = executor.cancel("test-job", wait=True, timeout=-1, poll_interval=0)
        assert result is False

    # ── _start_data_mover_pod: timeout when pod never reaches Running ─────────

    def test_start_data_mover_pod_timeout(self, mock_k8s_clients, tmp_path):
        _, mock_core = mock_k8s_clients
        mock_core.create_namespaced_pod.return_value = MagicMock()
        # 404 on delete means pod already gone — _delete_data_mover_pod returns immediately
        mock_core.delete_namespaced_pod.side_effect = ApiException(status=404)
        # 404 on read_namespaced_pod so the delete cleanup loop exits fast
        mock_core.read_namespaced_pod.side_effect = ApiException(status=404)

        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
        )
        e.job_dir = str(tmp_path)

        with patch("kubernetes.watch.Watch") as mock_watch_cls:
            mock_watch = MagicMock()
            mock_watch_cls.return_value = mock_watch
            # Stream returns non-Running event then exhausts — for/else fires
            pod = MagicMock()
            pod.status.phase = "Pending"
            mock_watch.stream.return_value = iter([{"object": pod}])

            with pytest.raises(RuntimeError, match="did not reach Running"):
                e._start_data_mover_pod("my-pod", timeout=5)

    # ── _delete_data_mover_pod: non-404 ApiException on delete ───────────────

    def test_delete_data_mover_pod_non_404_logs_warning(self, mock_k8s_clients, tmp_path):
        _, mock_core = mock_k8s_clients
        mock_core.delete_namespaced_pod.side_effect = ApiException(status=500)

        e = KubeflowExecutor(image="test:latest", workdir_pvc="my-pvc")
        e.job_dir = str(tmp_path)

        # Should not raise; just log a warning and return
        e._delete_data_mover_pod("my-pod")
        mock_core.read_namespaced_pod.assert_not_called()

    def test_delete_data_mover_pod_timeout_warning(self, mock_k8s_clients, tmp_path):
        _, mock_core = mock_k8s_clients
        mock_core.delete_namespaced_pod.return_value = MagicMock()
        # Pod never disappears (read always succeeds)
        mock_core.read_namespaced_pod.return_value = MagicMock()

        e = KubeflowExecutor(image="test:latest", workdir_pvc="my-pvc")
        e.job_dir = str(tmp_path)

        with patch("time.sleep"):
            # timeout=-1 means deadline already passed — loop body never executes
            e._delete_data_mover_pod("my-pod", timeout=-1)
        # Should not raise; just hits the warning log

    # ── materialize_launch_script ─────────────────────────────────────────────

    def test_materialize_launch_script_writes_file(self, mock_k8s_clients, tmp_path):
        e = KubeflowExecutor(
            image="test:latest",
            env_vars={"MY_VAR": "hello"},
            workdir_pvc="my-pvc",
        )
        e.job_dir = str(tmp_path)

        e.materialize_launch_script(["python", "train.py"], max_retries=2)

        launch_script = tmp_path / "launch.sh"
        assert launch_script.exists()
        content = launch_script.read_text()
        assert "python train.py" in content
        assert "export MY_VAR=hello" in content
        assert "TORCHX_MAX_RETRIES=2" in content
        assert "ln -sfn" not in content

    # ── package() with workdir_local_path ─────────────────────────────────────

    def test_package_with_workdir_local_path(self, mock_k8s_clients, tmp_path):
        _, mock_core = mock_k8s_clients
        mock_core.create_namespaced_pod.return_value = MagicMock()
        mock_core.delete_namespaced_pod.return_value = MagicMock()
        mock_core.read_namespaced_pod.side_effect = ApiException(status=404)

        local_path = str(tmp_path / "local_scripts")
        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            workdir_local_path=local_path,
        )
        e.job_dir = str(tmp_path / "job_dir")

        with (
            patch("kubernetes.watch.Watch") as mock_watch_cls,
            patch("subprocess.check_call") as mock_check_call,
        ):
            mock_watch_cls.return_value.stream.return_value = self._make_watch_events("Running")
            e.package(MagicMock(), "test-job")

        # rsync local_path → job_dir  +  kubectl mkdir  +  kubectl cp = 3 calls
        assert mock_check_call.call_count == 3
        first_call_cmd = mock_check_call.call_args_list[0][0][0]
        assert "rsync" in first_call_cmd

    # ── package(): PVC volume mount already present — no duplicate ────────────

    def test_package_pvc_already_mounted_no_duplicate_volume(self, mock_k8s_clients, tmp_path):
        _, mock_core = mock_k8s_clients
        mock_core.create_namespaced_pod.return_value = MagicMock()
        mock_core.delete_namespaced_pod.return_value = MagicMock()
        mock_core.read_namespaced_pod.side_effect = ApiException(status=404)

        e = KubeflowExecutor(
            image="test:latest",
            workdir_pvc="my-pvc",
            volumes=[{"name": "pre-vol", "persistentVolumeClaim": {"claimName": "my-pvc"}}],
        )
        e.job_dir = str(tmp_path)

        with (
            patch("kubernetes.watch.Watch") as mock_watch_cls,
            patch("subprocess.check_call"),
        ):
            mock_watch_cls.return_value.stream.return_value = self._make_watch_events("Running")
            e.package(MagicMock(), "test-job")

        pvc_vols = [
            v for v in e.volumes if v.get("persistentVolumeClaim", {}).get("claimName") == "my-pvc"
        ]
        assert len(pvc_vols) == 1  # no duplicate added

    # ── pull_results: no job_dir set and _lookup_job_dir returns empty ────────

    def test_pull_results_raises_when_no_job_dir_resolvable(self, mock_k8s_clients):
        e = KubeflowExecutor(image="test:latest", workdir_pvc="my-pvc")
        # job_dir not set

        with patch.object(e, "_lookup_job_dir", return_value=""):
            with pytest.raises(RuntimeError, match="Cannot determine destination directory"):
                e.pull_results("test-job")

    def test_pull_results_uses_dest_dir_when_no_job_dir(self, mock_k8s_clients, tmp_path):
        _, mock_core = mock_k8s_clients
        mock_core.create_namespaced_pod.return_value = MagicMock()
        mock_core.delete_namespaced_pod.return_value = MagicMock()
        mock_core.read_namespaced_pod.side_effect = ApiException(status=404)

        e = KubeflowExecutor(image="test:latest", workdir_pvc="my-pvc")
        # job_dir not set

        with (
            patch("kubernetes.watch.Watch") as mock_watch_cls,
            patch("subprocess.check_call"),
        ):
            mock_watch_cls.return_value.stream.return_value = self._make_watch_events("Running")
            e.pull_results("test-job", dest_dir=str(tmp_path))

        mock_core.create_namespaced_pod.assert_called_once()

    # ── _lookup_job_dir ───────────────────────────────────────────────────────

    def test_lookup_job_dir_returns_empty_when_no_jobs_file(self, mock_k8s_clients, tmp_path):
        e = KubeflowExecutor(image="test:latest", workdir_pvc="my-pvc")
        with patch("nemo_run.config.get_nemorun_home", return_value=str(tmp_path)):
            result = e._lookup_job_dir("nonexistent-job")
        assert result == ""

    def test_lookup_job_dir_returns_empty_on_exception(self, mock_k8s_clients):
        e = KubeflowExecutor(image="test:latest", workdir_pvc="my-pvc")
        with patch("nemo_run.config.get_nemorun_home", side_effect=Exception("boom")):
            result = e._lookup_job_dir("test-job")
        assert result == ""

    # ── get_job_body(): pod-template labels / annotations ─────────────────────

    def test_get_trainjob_body_pod_labels_and_annotations(self, mock_k8s_clients):
        e = KubeflowExecutor(
            image="test:latest",
            pod_labels={"nemo-ci/job-id": "42"},
            pod_annotations={"sidecar.istio.io/inject": "false"},
        )
        body = e.get_job_body("pod-labeled", ["echo"])
        meta = body["spec"]["podTemplateOverrides"][0]["metadata"]
        assert meta["labels"] == {"nemo-ci/job-id": "42"}
        assert meta["annotations"] == {"sidecar.istio.io/inject": "false"}

    # ── _maybe_reload_kube_clients(): rebuild after the refresh interval ──────

    def test_maybe_reload_kube_clients_rebuilds_when_stale(self, executor):
        import time

        # Anchor relative to now (monotonic()'s epoch is arbitrary / uptime-based),
        # so age exceeds the refresh interval regardless of the runner's uptime.
        executor._kube_clients_loaded_at = time.monotonic() - (_KUBE_CLIENT_REFRESH_SECONDS + 1)
        with patch.object(executor, "_load_kube_clients") as mock_reload:
            _ = executor._custom_objects_api
        mock_reload.assert_called_once()

    def test_maybe_reload_kube_clients_skips_when_fresh(self, executor):
        import time

        executor._kube_clients_loaded_at = time.monotonic()
        with patch.object(executor, "_load_kube_clients") as mock_reload:
            _ = executor._core_v1_api
        mock_reload.assert_not_called()

    # ── status(): reload the kube client once on a non-API connection error ───

    def test_status_reloads_kube_client_on_connection_error(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.get_namespaced_custom_object.side_effect = [
            RuntimeError("expired client cert"),
            {"status": {"jobsStatus": [{"active": 3, "ready": 3, "succeeded": 0, "failed": 0}]}},
        ]
        with patch.object(executor, "_load_kube_clients") as mock_reload:
            state = executor.status("my-job")
        mock_reload.assert_called_once()
        assert state == KubeflowJobState.RUNNING

    def test_status_returns_none_when_reload_does_not_help(self, executor, mock_k8s_clients):
        mock_custom, _ = mock_k8s_clients
        mock_custom.get_namespaced_custom_object.side_effect = RuntimeError("still broken")
        with patch.object(executor, "_load_kube_clients"):
            assert executor.status("my-job") is None

    # ── fetch_logs(stream): resolve GROUP_RANK, forward rank-0 + last only ────

    def test_fetch_logs_stream_resolves_group_ranks_and_forwards(
        self, executor, mock_k8s_clients, tmp_path
    ):
        """End-to-end stream: pods resolve their GROUP_RANK from worker environ
        (after a first empty sweep that exercises the resolve barrier), and only
        rank-0 + the last global rank reach stdout while every rank is persisted."""
        import io
        import json

        executor.job_dir = str(tmp_path)
        group_rank = {"pod-0": 0, "pod-1": 1, "pod-2": 2}
        pods_json = json.dumps(
            {
                "items": [
                    {
                        "metadata": {
                            "name": p,
                            "labels": {"batch.kubernetes.io/job-completion-index": str(i)},
                        }
                    }
                    for i, p in enumerate(group_rank)
                ]
            }
        )
        exec_calls = {"n": 0}

        def fake_run(cmd, *args, **kwargs):
            if "exec" in cmd:
                exec_calls["n"] += 1
                if exec_calls["n"] <= len(group_rank):  # first sweep: workers not up yet
                    return MagicMock(stdout="")
                return MagicMock(stdout=f"GROUP_RANK={group_rank[cmd[2]]}\n")
            return MagicMock(stdout=pods_json)  # kubectl get pods -o json

        stream = io.StringIO(
            "[pod/pod-0/node] 2026-06-01T10:00:01.000000000Z [default0]: rank0-step\n"
            "[pod/pod-1/node] 2026-06-01T10:00:01.500000000Z [default3]: mid-rank\n"
            "[pod/pod-2/node] 2026-06-01T10:00:02.000000000Z [default7]: lastrank-step\n"
            "[pod/pod-0/node] [default0]: no-timestamp-line\n"
        )
        proc = MagicMock()
        proc.stdout = stream

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch("subprocess.Popen", return_value=proc),
            patch("time.sleep"),
            patch.object(
                executor,
                "status",
                side_effect=[KubeflowJobState.RUNNING, KubeflowJobState.SUCCEEDED],
            ),
        ):
            forwarded = "".join(executor.fetch_logs("my-job", stream=True))

        assert exec_calls["n"] >= 2 * len(group_rank)  # both resolve sweeps ran
        assert "rank0-step" in forwarded  # GROUP_RANK 0, local 0
        assert "lastrank-step" in forwarded  # GROUP_RANK 2 (== num_nodes-1), local 7 (== nproc-1)
        assert "no-timestamp-line" in forwarded  # forwarded immediately (no reorder buffer)
        assert "mid-rank" not in forwarded  # neither rank-0 nor last rank
        all_ranks = (tmp_path / "log-allranks_0.out").read_text()
        for marker in ("rank0-step", "mid-rank", "lastrank-step", "no-timestamp-line"):
            assert marker in all_ranks

    def test_fetch_logs_no_follow_forwards_rank0_via_completion_index(
        self, executor, mock_k8s_clients, tmp_path
    ):
        """When GROUP_RANK is unreadable, fall back to the completion-index-0 pod
        for early setup output; the last rank is not forwarded without GROUP_RANK."""
        import json

        executor.job_dir = str(tmp_path)
        pods_json = json.dumps(
            {
                "items": [
                    {
                        "metadata": {
                            "name": f"pod-{i}",
                            "labels": {"batch.kubernetes.io/job-completion-index": str(i)},
                        }
                    }
                    for i in range(3)
                ]
            }
        )

        def fake_run(cmd, *args, **kwargs):
            if "exec" in cmd:
                return MagicMock(stdout="")  # GROUP_RANK not resolvable → completion-index fallback
            if "logs" in cmd:
                return MagicMock(
                    stdout="[pod/pod-0/node] [default0]: setup-output\n"
                    "[pod/pod-2/node] [default7]: last-output\n"
                )
            return MagicMock(stdout=pods_json)

        with patch("subprocess.run", side_effect=fake_run):
            forwarded = "".join(executor.fetch_logs("my-job", stream=False))

        assert "setup-output" in forwarded  # completion-index-0 fallback
        assert "last-output" not in forwarded  # no GROUP_RANK → last rank not forwarded
        all_ranks = (tmp_path / "log-allranks_0.out").read_text()
        assert "setup-output" in all_ranks and "last-output" in all_ranks

    # ── copy_to_workspace / copy_from_workspace (arbitrary-path PVC sync) ─────

    def test_copy_to_workspace_uses_data_mover(self, executor, mock_k8s_clients):
        executor.workdir_pvc = "model-cache"
        with (
            patch.object(executor, "_start_data_mover_pod") as start,
            patch.object(executor, "_rsync_to_pod") as rsync,
            patch.object(executor, "_delete_data_mover_pod") as delete,
        ):
            executor.copy_to_workspace("/local/dir", "/nemo-workspace/remote", label="x")
        start.assert_called_once()
        delete.assert_called_once()
        assert rsync.call_args.args[1:] == ("/local/dir", "/nemo-workspace/remote")

    def test_copy_from_workspace_uses_data_mover(self, executor, mock_k8s_clients):
        executor.workdir_pvc = "model-cache"
        with (
            patch.object(executor, "_start_data_mover_pod"),
            patch.object(executor, "_rsync_from_pod") as rsync,
            patch.object(executor, "_delete_data_mover_pod") as delete,
        ):
            executor.copy_from_workspace("/nemo-workspace/remote", "/local/dir")
        assert rsync.call_args.args[1:] == ("/nemo-workspace/remote", "/local/dir")
        delete.assert_called_once()

    def test_copy_workspace_noop_without_pvc(self, executor, mock_k8s_clients):
        executor.workdir_pvc = None
        with patch.object(executor, "_start_data_mover_pod") as start:
            executor.copy_to_workspace("/a", "/b")
            executor.copy_from_workspace("/b", "/a")
        start.assert_not_called()

    def test_copy_from_workspace_cleans_up_pod_on_error(self, executor, mock_k8s_clients):
        executor.workdir_pvc = "model-cache"
        with (
            patch.object(executor, "_start_data_mover_pod"),
            patch.object(executor, "_rsync_from_pod", side_effect=RuntimeError("absent")),
            patch.object(executor, "_delete_data_mover_pod") as delete,
        ):
            with pytest.raises(RuntimeError):
                executor.copy_from_workspace("/nemo-workspace/missing", "/local/dir")
        delete.assert_called_once()  # pod torn down even when the copy raises
