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

"""
This contains the Nemo Slurm scheduler which can be used to run TorchX
components on a Nemo compatible Slurm cluster.
"""

import csv
import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional, TextIO

from torchx.schedulers.api import (
    AppDryRunInfo,
    DescribeAppResponse,
    ListAppResponse,
    Stream,
    filter_regex,
    split_lines_iterator,
)
from torchx.schedulers.local_scheduler import LogIterator
from torchx.schedulers.slurm_scheduler import (
    SLURM_STATES,
    SlurmScheduler,
)
from torchx.specs import (
    AppDef,
    AppState,
    ReplicaStatus,
    Role,
    RoleStatus,
)
from torchx.specs.api import is_terminal

from nemo_run.config import (
    RUNDIR_NAME,
    USE_WITH_RAY_CLUSTER_KEY,
    from_dict,
    get_nemorun_home,
)
from nemo_run.core.execution.base import Executor
from nemo_run.core.execution.slurm import SlurmBatchRequest, SlurmExecutor, SlurmJobDetails
from nemo_run.core.tunnel.client import LocalTunnel, PackagingJob, SSHTunnel, Tunnel
from nemo_run.exceptions import PersistentSacctFailure
from nemo_run.run import experiment as run_experiment
from nemo_run.run.ray.slurm import SlurmRayRequest
from nemo_run.run.torchx_backend.schedulers.api import SchedulerMixin

MAX_CONSECUTIVE_SACCT_FAILURES = 30

log: logging.Logger = logging.getLogger(__name__)
SLURM_JOB_DIRS = os.path.join(get_nemorun_home(), ".slurm_jobs")


# Keep polling until every reported component is terminal. Once all finish,
# failure takes precedence over cancellation and success.
_COMPONENT_PRIORITY = (
    AppState.RUNNING,
    AppState.PENDING,
    AppState.UNKNOWN,
    AppState.FAILED,
    AppState.CANCELLED,
    AppState.SUCCEEDED,
)


def _component_state(state: str | list[str] | None) -> AppState:
    # Newer sacct JSON reports the primary state followed by optional flags.
    if not state:
        return AppState.UNKNOWN
    if isinstance(state, list):
        state = state[0]
    # The text form can include a reason ("CANCELLED by 1000") or a trailing "+".
    return SLURM_STATES.get(state.partition(" ")[0].rstrip("+"), AppState.UNKNOWN)


class SlurmTunnelScheduler(SchedulerMixin, SlurmScheduler):  # type: ignore
    def __init__(
        self, session_name: str, experiment: Optional[run_experiment.Experiment] = None
    ) -> None:
        self.tunnel: Optional[Tunnel] = None
        super().__init__(session_name)
        self.experiment = experiment
        self._consecutive_sacct_failures: dict[str, int] = {}
        self._start_time_threads: dict[str, threading.Thread] = {}
        self._start_time_stop_events: dict[str, threading.Event] = {}

    # TODO: Move this into the SlurmExecutor
    def _initialize_tunnel(self, tunnel: SSHTunnel | LocalTunnel):
        if self.tunnel == tunnel:
            return

        experiment = self.experiment or run_experiment._current_experiment.get(None)
        if experiment and tunnel.key in experiment.tunnels:
            self.tunnel = experiment.tunnels[tunnel.key]
            return

        self.tunnel = tunnel

        if experiment:
            experiment.tunnels[tunnel.key] = self.tunnel

    def _submit_dryrun(self, app: AppDef, cfg: Executor) -> AppDryRunInfo[Any]:  # type: ignore
        assert isinstance(cfg, SlurmExecutor), f"{cfg.__class__} not supported for slurm scheduler."
        executor = cfg

        # Reuse tunnel if already exists
        self._initialize_tunnel(executor.tunnel)
        assert self.tunnel
        executor.tunnel = self.tunnel  # type: ignore

        job_dir = executor.job_dir
        assert isinstance(job_dir, str), "job_dir must be str"

        partition = executor.partition
        assert partition is None or isinstance(partition, str), "partition must be str"

        executor.package(packager=executor.packager, job_name=Path(job_dir).name)

        values = executor.macro_values()

        if app.metadata and app.metadata.get(USE_WITH_RAY_CLUSTER_KEY, False):
            srun_cmds: list[list[str]] = []

            for role in app.roles:
                if values:
                    role = values.apply(role)
                srun_cmd = [role.entrypoint] + role.args
                srun_cmds.append([" ".join(srun_cmd)])

            # For heterogeneous jobs, ensure run_as_group is set for command group mapping
            if executor.heterogeneous and executor.resource_group:
                executor.run_as_group = True
                # Validate that command groups align with resource groups
                if len(srun_cmds) != len(executor.resource_group):
                    log.warning(
                        f"Heterogeneous job has {len(executor.resource_group)} resource groups "
                        f"but {len(srun_cmds)} roles. Command groups should match resource groups "
                        f"for proper het-group mapping."
                    )

            command = [app.roles[0].entrypoint] + app.roles[0].args
            # Use Ray template from executor configuration
            ray_template_name = executor.ray_template
            ray_template_dir = None
            if os.path.isabs(ray_template_name) or os.path.dirname(ray_template_name):
                ray_template_name = os.path.basename(ray_template_name)
                ray_template_dir = os.path.dirname(os.path.abspath(executor.ray_template))
            req = SlurmRayRequest(
                name=app.roles[0].name,
                launch_cmd=["sbatch", "--requeue", "--parsable"],
                command=" ".join(command),
                cluster_dir=os.path.join(executor.tunnel.job_dir, Path(job_dir).name, "ray"),
                template_name=ray_template_name,
                template_dir=ray_template_dir,
                executor=executor,
                workdir=f"/{RUNDIR_NAME}/code",
                nemo_run_dir=os.path.join(executor.tunnel.job_dir, Path(job_dir).name),
                command_groups=srun_cmds,
            )
        else:
            srun_cmds: list[list[str]] = []
            jobs = []
            envs = {}

            if values:
                executor.env_vars = {
                    key: values.substitute(arg) for key, arg in executor.env_vars.items()
                }
                for resource_req in executor.resource_group:
                    resource_req.env_vars = {
                        key: values.substitute(arg) for key, arg in resource_req.env_vars.items()
                    }

            for role in app.roles:
                if values:
                    role = values.apply(role)
                srun_cmd = [role.entrypoint] + role.args
                srun_cmds.append([" ".join(srun_cmd)])
                jobs.append(role.name)
                envs |= role.env

            cmd = ["sbatch", "--requeue", "--parsable"]
            req = SlurmBatchRequest(
                launch_cmd=cmd,
                jobs=jobs,
                command_groups=srun_cmds,
                executor=executor,
                max_retries=min(role.max_retries for role in app.roles),
                extra_env=envs,
                launcher=executor.get_launcher(),
            )

        # Write and copy sbatch script
        sbatch_dir = executor.experiment_dir
        path = os.path.join(sbatch_dir, f"{executor.job_name}_sbatch.sh")
        script = req.materialize()

        with open(path, "w") as f:
            f.write(script)

        return AppDryRunInfo(req, repr)

    def _poll_job_start_time(
        self, job_id: str, tunnel: Tunnel, stop_event: threading.Event
    ) -> None:
        attempt = 0
        while not stop_event.is_set():
            try:
                result = tunnel.run(
                    f"squeue --start --noheader -j {job_id} -o '%i|%S|%T'",
                    warn=True,
                    hide=True,
                )
                output = (result.stdout or "").strip()
                if output and result.return_code == 0:
                    # Array jobs produce one line per task — print only the first
                    line = output.splitlines()[0]
                    parts = line.strip().split("|")
                    if len(parts) >= 3:
                        _, start_time, state = parts[0].strip(), parts[1].strip(), parts[2].strip()
                        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        print(
                            f"[SLURM] Job {job_id} - State: {state}, Estimated start: {start_time}, Current time: {now}",
                            flush=True,
                        )
                        if state.upper() not in ("PENDING", "CF", "CONFIGURING"):
                            return
                else:
                    print(f"[SLURM] Job {job_id} is no longer pending.", flush=True)
                    return
            except Exception as e:
                log.debug(f"Failed to poll start time for job {job_id}: {e}")

            delay = min(30 * (2**attempt), 900)
            attempt += 1
            stop_event.wait(delay)

    def schedule(self, dryrun_info: AppDryRunInfo[SlurmBatchRequest | SlurmRayRequest]) -> str:  # type: ignore
        # Setup
        req = dryrun_info.request
        slurm_executor = dryrun_info.request.executor
        assert slurm_executor.experiment_id, "Executor not assigned to experiment."

        job_dir = slurm_executor.job_dir
        tunnel = slurm_executor.tunnel
        assert tunnel, f"Tunnel required for {self.__class__}"
        assert job_dir, f"Need to provide job_dir for {self.__class__}"

        self._initialize_tunnel(tunnel)
        assert self.tunnel, f"Cannot initialize tunnel {tunnel}"

        dst_path = os.path.join(self.tunnel.job_dir, f"{slurm_executor.job_name}_sbatch.sh")

        if slurm_executor.dependencies:
            cmd = ["sbatch", "--requeue", "--parsable"]
            slurm_deps = slurm_executor.parse_deps()
            cmd.append(f"--dependency={slurm_executor.dependency_type}:{':'.join(slurm_deps)}")
            req.launch_cmd = cmd

        # Run sbatch script
        req.launch_cmd += [dst_path]
        job_id = self.tunnel.run(" ".join(req.launch_cmd)).stdout.strip()

        # Save metadata
        _save_job_dir(job_id, job_dir, tunnel, slurm_executor.job_details.ls_term)

        if slurm_executor.poll_estimated_start_time:
            # Stop any existing polling thread for this job_id (retry scenario)
            if job_id in self._start_time_stop_events:
                self._start_time_stop_events.pop(job_id).set()
                self._start_time_threads.pop(job_id, None)

            stop_event = threading.Event()
            self._start_time_stop_events[job_id] = stop_event
            thread = threading.Thread(
                target=self._poll_job_start_time,
                args=(job_id, self.tunnel, stop_event),
                daemon=True,
                name=f"slurm-start-time-{job_id}",
            )
            self._start_time_threads[job_id] = thread
            thread.start()

        return job_id

    def _cancel_existing(self, app_id: str) -> None:
        job_dirs = _get_job_dirs()
        if app_id in job_dirs:
            _, tunnel_cfg, _ = job_dirs[app_id]
            self._initialize_tunnel(tunnel_cfg)
        else:
            return None

        assert self.tunnel, "Tunnel is None."
        self.tunnel.run(f"scancel {app_id}", hide=False)

        if app_id in self._start_time_stop_events:
            self._start_time_stop_events.pop(app_id).set()
            self._start_time_threads.pop(app_id, None)

    def describe(self, app_id: str) -> Optional[DescribeAppResponse]:
        try:
            job_dirs = _get_job_dirs()
        except OSError as e:
            log.warning(f"Could not read job dirs file, returning UNKNOWN status for {app_id}: {e}")
            return DescribeAppResponse(app_id=app_id, state=AppState.UNKNOWN)
        if app_id in job_dirs:
            _, tunnel_cfg, _ = job_dirs[app_id]
            self._initialize_tunnel(tunnel_cfg)
        else:
            return None

        assert self.tunnel, "Tunnel is None."
        try:
            # SACCT_FORMAT can omit columns needed to identify and aggregate components.
            # Expand pending array ranges (e.g. 123_[2,10]) into individual allocations.
            p = self.tunnel.run(
                f"sacct --parsable2 -j {app_id} --format=JobID,State,JobName --array"
            )
        except Exception as e:
            count = self._consecutive_sacct_failures.get(app_id, 0) + 1
            self._consecutive_sacct_failures[app_id] = count
            if count >= MAX_CONSECUTIVE_SACCT_FAILURES:
                raise PersistentSacctFailure(
                    f"sacct failed {count} consecutive times for job {app_id}: {e}"
                ) from e
            log.warning(
                f"Failed to query sacct for job {app_id} ({count}/{MAX_CONSECUTIVE_SACCT_FAILURES}): "
                f"{e}. Treating as transient."
            )
            return DescribeAppResponse(app_id=app_id, state=AppState.UNKNOWN)
        self._consecutive_sacct_failures.pop(app_id, None)
        output = p.stdout.strip().split("\n")

        if len(output) <= 1:
            return None

        reader = csv.DictReader(output, delimiter="|")

        # Match the job itself, heterogeneous components (123+2), or array
        # tasks (123_2), excluding steps such as 123_2.batch. Sort numerically
        # so row order cannot change replica IDs or break ties.
        allocation = re.compile(rf"{re.escape(app_id)}(?:[+_]([0-9]+))?")
        allocations = {}
        for row in reader:
            match = allocation.fullmatch(row["JobID"])
            if match:
                allocations[int(match[1] or 0)] = row

        roles = {}
        roles_statuses = {}
        component_states = []
        for index in sorted(allocations):
            row = allocations[index]
            state = row["State"]
            state_enum = _component_state(state)
            component_states.append((state_enum, state))

            _, _, role = row["JobName"].rpartition(".")
            if not role:
                # name should always have at least 3 parts but sometimes sacct
                # is slow to update
                continue
            if role not in roles:
                roles[role] = Role(name=role, num_replicas=0, image="")
                roles_statuses[role] = RoleStatus(role, [])
            replicas = roles_statuses[role].replicas
            replicas.append(
                ReplicaStatus(id=len(replicas), role=role, state=state_enum, hostname="")
            )
            roles[role].num_replicas = len(replicas)

        app_state, msg = min(
            component_states,
            key=lambda item: _COMPONENT_PRIORITY.index(item[0]),
            default=(AppState.UNKNOWN, ""),
        )
        return DescribeAppResponse(
            app_id=app_id,
            roles=list(roles.values()),
            roles_statuses=list(roles_statuses.values()),
            state=app_state,
            msg=msg,
        )

    def list(self) -> list[ListAppResponse]:
        # By default sacct only returns accounting information of jobs launched on the current day
        # To return all jobs launched, set starttime to one second past unix epoch time
        # Starttime will be modified when listing jobs by timeframe is supported
        assert self.tunnel, "Tunnel is None."
        p = self.tunnel.run("sacct --json -S1970-01-01-00:00:01")
        output_json = json.loads(p.stdout.strip())
        apps: list[ListAppResponse] = []
        groups: dict[tuple[str | None, int], ListAppResponse] = {}
        for job in output_json["jobs"]:
            state = _component_state(job["state"].get("current"))
            leader = (job.get("het") or {}).get("job_id") or (job.get("array") or {}).get("job_id")
            if not leader:
                apps.append(ListAppResponse(app_id=str(job["job_id"]), state=state))
                continue

            # Group by the handle returned by sbatch, not individual task IDs.
            key = (job.get("cluster"), leader)
            if key not in groups:
                groups[key] = ListAppResponse(app_id=str(leader), state=state)
                apps.append(groups[key])
            else:
                app = groups[key]
                app.state = min(app.state, state, key=_COMPONENT_PRIORITY.index)
        return apps

    def log_iter(
        self,
        app_id: str,
        role_name: str,
        k: int = 0,
        regex: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        should_tail: bool = False,
        streams: Optional[Stream] = None,
    ) -> Iterable[str]:
        if since or until:
            log.warning(
                f"since and/or until times specified for {self.__class__}.log_iter."
                " These will be ignored and all log lines will be returned"
            )

        job_dirs = _get_job_dirs()
        if app_id in job_dirs:
            local_dir, tunnel_cfg, ls_term = job_dirs[app_id]
            self._initialize_tunnel(tunnel_cfg)

            local_paths = SlurmJobDetails(folder=local_dir, job_name=role_name)
            local_file = str(local_paths.stdout).replace("%j", app_id)

            iterator = TunnelLogIterator(
                app_id,
                local_file,
                os.path.join(tunnel_cfg.job_dir, Path(local_dir).name),
                self,
                should_tail=should_tail,
                role_name=role_name,
                ls_term=ls_term,
            )
            # sometimes there's multiple lines per logged line
            iterator = split_lines_iterator(iterator)
            if regex:
                iterator = filter_regex(regex, iterator)
            return iterator
        else:
            return [f"Failed getting logs for {app_id}"]

    def close(self) -> None:
        for stop_event in self._start_time_stop_events.values():
            stop_event.set()
        self._start_time_threads.clear()
        self._start_time_stop_events.clear()


class TunnelLogIterator(LogIterator):
    def __init__(
        self,
        app_id: str,
        local_log_file: str,
        remote_dir: str,
        scheduler: SlurmTunnelScheduler,
        should_tail: bool = True,
        role_name: Optional[str] = None,
        is_local: bool = False,
        ls_term: Optional[str] = None,
    ) -> None:
        self._app_id: str = app_id
        self._log_file: str = local_log_file
        self._remote_dir: str = remote_dir
        self._log_fp: Optional[TextIO] = None
        self._scheduler: SlurmTunnelScheduler = scheduler  # type: ignore
        self._app_finished: bool = not should_tail
        self._role_name = role_name
        self._is_local = is_local
        self._ls_term = ls_term

    def _check_finished(self) -> None:
        # either the app (already finished) was evicted from the LRU cache
        # -- or -- the app reached a terminal state (and still in the cache)
        desc = self._scheduler.describe(self._app_id)
        if not desc or is_terminal(desc.state):
            self._app_finished = True
        else:
            self._app_finished = False

        if self._scheduler.tunnel:
            try:
                for _ in range(5):
                    extension = os.path.splitext(self._log_file)[1]
                    ls_term = (
                        self._ls_term
                        if self._ls_term
                        else os.path.join(self._remote_dir, f"log*{extension}")
                    )
                    ls_term = ls_term.replace("%j", self._app_id)
                    ls_output = self._scheduler.tunnel.run(
                        f"ls -1 {ls_term} 2> /dev/null",
                        warn=True,
                    ).stdout.strip()
                    remote_log_files = ls_output.split("\n") if ls_output else []
                    if len(remote_log_files) >= 1:
                        if self._is_local:
                            self._log_file = remote_log_files[0]
                        else:
                            self._scheduler.tunnel.get(remote_log_files[0], self._log_file)
                        break
                    time.sleep(1)
            except Exception as e:
                log.warning(
                    f"Failed fetching logs from remote (will display logs from previous fetch): {e}"
                )


def create_scheduler(session_name: str, **kwargs: Any) -> SlurmTunnelScheduler:
    experiment = kwargs.pop("experiment", None)
    return SlurmTunnelScheduler(
        session_name=session_name,
        experiment=experiment,
    )


def _save_job_dir(
    job_id: str, local_job_dir: str, tunnel: SSHTunnel | LocalTunnel, ls_term: str
) -> None:
    os.makedirs(os.path.dirname(SLURM_JOB_DIRS), exist_ok=True)
    with open(SLURM_JOB_DIRS, "a+") as f:
        f.write(
            f"{job_id} = {ls_term},{local_job_dir},{tunnel.__class__.__name__},{json.dumps(asdict(tunnel))}\n"
        )


def _get_job_dirs(retries: int = 5) -> dict[str, tuple[str, SSHTunnel | LocalTunnel, str]]:
    last_exc: OSError | None = None
    for attempt in range(retries):
        try:
            with open(SLURM_JOB_DIRS, "rt") as f:
                lines = f.readlines()
            break
        except FileNotFoundError:
            return {}
        except OSError as e:
            last_exc = e
            delay = min(2**attempt, 30)
            log.warning(
                f"OSError reading {SLURM_JOB_DIRS} (attempt {attempt + 1}/{retries}): {e}. "
                f"Retrying in {delay}s..."
            )
            time.sleep(delay)
    else:
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(
            f"Failed to read {SLURM_JOB_DIRS} after {retries} retries, but no OSError was captured."
        )

    out = {}
    for line in lines:
        first, _, second = line.partition("=")
        if not first or not second:
            continue
        value = second.strip().split(",", maxsplit=3)
        if len(value) not in [3, 4]:
            continue

        if len(value) == 4:
            ls_term = value.pop(0)
        else:
            ls_term = ""

        local_dir = value[0]
        tunnel_cls = SSHTunnel if value[1] == SSHTunnel.__name__ else LocalTunnel
        try:
            tunnel = from_dict(json.loads(value[2]), tunnel_cls)
            for key, job in tunnel.packaging_jobs.items():
                if isinstance(job, dict):
                    tunnel.packaging_jobs[key] = from_dict(job, PackagingJob)
        except Exception:
            continue

        out[first.strip()] = (local_dir, tunnel, ls_term)
    return out
