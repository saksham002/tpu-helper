#!/usr/bin/env python3
"""TPU job orchestration CLI.

This script automates the entire workflow for running jobs on TPUs:
1. Finds an available TPU or creates one
2. Sets up the TPU (NFS mount, uv install)
3. Syncs code and runs the user's command
4. Monitors for completion/preemption with Slack notifications
5. Optionally retries on preemption

Example usage:

    # Simple run on v6e-8
    uv run scripts/run_on_tpu.py --tpu-type v6e-8 \
      --command "uv run scripts/train_value_function.py icmmdit_image_libero_rlds"

    # With Slack notifications and retry
    export SLACK_WEBHOOK_URL="https://hooks.slack.com/services/..."
    uv run scripts/run_on_tpu.py --tpu-type v6e-8 \
      --retry-on-preemption \
      --command "uv run scripts/train_value_function.py icmmdit_image_libero_rlds"

    # Use specific TPU
    uv run scripts/run_on_tpu.py --tpu-name v6e-0 --tpu-type v6e-8 \
      --command "uv run scripts/train_value_function.py icmmdit_image_libero_rlds"
"""

import dataclasses
import logging
from pathlib import Path
import subprocess
import sys
import threading
import time

import tyro

from tpu_helper.buckets import localize_command
from tpu_helper.code_sync import install_deps
from tpu_helper.code_sync import install_uv
from tpu_helper.code_sync import stage_file
from tpu_helper.code_sync import sync_code
from tpu_helper.code_sync import sync_wandb_credentials
from tpu_helper.config import DEFAULT_PROJECT
from tpu_helper.config import DEFAULT_TPU_USER
from tpu_helper.config import get_tpu_user
from tpu_helper.config import get_worker_count
from tpu_helper.config import resolve_from_pod
from tpu_helper.gcloud import ssh_command
from tpu_helper.job import JobRunner
from tpu_helper.manager import TPUAllocation
from tpu_helper.manager import allocate_spot_tpu
from tpu_helper.manager import cleanup_preempted
from tpu_helper.manager import find_available_tpu
from tpu_helper.setup import setup_tpu
from tpu_helper.setup import verify_setup
from tpu_helper.slack import SlackNotifier
from tpu_helper.slack import _format_duration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)




@dataclasses.dataclass
class TPUJobConfig:
    """Configuration for running a job on TPU."""

    tpu_type: str
    """TPU type (e.g., 'v6e-8', 'v5e-128')."""

    command: str
    """Command to run on the TPU."""

    tpu_name: str | None = None
    """Specific TPU name to use (optional). If not specified, finds or creates one."""

    user: str = DEFAULT_TPU_USER
    """Key in TPU_USERS; determines resource names and the regional write bucket."""

    project: str = DEFAULT_PROJECT
    """GCP project searched for pods, quota and Filestore instances."""

    spot: bool = False
    """Race every zone with live spot quota instead of reusing a reserved pod."""

    done_marker: str | None = None
    """Empty GCS object the remote command creates on success. Its presence is how a fresh
    launcher learns the work already finished; it is deleted once detected, so the handshake
    is one-shot and cannot go stale."""

    nfs_user: str = ""
    """Per-user subdirectory under the NFS mount. Defaults to the resolved user's
    nfs_directory; only set it to share a pod set up under someone else's name."""

    stage_files: tuple[str, ...] = ()
    """``gs://uri=~/dest/path`` pairs copied to every worker on a pod with no shared
    filesystem. Use for large read-only assets a job needs locally, such as model weights."""

    working_dir: str = ""
    """Working directory on the TPU. Defaults to <nfs mount>/<nfs_user>/<repo name> when the
    pod has NFS, and ~/<repo name> when it does not."""

    sync_code: bool = True
    """Whether to sync code before running."""

    install_deps: bool = False
    """Whether to run uv sync on the TPU after syncing code."""

    local_code_dir: str = dataclasses.field(default_factory = lambda: str(Path(__file__).resolve().parents[1]))
    """Local code directory to sync from."""

    retry_on_preemption: bool = False
    """Whether to retry the job if the TPU is preempted."""

    max_retries: int | None = None
    """Maximum number of retries (None = infinite)."""

    slack_webhook_url: str | None = None
    """Slack webhook URL for notifications."""

    poll_interval: int = 30
    """Seconds between job status checks."""

    wait_timeout: int = 600
    """Seconds to wait for TPU to become ready."""

    race_timeout: int = 21600
    """Seconds a spot race may ride the queue. Stockouts last hours, so this is far larger
    than wait_timeout: timing out deletes every candidate, losing queue position."""

    rss_guard_interval: int = 300
    """Seconds between host-RSS checks while a job runs. 0 disables the guard."""

    verbose: bool = False
    """Show all gcloud commands being executed."""

    local_tmux: bool = True
    """Create a local tmux session with one window per worker for viewing outputs."""


def find_or_create_tpu(config: TPUJobConfig) -> TPUAllocation:
    """Resolve the pod to run on, and where it lives.

    A named pod must already exist and describes itself. An unnamed spot launch races
    every zone with live quota; an unnamed reserved launch reuses an idle pod of the
    right shape wherever it is.
    """
    if config.tpu_name:
        logger.info("Using specified TPU: %s", config.tpu_name)
        resolved = resolve_from_pod(
            config.tpu_name, user=config.user, project=config.project, tpu_type=config.tpu_type
        )
        return TPUAllocation(name=config.tpu_name, config=resolved)

    if config.spot:
        logger.info("Allocating spot %s across every zone with quota...", config.tpu_type)
        return allocate_spot_tpu(
            config.tpu_type, user=config.user, project=config.project, timeout=config.race_timeout
        )

    logger.info("Looking for an available %s TPU...", config.tpu_type)
    # Scope to this user's own pods: matching on family prefix alone would adopt someone
    # else's reserved pod of the same shape.
    allocation = find_available_tpu(
        config.tpu_type,
        project=config.project,
        user=config.user,
        resource_owner=get_tpu_user(config.user).resource_owner,
    )
    if allocation is None:
        raise RuntimeError(
            f"No idle {config.tpu_type} TPU exists. Reserved launches target an existing pod; "
            "pass --tpu-name, create one, or use --spot to race for capacity."
        )
    logger.info("Found available TPU %s in %s", allocation.name, allocation.config.zone)
    return allocation


def adjust_mesh_flags(command: str, tpu_config) -> str:
    """Make the FSDP axis expressible on the pod that was actually allocated.

    A pod's physical mesh is [4, hosts, 1] — four chips per host. An FSDP axis is only
    assignable if it is a product of a subset of those axis sizes, so a config written for
    a 16-host v5e-64 asks for 16 and fails on a v6e-32, whose mesh is [4, 8, 1]:

        NotImplementedError: Failed to find assignment for logical_axis_index 1 of
        size 16 with remaining assignable mesh [4, 8, 1]

    The host count is always an axis, so it is the safe choice. Only applied when the
    command does not already pin the value.
    """
    if tpu_config.family != "v6e" or "--fsdp-devices" in command:
        return command
    hosts = get_worker_count(tpu_config.tpu_type)
    logger.info("Setting --fsdp-devices=%d for %s (mesh [4, %d, 1])", hosts, tpu_config.tpu_type, hosts)
    return f"{command} --fsdp-devices={hosts}"


def worker_rss_over_limit(allocation: TPUAllocation, *, job_pattern: str = "scripts/train") -> str | None:
    """Return a description of the worst offending worker, or None if all are under.

    The ceiling is the family's host RAM less headroom: a worker that crosses it is about
    to be OOM-killed and will drop the JAX coordinator, so the run is better killed and
    reported than silently relaunched into the same memory profile.
    """
    limit_mb = int(allocation.config.host_ram_gb * 1024 * 0.95)
    awk = (
        "max=$(ps -eo rss=,comm=,args= | awk -v pat='" + job_pattern + "' "
        "'$2 ~ /^python/ && index($0, pat) > 0 { if ($1 > m) m = $1 } END { print m + 0 }'); "
        'echo "RSSMB $(hostname) $((max / 1024))"'
    )
    try:
        result = ssh_command(
            allocation.name, allocation.config.zone, awk,
            project=allocation.config.project, worker="all", check=False,
        )
    except Exception as e:
        logger.warning("RSS probe failed on %s: %s", allocation.name, e)
        return None

    worst: tuple[str, int] | None = None
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "RSSMB" and parts[2].isdigit():
            megabytes = int(parts[2])
            if worst is None or megabytes > worst[1]:
                worst = (parts[1], megabytes)
    if worst is None:
        return None
    logger.info("worker RSS max: %s %d MB (limit %d MB)", worst[0], worst[1], limit_mb)
    return f"{worst[0]}={worst[1]}MB" if worst[1] > limit_mb else None


def _marker_exists(marker: str) -> bool:
    result = subprocess.run(
        ["gcloud", "storage", "ls", marker], capture_output=True, text=True, timeout=300, check=False
    )
    return result.returncode == 0


def consume_done_marker(marker: str | None) -> bool:
    """Return whether the work already completed, clearing the marker if so.

    Generic by construction: run_on_tpu knows nothing about checkpoints, only that the
    command it was given reported success by creating this object.
    """
    if not marker or not _marker_exists(marker):
        return False
    logger.info("Completion marker %s present: work already finished", marker)
    subprocess.run(["gcloud", "storage", "rm", marker], capture_output=True, text=True, timeout=300, check=False)
    return True


def command_with_done_marker(command: str, marker: str | None) -> str:
    """Append marker creation so only a successful command records completion."""
    if not marker:
        return command
    return f"{command} && gcloud storage cp /dev/null {marker}"


def run_job(config: TPUJobConfig) -> int:
    """Run a job on TPU with optional retry on preemption.

    Args:
        config: Job configuration

    Returns:
        Exit code (0 for success, non-zero for failure)
    """
    notifier = SlackNotifier(config.slack_webhook_url)
    retry_count = 0

    while True:
        # Lets a preemption-retry loop terminate instead of relaunching forever.
        if consume_done_marker(config.done_marker):
            return 0

        try:
            allocation = find_or_create_tpu(config)
        except Exception as e:
            logger.error("Failed to find or create TPU: %s", e)
            notifier.notify_error("N/A", str(e), config.command)
            return 1

        # Zone, NFS and the RSS ceiling all come from the pod that was actually allocated.
        tpu_name = allocation.name
        tpu_config = allocation.config

        # Remote paths depend on whether this pod has a shared filesystem, which is only
        # known once it is allocated: a local-disk pod keeps everything in each worker's
        # own home directory.
        nfs_user = config.nfs_user or tpu_config.nfs_directory
        repo_name = Path(config.local_code_dir).name
        if tpu_config.uses_nfs:
            remote_base = f"{tpu_config.nfs_mount_path}/{nfs_user}"
            sync_workers = None
        else:
            remote_base = "~"
            sync_workers = list(range(get_worker_count(config.tpu_type)))
        run_config = dataclasses.replace(
            config,
            working_dir=config.working_dir or f"{remote_base}/{repo_name}",
        )
        config = run_config

        # A raced pod can land in any US/EU zone, so point the command's GCS paths at that
        # region before running it. Reserved launches never move and are left alone.
        if config.spot:
            try:
                localized, rewrites = localize_command(config.command, tpu_config)
            except Exception as e:
                logger.error("Failed to localize GCS paths for %s: %s", tpu_config.zone, e)
                notifier.notify_error(tpu_name, str(e), config.command)
                return 1
            if rewrites:
                config = dataclasses.replace(config, command=localized)

        config = dataclasses.replace(config, command=adjust_mesh_flags(config.command, tpu_config))

        if not verify_setup(tpu_name, tpu_config, nfs_user=nfs_user):
            logger.info("Setting up TPU %s...", tpu_name)
            try:
                setup_tpu(tpu_name, tpu_config)
                if not tpu_config.uses_nfs:
                    # Each worker needs its own uv and its own copy of the PaliGemma
                    # weights; neither can be shared without a filesystem.
                    install_uv(tpu_name, tpu_config.zone, tpu_config.project)
                    for spec in config.stage_files:
                        stage_file(tpu_name, tpu_config.zone, tpu_config.project, spec)
            except Exception as e:
                logger.error("Failed to setup TPU: %s", e)
                notifier.notify_error(tpu_name, f"Setup failed: {e}", config.command)
                return 1

        if config.sync_code:
            logger.info("Syncing code to TPU %s...", tpu_name)
            try:
                sync_code(
                    config.local_code_dir,
                    tpu_name,
                    tpu_config.zone,
                    config.working_dir,
                    tpu_config.project,
                    workers=sync_workers,
                )
                # Dependencies first: on a local-disk pod the venv does not exist yet and
                # everything downstream installs into it. On NFS it is pre-built.
                if config.install_deps or not tpu_config.uses_nfs:
                    install_deps(
                        tpu_name, tpu_config.zone, config.working_dir, tpu_config.project,
                        tpu_config.nfs_mount_path if tpu_config.uses_nfs else None,
                        nfs_user=nfs_user,
                    )
                sync_wandb_credentials(tpu_name, tpu_config.zone, tpu_config.project)
            except subprocess.CalledProcessError as e:
                logger.error("Failed to sync code: %s", e)
                if e.stdout:
                    logger.error("Command stdout:\n%s", e.stdout)
                if e.stderr:
                    logger.error("Command stderr:\n%s", e.stderr)
                notifier.notify_error(tpu_name, f"Code sync failed: {e}", config.command)
                return 1
            except Exception as e:
                logger.error("Failed to sync code: %s", e)
                notifier.notify_error(tpu_name, f"Code sync failed: {e}", config.command)
                return 1

        num_workers = get_worker_count(config.tpu_type)
        runner = JobRunner(
            tpu_name,
            tpu_config.zone,
            tpu_config.project,
            config.working_dir,
            notifier,
            num_workers = num_workers,
            nfs_mount_path = tpu_config.nfs_mount_path,
            nfs_user = config.nfs_user,
        )

        notifier.notify_started(tpu_name, config.tpu_type, config.command)
        start_time = time.time()

        try:
            runner.start_job(command_with_done_marker(config.command, config.done_marker))
        except Exception as e:
            logger.error("Failed to start job: %s", e)
            notifier.notify_error(tpu_name, f"Failed to start job: {e}", config.command)
            return 1

        if config.local_tmux and runner.create_local_tmux_session():
            logger.info(
                "Attach to local tmux session with: tmux attach-session -t %s",
                runner.local_session_name,
            )

        rss_breach: list[str] = []
        stop_guard = threading.Event()

        # Bind every loop variable as a default: the closure outlives one iteration of the
        # retry loop, and late binding would let it police the previous pod.
        def _guard(
            stop=stop_guard, alloc=allocation, breach=rss_breach,
            name=tpu_name, cfg=tpu_config, interval=config.rss_guard_interval,
        ) -> None:
            while not stop.wait(interval):
                over = worker_rss_over_limit(alloc)
                if over:
                    breach.append(over)
                    logger.error("Host RSS over limit on %s (%s); killing the run", name, over)
                    ssh_command(name, cfg.zone, "sudo pkill -9 python",
                                project=cfg.project, worker="all", check=False)
                    return

        guard_thread = None
        if config.rss_guard_interval > 0:
            guard_thread = threading.Thread(target=_guard, daemon=True)
            guard_thread.start()

        try:
            status = runner.monitor_job(poll_interval=config.poll_interval)
            stop_guard.set()
            duration = time.time() - start_time

            if rss_breach:
                # Relaunching would reproduce the same memory profile, so stop instead.
                notifier.notify_error(tpu_name, f"host RSS over limit ({rss_breach[0]})", config.command)
                return 1

            if status.state == "completed":
                notifier.notify_completion(tpu_name, config.command, duration, success=True)
                logger.info("Job completed successfully in %s", _format_duration(duration))
                return 0

            if status.state == "preempted":
                cleanup_preempted(config.tpu_type, project=config.project)

                can_retry = config.retry_on_preemption and (
                    config.max_retries is None or retry_count < config.max_retries
                )
                # A reserved retry would look for an idle pod that preemption just removed
                # and raise "no idle TPU"; only a spot launch can actually re-acquire.
                if can_retry and not config.spot:
                    logger.error(
                        "--retry-on-preemption needs --spot: a reserved launch has no way to "
                        "re-acquire capacity after its pod is gone."
                    )
                    can_retry = False

                if can_retry:
                    retry_count += 1
                    notifier.notify_preemption(tpu_name, config.command, retry_count, config.max_retries)
                    logger.info("TPU preempted, retrying (attempt %s)...", retry_count)
                    config = dataclasses.replace(config, tpu_name=None)
                    continue
                notifier.notify_error(tpu_name, "Preempted, max retries exceeded", config.command)
                logger.error("TPU preempted, max retries exceeded")
                return 1

            # Check for TPU lockfile error and auto-recover
            if status.output_tail and "libtpu_lockfile" in status.output_tail:
                logger.warning("Detected TPU lockfile error, clearing lockfile and retrying...")
                try:
                    ssh_command(
                        tpu_name,
                        tpu_config.zone,
                        "sudo rm -f /tmp/libtpu_lockfile",
                        project=tpu_config.project,
                        worker="all",
                    )
                    logger.info("Cleared TPU lockfile on all workers")
                    # Retry the job
                    retry_count += 1
                    if config.max_retries is None or retry_count <= (config.max_retries or 3):
                        logger.info("Retrying job after lockfile cleanup (attempt %s)...", retry_count)
                        continue
                except Exception as e:
                    logger.error("Failed to clear lockfile: %s", e)

            notifier.notify_completion(
                tpu_name, config.command, duration, success=False, output_tail=status.output_tail
            )
            logger.error("Job failed with exit code %s", status.exit_code)
            if status.output_tail:
                logger.error("Last output:\n%s", status.output_tail)
            return status.exit_code or 1
        finally:
            if config.local_tmux:
                runner.cleanup_local_tmux_session()


if __name__ == "__main__":
    config = tyro.cli(TPUJobConfig)
    if config.verbose:
        logging.getLogger("tpu_helper.gcloud").setLevel(logging.DEBUG)
    exit_code = run_job(config)
    sys.exit(exit_code)
