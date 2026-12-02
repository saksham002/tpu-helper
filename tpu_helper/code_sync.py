"""Getting code, dependencies and credentials onto a pod.

Every function takes the pod's :class:`~tpu_helper.config.RemoteLayout`, so where things
go and which workers they go to is decided once, by the layout, rather than re-derived from
an NFS mount path and a defaulted user name in each signature.
"""

import concurrent.futures
import logging
from pathlib import Path
import subprocess

from tpu_helper.config import PodConfig
from tpu_helper.config import RemoteLayout
from tpu_helper.gcloud import _apply_ssh_user
from tpu_helper.gcloud import ssh_command

logger = logging.getLogger(__name__)

# Big gitignored trees rsync skips anyway (--filter=:- .gitignore) and which would take
# minutes to walk if the permission fix recursed into them.
_CHMOD_SKIP_DIRS = "checkpoints data wandb .venv __pycache__ logs"


def sync_code(
    local_dir: str | Path,
    tpu_name: str,
    config: PodConfig,
    layout: RemoteLayout,
    *,
    dry_run: bool = False,
    remote_dir: str | None = None,
) -> None:
    """Sync code to a TPU, into ``remote_dir`` or the layout's working directory.

    With shared NFS one worker suffices, since every worker sees the same filesystem. On a
    local-disk pod each worker needs its own copy, so they run concurrently — doing eight
    serially costs ~20 minutes.
    """
    targets = layout.sync_workers if layout.sync_workers is not None else [0]
    if len(targets) == 1:
        sync_code_to_worker(
            local_dir, tpu_name, config, layout, worker = targets[0], dry_run = dry_run, remote_dir = remote_dir
        )
        return

    logger.info("Syncing code to %d workers of %s in parallel", len(targets), tpu_name)
    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futures = {
            pool.submit(
                sync_code_to_worker,
                local_dir,
                tpu_name,
                config,
                layout,
                worker = w,
                dry_run = dry_run,
                remote_dir = remote_dir,
            ): w
            for w in targets
        }
        for future in concurrent.futures.as_completed(futures):
            error = future.exception()
            if error is not None:
                errors.append(f"worker {futures[future]}: {error}")
    if errors:
        raise RuntimeError(f"Code sync failed on {len(errors)} worker(s): {'; '.join(errors)}")


def sync_code_to_worker(
    local_dir: str | Path,
    tpu_name: str,
    config: PodConfig,
    layout: RemoteLayout,
    *,
    worker: int = 0,
    dry_run: bool = False,
    remote_dir: str | None = None,
) -> None:
    """Sync code to one worker using rsync over gcloud SSH, respecting .gitignore.

    ``remote_dir`` defaults to the layout's working directory.
    """
    local_dir = Path(local_dir)
    remote_dir = remote_dir or layout.working_dir

    logger.info("Ensuring remote directory exists...")
    ssh_command(tpu_name, config.zone, f"mkdir -p {remote_dir}", project=config.project, worker=str(worker))

    # Make every directory rsync will write into world-writable first. The uid this login
    # maps to differs per worker and per filer, so a tree synced by one pod's worker is
    # routinely unwritable by the next pod's — rsync then fails to stat/mkdir inside it and
    # the launcher aborts. Enumerating code directories was worse: anything not on the list
    # broke on the first uid change.
    logger.info("Fixing file permissions on the sync target...")
    chmod_cmd = " ; ".join(
        [
            f"sudo chmod 777 {remote_dir} 2>/dev/null || true",
            # Top-level files (pyproject.toml, uv.lock, ...): rsync writes via a temp file in
            # the parent, so the parent being 777 is what matters, but open the files too.
            f"sudo find {remote_dir} -maxdepth 1 -type f -exec chmod 666 {{}} + 2>/dev/null || true",
            f"for d in $(ls -A {remote_dir} 2>/dev/null); do "
            f'  case " {_CHMOD_SKIP_DIRS} " in *" $d "*) ;; '
            f"*) [ -d {remote_dir}/$d ] && sudo chmod -R 777 {remote_dir}/$d 2>/dev/null;; esac; "
            "done; true",
        ]
    )
    ssh_command(tpu_name, config.zone, chmod_cmd, project=config.project, worker=str(worker))

    ssh_cmd = (
        f"gcloud compute tpus tpu-vm ssh {_apply_ssh_user(tpu_name)} "
        f"--zone={config.zone} --project={config.project} --worker={worker} --"
    )
    # No -t: preserving mtimes calls utime() on the destination, which requires
    # *ownership*, not write permission. Per-worker uid mappings mean a file synced
    # by an earlier pod is routinely owned by a different uid on this one, so the
    # copy succeeds and then rsync exits 23 ("some files/attrs were not
    # transferred") purely over timestamps. --omit-dir-times covered directories
    # only. Without mtimes, --checksum is what keeps the transfer incremental.
    rsync_args = [
        "rsync",
        "-rlvz",  # recursive, links, verbose, compress (no times/perms/owner/group)
        "--checksum",
        "--progress",
        "--omit-dir-times",
        "--filter=:- .gitignore",
        "--exclude=.git",
        "--exclude=.venv",
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=wandb",
        "--exclude=.DS_Store",
        "--exclude=._*",
        "--exclude=.claude",  # local agent config; has permission issues on NFS
        "--exclude=logs",  # local debug logs; TPU-side copies often have stale uid/gid
        "-e",
        ssh_cmd,
        f"{local_dir}/",
        f":{remote_dir}",
    ]
    if dry_run:
        rsync_args.insert(1, "-n")

    logger.info("Syncing code from %s to %s:%s", local_dir, tpu_name, remote_dir)
    subprocess.run(rsync_args, check=True)
    logger.info("Code sync complete")


def sync_extra_dir(local_dir: str | Path, tpu_name: str, config: PodConfig, layout: RemoteLayout) -> str:
    """Sync another local checkout next to the working directory, under its own name.

    For a job that imports a second repository, such as a library installed in editable
    mode by ``--install-command`` or ``--setup-command``. It takes the same path as the main
    code, so it lands on one worker with a shared filer and on every worker without one.
    Returns the remote directory.
    """
    local_dir = Path(local_dir).expanduser()
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Extra sync directory does not exist: {local_dir}")
    remote_dir = layout.sibling_dir(local_dir.name)
    sync_code(local_dir, tpu_name, config, layout, remote_dir = remote_dir)
    return remote_dir


def run_setup_command(tpu_name: str, config: PodConfig, layout: RemoteLayout, command: str) -> None:
    """Run an operator-supplied command in the working directory with the venv active.

    Runs on every launch, after code sync and the environment, so whatever it does (an
    editable install of a synced extra directory, a cache warm-up) is redone on a fresh pod.
    Once on a shared filer, on every worker without one.
    """
    logger.info("Running setup command on %s (worker=%s): %s", tpu_name, layout.shared_workers, command)
    ssh_command(
        tpu_name,
        config.zone,
        (
            f"source {layout.venv}/bin/activate && "
            f'export PATH="{layout.uv_root}/bin:$PATH" && '
            f'export UV_PROJECT_ENVIRONMENT="{layout.venv}" && '
            f'export VIRTUAL_ENV="{layout.venv}" && '
            f"cd {layout.working_dir} && "
            f"{command}"
        ),
        project = config.project,
        worker = layout.shared_workers,
    )


def uv_environment_ready(tpu_name: str, config: PodConfig, layout: RemoteLayout) -> bool:
    """Whether the uv binary and the project venv are both already in place."""
    result = ssh_command(
        tpu_name,
        config.zone,
        f"test -x {layout.uv_root}/bin/uv && test -f {layout.venv}/bin/activate",
        project=config.project,
        worker=layout.shared_workers,
        check=False,
        timeout=180,
    )
    return result.returncode == 0


# Builds the project environment from the synced checkout. Overridable per launch with
# --install-command, for a project that needs extras, groups or a second install step.
DEFAULT_INSTALL_COMMAND = "uv sync"


def ensure_uv_environment(
    tpu_name: str,
    config: PodConfig,
    layout: RemoteLayout,
    *,
    force: bool = False,
    install_command: str = DEFAULT_INSTALL_COMMAND,
) -> None:
    """Provision the uv environment if it is not already there.

    A shared filesystem is not the same as a *provisioned* one: a filer that has never been
    used by this project has no uv and no venv, and assuming otherwise made an NFS pod fail
    at the first command that needed either. Presence is therefore what decides whether to
    build, and the build itself is the same work in both cases — only its location differs.
    """
    if not force and uv_environment_ready(tpu_name, config, layout):
        logger.info("uv environment already present on %s", tpu_name)
        return
    install_uv(tpu_name, config, layout)
    install_deps(tpu_name, config, layout, install_command = install_command)


def install_uv(tpu_name: str, config: PodConfig, layout: RemoteLayout) -> None:
    """Install uv where this pod's environment lives."""
    logger.info("Installing uv at %s on TPU %s (worker=%s)", layout.uv_root, tpu_name, layout.shared_workers)
    ssh_command(
        tpu_name,
        config.zone,
        (
            f"mkdir -p {layout.uv_root}/bin {layout.uv_root}/cache && "
            f"test -x {layout.uv_root}/bin/uv || curl -LsSf https://astral.sh/uv/install.sh | "
            f"UV_INSTALL_DIR={layout.uv_root}/bin sh"
        ),
        project=config.project,
        worker=layout.shared_workers,
    )


def install_deps(
    tpu_name: str, config: PodConfig, layout: RemoteLayout, *, install_command: str = DEFAULT_INSTALL_COMMAND
) -> None:
    """Install Python dependencies on TPU by running ``install_command`` in the working dir.

    It runs with uv on PATH and the layout's venv as the project environment, so a plain
    ``uv sync`` builds exactly the environment the job will activate.

    ``umask 000`` because on a shared-NFS pod the uv cache outlives the pod that created it,
    and uids are not stable across pods -- the same user is a different uid on every worker
    of every pod. Under the default umask 002 uv creates its cache directories 775 owned by
    whichever uid happened to populate them first, and the next pod's uid then cannot write
    them: ``failed to open file .../cache/sdists-v9/.git: Permission denied``. World-writable
    is what makes the cache genuinely shared rather than owned by its first writer.
    """
    logger.info("Installing dependencies on TPU %s", tpu_name)
    ssh_command(
        tpu_name,
        config.zone,
        (
            "umask 000 && "
            f'export PATH="{layout.uv_root}/bin:$PATH" && '
            f'export UV_CACHE_DIR="{layout.uv_root}/cache" && '
            f'export UV_PROJECT_ENVIRONMENT="{layout.venv}" && '
            # uv pip install ignores UV_PROJECT_ENVIRONMENT unless VIRTUAL_ENV is set too.
            f'export VIRTUAL_ENV="{layout.venv}" && '
            f"cd {layout.working_dir} && "
            f"GIT_LFS_SKIP_SMUDGE=1 {install_command}"
        ),
        project=config.project,
        worker=layout.shared_workers,
    )
    logger.info("Dependency installation complete")


def stage_file(tpu_name: str, config: PodConfig, source_uri: str, destination: str) -> None:
    """Copy one GCS object into every worker's own filesystem, unless it is already there.

    Each worker needs its own copy of a large read-only asset, such as model weights, when
    the job reads it from a local path. A real file the worker owns is also the only reliable
    form: symlinks out to shared storage break callers that resolve paths, and a shared cache
    root fails to chmod when uid mappings differ per worker.

    Idempotent — it skips when the file is already present — so it runs on every launch
    rather than only when the pod looks unprepared. Gating it behind a setup check meant a
    reused pod never had the file staged at all.
    """
    logger.info("Staging %s to %s on every worker of %s", source_uri, destination, tpu_name)
    ssh_command(
        tpu_name,
        config.zone,
        f'mkdir -p "$(dirname {destination})" && test -s {destination} || gcloud storage cp {source_uri} {destination}',
        project = config.project,
        worker = "all",
    )


def prefill_dir_script(source_uri: str, target_dir: str) -> str:
    """Shell that replaces ``target_dir`` with the single directory packed in ``source_uri``.

    The old directory is removed rather than merged into: whatever an earlier attempt left
    can hold files the tarball does not, and a difference between hosts is exactly what a
    prefill exists to prevent. ``target_dir`` is double-quoted so a localized ``$HOME/...``
    path still expands.
    """
    return (
        "set -e; tmp=$(mktemp -d); "
        f"gcloud storage cp -q {source_uri} $tmp/prefill.tgz; "
        "top=$(tar tzf $tmp/prefill.tgz | head -1 | cut -d/ -f1); "
        "tar xzf $tmp/prefill.tgz -C $tmp; "
        f'rm -rf "{target_dir}"; mkdir -p "$(dirname "{target_dir}")"; '
        f'mv "$tmp/$top" "{target_dir}"; rm -rf $tmp; '
        f'echo "PREFILLED $(hostname) $(ls -A "{target_dir}" | wc -l)"'
    )


def prefill_dir(tpu_name: str, config: PodConfig, layout: RemoteLayout, source_uri: str, target_dir: str) -> None:
    """Give every worker the same complete copy of a directory before the job starts.

    A directory on the shared filer is filled once, from worker 0; any other path is
    per-worker and is filled on every worker.
    """
    workers = "0" if layout.is_on_shared_filer(target_dir) else "all"
    logger.info("Pre-filling %s from %s on worker(s) %s of %s", target_dir, source_uri, workers, tpu_name)
    ssh_command(
        tpu_name,
        config.zone,
        prefill_dir_script(source_uri, target_dir),
        project = config.project,
        worker = workers,
    )


def sync_wandb_credentials(tpu_name: str, config: PodConfig, local_netrc_path: str = "~/.netrc") -> None:
    """Copy the local ~/.netrc, which holds the wandb API key, to every worker.

    All workers rather than one: any of them might be the primary JAX process that
    initializes wandb.
    """
    netrc_path = Path(local_netrc_path).expanduser()
    if not netrc_path.exists():
        logger.warning("No ~/.netrc found, skipping wandb credentials sync")
        return

    netrc_content = netrc_path.read_text()
    if "api.wandb.ai" not in netrc_content:
        logger.warning("No wandb credentials in ~/.netrc, skipping sync")
        return

    logger.info("Syncing wandb credentials to TPU %s (all workers)", tpu_name)
    escaped_content = netrc_content.replace("'", "'\\''")
    ssh_command(
        tpu_name,
        config.zone,
        f"echo '{escaped_content}' > ~/.netrc && chmod 600 ~/.netrc",
        project=config.project,
        worker="all",
    )
    logger.info("Wandb credentials synced to all workers")
