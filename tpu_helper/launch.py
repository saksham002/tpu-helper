"""What a launch IS, and what it becomes once a pod is known.

The command used to be an opaque string that several separate regexes took apart and a
final unanchored ``str.replace`` put back together. Here it is parsed exactly once into a
:class:`CommandPlan` — a list of located substrings, each tagged with what it means — and
every rewrite is a splice at a known offset. A URI that happens to be a string prefix of
another can no longer corrupt it, and the same parse answers every downstream question.

:class:`LaunchConfig` is what the operator asked for. :class:`ResolvedLaunch` is what that
becomes once a pod exists, and is where the four placement guarantees are enforced:

1. **reads stay on the pod's continent.** A read already on this continent is left alone —
   inter-region reads within a continent are cheap next to duplicating a dataset. A read
   on the other continent is redirected to its same-continent replica, and if there is no
   replica the launch fails rather than quietly paying inter-continent egress for the
   whole run.
2. **writes stay in the pod's own region**, in that region's bucket, created if absent.
3. **the carry** is the one sanctioned copy: the newest committed checkpoint under
   ``--carry-checkpoints-from`` (or the previous attempt's root) is copied into wherever
   this launch actually writes, and crossing continents to do it requires an explicit flag.
4. **NFS paths become local paths** when the pod has no filer, so a command written for a
   shared-filesystem pod means the same thing on a local-disk one.

The run id is derived here too, from the command with its bucket names masked — so the
same run keeps its identity across a re-race into another region, which is what makes the
certificate in :mod:`tpu_helper.certificate` a usable resumption key.
"""

from collections.abc import Iterable, Mapping
import dataclasses
import enum
import functools
import hashlib
import logging
from pathlib import Path
import re
from typing import Protocol

from tpu_helper import buckets
from tpu_helper.code_sync import DEFAULT_INSTALL_COMMAND
from tpu_helper.config import DEFAULT_PROJECT
from tpu_helper.config import DEFAULT_TPU_USER
from tpu_helper.config import PodConfig
from tpu_helper.config import RemoteLayout

logger = logging.getLogger(__name__)

# Flags whose value is a destination the run writes to, unless --write-flags names others.
# Identified by name rather than by whether the path exists: a checkpoint directory shared
# across runs usually does exist, and testing existence would misread a write as a read.
#
# --done-marker is deliberately not a write. It is a handshake between the launcher and the
# job and both sides have to name the same object regardless of which region the pod landed
# in; it is one empty object, so leaving it un-localized costs nothing.
DEFAULT_WRITE_FLAGS = ("--checkpoint-dir", "--output-dir")

# A flag name containing "data" or "store" and ending in "dir" (--data-dir,
# --data.dataset-dir, --feature-store-dir) names a shared read location, which resolves to
# the continent's hub bucket rather than the pod's own region. Checkpoint and output
# directories are per-run writes and do not match.
DEFAULT_SHARED_READ_FLAG_PATTERN = r"[\w.-]*(?:data|store)[\w.-]*dir"

_GS_URI = re.compile(r"gs://[A-Za-z0-9._\-]+(?:/[^\s'\"]*)?")
_GS_BUCKET = re.compile(r"gs://[A-Za-z0-9._\-]+")
# Any flag whose value is an absolute POSIX path. Narrowed to NFS paths at classification
# time; matching broadly here keeps the pattern from having to know every flag name.
_PATH_FLAG = re.compile(r"--([\w.-]+)[=\s]+(/[^\s'\"]+)")
_FLAG_VALUE = r"{flag}[=\s]+(\S+)"


class UriRole(enum.Enum):
    """What a GCS URI in a command is for, which decides where it may be moved."""

    WRITE = "write"
    """An output the run creates itself; redirected to the pod's region, never copied."""

    SHARED_READ = "shared_read"
    """A dataset or store; resolves to the continent's hub bucket."""

    READ = "read"
    """Any other input; must resolve to something on the pod's continent."""


@dataclasses.dataclass(frozen=True)
class Span:
    """A located substring of the command, so a rewrite is a splice, not a search."""

    start: int
    end: int
    text: str


@dataclasses.dataclass(frozen=True)
class UriRef:
    span: Span
    role: UriRole


@dataclasses.dataclass(frozen=True)
class PathRef:
    """An absolute filesystem path in the command, and the flag that carried it."""

    span: Span
    flag: str


def flag_values(command: str, flag: str) -> list[str]:
    """Every value ``flag`` is given in ``command``, in order, as ``--flag v`` or ``--flag=v``."""
    return re.findall(_FLAG_VALUE.format(flag = re.escape(flag)), command)


@dataclasses.dataclass(frozen=True)
class CommandPlan:
    """A command taken apart once, with every interesting substring located."""

    command: str
    entrypoint: str | None
    uris: tuple[UriRef, ...]
    paths: tuple[PathRef, ...]

    @classmethod
    def parse(
        cls,
        command: str,
        *,
        write_flags: Iterable[str] = DEFAULT_WRITE_FLAGS,
        shared_read_flag_pattern: str = DEFAULT_SHARED_READ_FLAG_PATTERN,
    ) -> "CommandPlan":
        tokens = command.split()
        entrypoint = next((token for token in tokens if token.endswith(".py")), None)

        write_values = {value for flag in write_flags for value in flag_values(command, flag)}
        shared_flag = re.compile(rf"--({shared_read_flag_pattern})[=\s]+(gs://[^\s'\"]+)")
        shared_values = {match.group(2).rstrip("/") for match in shared_flag.finditer(command)}

        uris: list[UriRef] = []
        for match in _GS_URI.finditer(command):
            text = match.group(0)
            trimmed = text.rstrip("/")
            if trimmed in write_values or text in write_values:
                role = UriRole.WRITE
            elif trimmed in shared_values:
                role = UriRole.SHARED_READ
            else:
                role = UriRole.READ
            uris.append(UriRef(span = Span(match.start(), match.end(), text), role = role))

        paths = tuple(
            PathRef(span = Span(match.start(2), match.end(2), match.group(2)), flag = match.group(1))
            for match in _PATH_FLAG.finditer(command)
        )
        return cls(command = command, entrypoint = entrypoint, uris = tuple(uris), paths = paths)

    def rewrite(self, replacements: Mapping[Span, str]) -> str:
        """Apply located replacements, right to left so earlier offsets stay valid."""
        rewritten = self.command
        for span in sorted(replacements, key = lambda s: s.start, reverse = True):
            rewritten = rewritten[: span.start] + replacements[span] + rewritten[span.end :]
        return rewritten

    def run_id(self, *, user: str, run_name: str = "") -> str:
        """A stable identity for this run, independent of where it is running.

        Bucket names are masked: a re-raced run is localized into a different region's
        bucket, and an id that moved with it would stop matching the certificate left by its
        own earlier attempt — which is the one thing the id exists to make possible. Every
        other part of the command counts, so two launches that differ in any argument are
        two runs. ``run_name`` replaces the command as the identity, for a relaunch that
        edits its arguments (adding a resume flag, say) but is still the same run.
        """
        identity = run_name or " ".join(_GS_BUCKET.sub("gs://", self.command).split())
        digest = hashlib.sha256(f"{user}|{identity}".encode()).hexdigest()[:8]
        label = run_name or Path(self.entrypoint or "run").stem
        return f"{_slug(label)}-{digest}"


def _slug(text: str, limit: int = 40) -> str:
    """A shell-safe, readable stem for a run id."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-._")
    return (cleaned[:limit].rstrip("-._") or "run").lower()


def _split_spec(spec: str, *, option: str, example: str) -> tuple[str, str]:
    """Split a ``SOURCE=TARGET`` option value, at the last '=' since a GCS path may hold one."""
    source, separator, target = spec.rpartition("=")
    if not separator or not source or not target:
        raise ValueError(f"{option} expects SOURCE=TARGET, e.g. {example!r}; got {spec!r}")
    return source, target


@dataclasses.dataclass
class LaunchConfig:
    """Everything the operator asked for, before a pod exists."""

    command: str
    """Command to run on the TPU."""

    tpu_type: str | None = None
    """TPU type (e.g. 'v6e-8', 'v5e-128'), or a comma-separated list of them for a spot
    launch ('v5e-64,v6e-32'), which races all of them and keeps whichever lands first. With
    none given the race spans every shape in ``DEFAULT_SPOT_TPU_TYPES``. A reserved launch
    requires exactly one, since a reserved pod is looked up by shape rather than created."""

    tpu_name: str | None = None
    """Specific TPU name to use. If not specified, finds or creates one."""

    user: str = DEFAULT_TPU_USER
    """Key in TPU_USERS; determines resource names and the regional write bucket."""

    project: str = DEFAULT_PROJECT
    """GCP project searched for pods, quota and Filestore instances."""

    spot: bool = False
    """Race every zone with live spot quota instead of reusing a reserved pod."""

    region: str | None = None
    """Restrict a launch to one region or a comma-separated list, e.g.
    'europe-west4,us-central2'. Reuse, the capacity race and preempted-resource cleanup all
    stay inside it, so the pod lands next to the job's data instead of winning a distant
    zone and reading across regions for the whole run."""

    zone: str | None = None
    """Restrict to specific zones, comma-separated, e.g. 'europe-west4-a,europe-west4-b'.
    Finer than --region; use when only certain zones have what the run needs."""

    continent: str | None = None
    """Restrict to 'us' and/or 'eu'. Coarser than --region and often the restriction that
    actually matters, since it is what decides whether a pod reads its data across an
    ocean."""

    only_my_pods: bool = False
    """Never reuse or reclaim a pod that does not carry this user's name. The idle probe is
    a heuristic, and a wrong answer on a colleague's pod starts a job on top of theirs."""

    run_name: str = ""
    """Name this run explicitly. By default its identity is the command with bucket names
    masked, so a relaunch that changes any argument is a different run; set this to keep
    one identity across such edits, so a relaunch re-attaches to its own in-flight job."""

    done_marker: str | None = None
    """Empty GCS object the remote command creates on success. Its presence is how a fresh
    launcher learns the work already finished; it is deleted once detected, so the handshake
    is one-shot and cannot go stale. Never localized — both sides must name one object."""

    write_flags: tuple[str, ...] = DEFAULT_WRITE_FLAGS
    """Command flags whose GCS value is an output the run creates. Redirected to the pod's
    own regional bucket and never copied; every other GCS URI is treated as a read."""

    shared_read_flag_pattern: str = DEFAULT_SHARED_READ_FLAG_PATTERN
    """Regex over flag names (without the leading '--') whose GCS value is a shared read,
    such as a dataset, resolved to the continent hub bucket (TPU_HELPER_HUB_REGIONS)."""

    checkpoint_root: str | None = None
    """GCS directory holding this run's committed checkpoints (<root>/<step>/commit_success.txt),
    written against the bucket the command names. Localized like a write. Required by
    --carry-checkpoints-from, and what a preemption retry that lands in another region
    carries its progress from."""

    carry_checkpoints_from: str | None = None
    """Checkpoint root to seed this run from on its FIRST launch, e.g. a previous run's
    region bucket. The newest committed checkpoint under it is copied into wherever this
    launch actually writes. Across preemption retries the carry happens automatically."""

    allow_cross_continent_checkpoint_transfer: bool = False
    """Permit the checkpoint carry to copy across continents (US <-> EU), billed at
    $0.05/GiB. Off by default so a race that wins a far zone cannot silently move a large
    checkpoint; one with optimizer state can be tens of GiB."""

    carry_subdirs: tuple[str, ...] = ()
    """Subdirectories of the checkpoint root that hold checkpoints of their own (a second
    stage writing to <root>/<name>, say), each carried separately from the root's."""

    carry_root_files: tuple[str, ...] = ()
    """Files directly under the checkpoint root that a resume reads back, such as an
    experiment tracker's run id. Carried with the checkpoint unless the destination has one."""

    stage_files: tuple[str, ...] = ()
    """``SOURCE=~/dest/path`` pairs copied to every worker before the job, skipped where the
    file already exists. SOURCE is a gs:// URI, or a bucket-relative path resolved against
    the pod's continent hub bucket (or its regional bucket when no hub is configured), so a
    pod reads its own continent's copy. Use for large read-only assets such as weights."""

    prefill_dirs: tuple[str, ...] = ()
    """``SOURCE.tgz=TARGET`` pairs. After setup and before the job, TARGET is replaced on
    every worker with the single directory packed in the tarball (fresh, not merged). SOURCE
    resolves like --stage-files. TARGET is a path, or the name of a command flag ('--cache-dir')
    whose value is the path. A TARGET on the shared filer is filled once from worker 0. Use
    when every host must start from identical contents that a job would otherwise build per
    host from its own shard."""

    post_launch_hook: str = ""
    """Command run locally right after the job starts, and again after every preemption
    retry. Backgrounded so monitoring is never blocked. Receives the pod's identity through
    TPU_NAME, TPU_ZONE, TPU_PROJECT, TPU_WORKER_COUNT and TPU_COMMAND."""

    mesh_flag: str = "--fsdp-devices"
    """Flag set to the host count on a v6e pod unless the command already pins it, because a
    v6e mesh cannot take an FSDP axis written for another shape. Empty disables it."""

    nfs_user: str = ""
    """Directory name on the NFS mount. Defaults to the launching user's nfs_directory."""

    working_dir: str = ""
    """Working directory on the TPU. Defaults to <nfs mount>/<nfs_user>/<repo name> when the
    pod has NFS, and ~/<repo name> when it does not."""

    sync_code: bool = True
    """Whether to sync code before running."""

    local_code_dir: str = dataclasses.field(default_factory = lambda: str(Path.cwd()))
    """Local code directory to sync from. Defaults to the directory the launcher runs in."""

    extra_sync_dirs: tuple[str, ...] = ()
    """Other local checkouts the job needs, each synced beside the working directory under
    its own name (<base>/<dir name>) on every launch."""

    install_deps: bool = False
    """Whether to force the install command on the TPU even when the environment exists."""

    install_command: str = DEFAULT_INSTALL_COMMAND
    """Command that builds the project environment, run in the working directory with uv on
    PATH and the pod's venv as the project environment, when that venv is absent."""

    setup_command: str = ""
    """Command run on every launch after code sync and the environment, in the working
    directory with the venv active; e.g. an editable install of an --extra-sync-dirs entry."""

    host_packages: tuple[str, ...] = ()
    """apt packages installed on every worker when a pod is first set up."""

    nfs_writable_subdirs: tuple[str, ...] = ()
    """Directories under the user's NFS root that jobs create into, made to exist and be
    world-writable on every worker during setup (uids differ per worker and per pod)."""

    retry_on_preemption: bool = False
    """Whether to re-acquire capacity and replay the command if the TPU is preempted."""

    max_retries: int | None = None
    """Maximum number of retries. None means unlimited; 0 means none."""

    slack_webhook_url: str | None = None
    """Slack webhook URL for notifications."""

    poll_interval: int = 30
    """Seconds between job status checks."""

    progress_pattern: str = ""
    r"""Regex matched against the tail of the job's log to extract how far along it is.

    Empty disables progress reporting. The launcher deliberately has no built-in notion of
    what progress means — it knows only "a regex yielding numbers", so the same mechanism
    serves a trainer, an eval sweep or a data job without any of them being named here.

    One capture group is read as a percentage; two are read as (current, total). A tqdm bar
    is matched by ``--progress-pattern '(\d+)%\|'``, and an explicit step counter by
    something like ``'step (\d+)/(\d+)'``."""

    progress_every: int = 20
    """Percent between progress notifications. Milestones only ever move forward, so a
    resumed or re-raced run that starts partway through reports the milestone it lands on
    once, rather than replaying the ones below it."""

    max_race_zones: int | None = None
    """Cap on how many zones one race may open queued resources in at once. None races
    every US/EU zone whose quota fits the shape, ordered known-good first. Each candidate
    holds quota in a shared project until a winner is picked, so cap it when colleagues are
    competing for the same shape."""

    skip_spot_quota_lookup: bool = False
    """Race exactly the zones given by --zone instead of asking the Cloud Quotas API which
    zones have spot quota. Lets a launcher run under an identity that cannot call that API,
    such as a VM service account. Requires --zone."""

    accelerator_busy_check: bool = False
    """Judge the pod named by --tpu-name busy by processes holding its TPU device files,
    not by any python process. For a reserved pod that hosts long-lived python services
    which never use the accelerator: without this it reads as busy forever. The run
    certificate still guards against a second launcher. Requires --tpu-name."""

    race_timeout: int = 21600
    """Seconds a spot race may ride the queue. Stockouts last hours, so this is large:
    timing out deletes every candidate, losing queue position."""

    verbose: bool = False
    """Show all gcloud commands being executed."""

    local_tmux: bool = True
    """Create a local tmux session with one window per worker for viewing outputs."""

    endpoint_file: str | None = None
    """Path to write the allocated pod's name and zone to, as JSON, once it is resolved. A
    spot race picks both at runtime, so a client that has to reach the job has no other way
    to learn where it landed. Rewritten on every preemption retry."""

    def __post_init__(self) -> None:
        """Reject a malformed launch before any capacity is acquired for it."""
        for spec in self.stage_files:
            _split_spec(spec, option = "--stage-files", example = "weights/model.npz=~/.cache/model.npz")
        for spec in self.prefill_dirs:
            _, target = _split_spec(spec, option = "--prefill-dirs", example = "caches/eval.tgz=--cache-dir")
            if target.startswith("--") and not flag_values(self.command, target):
                raise ValueError(f"--prefill-dirs targets {target}, but the command has no {target} to fill")
        if self.checkpoint_root is not None and not self.checkpoint_root.startswith("gs://"):
            raise ValueError(f"--checkpoint-root must be a gs:// URI, got {self.checkpoint_root!r}")
        if self.checkpoint_root is None and (
            self.carry_checkpoints_from or self.carry_subdirs or self.carry_root_files
        ):
            raise ValueError(
                "--carry-checkpoints-from, --carry-subdirs and --carry-root-files need --checkpoint-root "
                "to say where this run's checkpoints live"
            )

    @functools.cached_property
    def plan(self) -> CommandPlan:
        return CommandPlan.parse(
            self.command, write_flags = self.write_flags, shared_read_flag_pattern = self.shared_read_flag_pattern
        )

    @functools.cached_property
    def run_id(self) -> str:
        """This run's certificate contents; see :mod:`tpu_helper.certificate`."""
        return self.plan.run_id(user = self.user, run_name = self.run_name)

    def tpu_name_for_attempt(self, retry_count: int) -> str | None:
        """The pod this attempt should target by name, if any.

        A named *spot* pod may have been preempted, so a retry must not go back to it. A
        named reserved pod cannot be: it is still there, and it is the only pod the launch
        was ever allowed to use. Dropping the name for it sent the retry down the reuse
        path, which matched on the bare family prefix and claimed a colleague's pod for a
        launch pinned to one specific pod.
        """
        if retry_count == 0 or not self.spot:
            return self.tpu_name
        return None

    def resolve(self, pod: PodConfig) -> "ResolvedLaunch":
        """Bind this launch to a pod, enforcing the four placement guarantees."""
        return ResolvedLaunch.build(self, pod)


@dataclasses.dataclass(frozen=True)
class ResolvedLaunch:
    """A launch bound to one pod: concrete command, concrete paths, concrete carry."""

    config: LaunchConfig
    pod: PodConfig
    layout: RemoteLayout
    command: str
    rewrites: Mapping[str, str]
    checkpoint_root: str | None
    staged_files: tuple[tuple[str, str], ...]
    """(source URI, per-worker destination) for every --stage-files entry."""
    prefills: tuple[tuple[str, str], ...]
    """(source tarball URI, target directory) for every --prefill-dirs entry."""

    @classmethod
    def build(cls, config: LaunchConfig, pod: PodConfig) -> "ResolvedLaunch":
        layout = pod.layout(
            config.nfs_user or None, repo_name = Path(config.local_code_dir).name, working_dir = config.working_dir
        )
        plan = config.plan
        replacements: dict[Span, str] = {}
        rewrites: dict[str, str] = {}

        destination = buckets.ensure_regional_bucket(
            pod.region, resource_owner = pod.user.resource_owner, bucket = pod.gcs_bucket
        )
        hub = _hub_bucket(pod)

        for ref in plan.uris:
            target = _placement_for(ref, pod = pod, destination = destination, hub = hub)
            if target is not None and target != ref.span.text:
                replacements[ref.span] = target
                rewrites[ref.span.text] = target

        for ref in plan.paths:
            localized = layout.localize_path(ref.span.text)
            if localized != ref.span.text:
                replacements[ref.span] = localized
                rewrites[ref.span.text] = localized
                logger.info("Localizing %s for a pod without NFS: %s -> %s", ref.flag, ref.span.text, localized)

        command = plan.rewrite(replacements)
        command = _adjust_mesh_flags(command, pod, config.mesh_flag)
        if rewrites:
            logger.info("Localized %d path(s) for %s: %s", len(rewrites), pod.zone, rewrites)

        checkpoint_root = None
        if config.checkpoint_root is not None:
            _, path = buckets.split_uri(config.checkpoint_root)
            checkpoint_root = f"gs://{destination}/{path}".rstrip("/")

        staged_files = tuple(
            (_resolve_source(source, pod), destination_path)
            for source, destination_path in (
                _split_spec(spec, option = "--stage-files", example = "") for spec in config.stage_files
            )
        )
        prefills = tuple(
            (_resolve_source(source, pod), _prefill_target(target, command, layout))
            for source, target in (
                _split_spec(spec, option = "--prefill-dirs", example = "") for spec in config.prefill_dirs
            )
        )
        return cls(
            config = config,
            pod = pod,
            layout = layout,
            command = command,
            rewrites = rewrites,
            checkpoint_root = checkpoint_root,
            staged_files = staged_files,
            prefills = prefills,
        )

    def carry_from(self, source_root: str | None) -> None:
        """Copy the newest committed checkpoint of a previous attempt into this one.

        A re-raced pod can land in a different region, where the localized writes point at
        that region's bucket — an empty one. Without this the run silently restarts from
        step 0 while its progress sits elsewhere. A subdirectory holding checkpoints of its
        own is one level down, which the root's carry never reaches, so each is carried
        separately.
        """
        if not source_root or not self.checkpoint_root:
            return
        allow = self.config.allow_cross_continent_checkpoint_transfer
        buckets.carry_checkpoints(
            source_root,
            self.checkpoint_root,
            allow_cross_continent = allow,
            root_files = self.config.carry_root_files,
        )
        for subdir in self.config.carry_subdirs:
            buckets.carry_checkpoints(
                f"{source_root.rstrip('/')}/{subdir}",
                f"{self.checkpoint_root}/{subdir}",
                allow_cross_continent = allow,
            )


def _prefill_target(target: str, command: str, layout: RemoteLayout) -> str:
    """The directory a prefill replaces, without a trailing slash.

    A flag name is read from the *localized* command, so a filer path the command names is
    already re-rooted for a pod with no filer; a literal path is localized the same way.
    When the flag appears more than once the last value is the one a CLI keeps.

    Raises:
        ValueError: if the command does not pass the named flag.
    """
    if target.startswith("--"):
        values = flag_values(command, target)
        if not values:
            raise ValueError(f"--prefill-dirs targets {target}, but the command has no {target} to fill")
        return values[-1].rstrip("/")
    return layout.localize_path(target).rstrip("/")


def _resolve_source(source: str, pod: PodConfig) -> str:
    """A gs:// URI as given, or a bucket-relative path in this pod's own continent."""
    if source.startswith("gs://"):
        return source
    bucket = _hub_bucket(pod) or pod.gcs_bucket
    return f"gs://{bucket}/{source.lstrip('/')}"


def _hub_bucket(pod: PodConfig) -> str | None:
    """The continent-wide bucket a shared read should resolve to, or None if unmapped."""
    hub_region = buckets.hub_regions_by_continent().get(buckets.continent_of(pod.region))
    if hub_region is None:
        return None
    return pod.user.gcs_buckets_by_region.get(hub_region) or buckets.canonical_bucket_for_region(
        hub_region, resource_owner = pod.user.resource_owner
    )


def _placement_for(ref: UriRef, *, pod: PodConfig, destination: str, hub: str | None) -> str | None:
    """Where one URI belongs for this pod, or None to leave it alone.

    Raises:
        ValueError: if a read is on another continent and has no same-continent replica.
    """
    source_bucket, path = buckets.split_uri(ref.span.text)
    wanted_bucket = hub if (ref.role is UriRole.SHARED_READ and hub is not None) else destination
    if source_bucket == wanted_bucket:
        return None
    target = f"gs://{wanted_bucket}/{path}" if path else f"gs://{wanted_bucket}"

    if ref.role is UriRole.WRITE:
        # The run creates this content itself, so there is nothing to copy: point it at the
        # pod's own region and let it be written there.
        return target

    source_region = buckets.bucket_region(source_bucket)
    if source_region is None:
        raise ValueError(f"Read source gs://{source_bucket} does not exist")
    if buckets.continent_of(source_region) == buckets.continent_of(pod.region):
        # Inter-region reads within a continent are cheap next to duplicating a dataset.
        logger.info("Leaving %s alone: same continent as %s", ref.span.text, pod.region)
        return None
    if not buckets.uri_exists(target):
        raise ValueError(
            f"{ref.span.text} is in {source_region}, the pod is in {pod.region}, and there is no "
            f"same-continent replica at {target}. Replicate it first: a launch will not copy a "
            "read across continents for you."
        )
    return target


def _adjust_mesh_flags(command: str, pod: PodConfig, mesh_flag: str) -> str:
    """Make the FSDP axis expressible on the pod that was actually allocated.

    A pod's physical mesh is [4, hosts, 1] — four chips per host. An FSDP axis is only
    assignable if it is a product of a subset of those axis sizes, so a config written for
    a 16-host v5e-64 asks for 16 and fails on a v6e-32, whose mesh is [4, 8, 1]:
    ``Failed to find assignment for logical_axis_index 1 of size 16``. The host count is
    always an axis, so it is the safe choice.

    Matches any namespaced spelling (``--fsdp-devices``, ``--model.fsdp-devices``): a
    command that already pins the axis must not have a second, top-level flag appended,
    which its CLI would reject outright.
    """
    if not mesh_flag or pod.family != "v6e" or mesh_flag.lstrip("-") in command:
        return command
    hosts = pod.worker_count
    logger.info("Setting %s=%d for %s (mesh [4, %d, 1])", mesh_flag, hosts, pod.tpu_type, hosts)
    return f"{command} {mesh_flag}={hosts}"


class ProgressSink(Protocol):
    """Anything that can be told a run reached a milestone."""

    def notify_progress(self, tpu_name: str, run_id: str, percent: int, detail: str = "") -> bool: ...


class ProgressReporter:
    """Turns a regex over the job's log into milestone notifications.

    Milestones are monotonic and held per launch rather than per attempt: a resume of a run
    that is already 80% through, or a preemption that re-races onto a fresh pod, must not
    replay every milestone below where it restarts. Only an increase is ever announced.
    """

    def __init__(self, config: "LaunchConfig", notifier: "ProgressSink", run_id: str):
        self.every = max(1, config.progress_every)
        self.pattern = re.compile(config.progress_pattern) if config.progress_pattern else None
        self.notifier = notifier
        self.run_id = run_id
        self.highest_milestone = 0

    @property
    def enabled(self) -> bool:
        return self.pattern is not None

    def percent_from(self, text: str) -> float | None:
        """The last match's progress as a percent, or None if the tail shows none.

        The *last* match, not the first: the tail of a log holds several updates and only
        the most recent one describes where the job is now.
        """
        matches = self.pattern.findall(text) if self.pattern else []
        if not matches:
            return None
        last = matches[-1]
        try:
            if isinstance(last, tuple):
                if len(last) < 2:
                    return float(last[0])
                current, total = float(last[0]), float(last[1])
                return 100.0 * current / total if total > 0 else None
            return float(last)
        except (TypeError, ValueError):
            return None

    def observe(self, text: str, tpu_name: str) -> None:
        percent = self.percent_from(text)
        if percent is None:
            return
        if percent >= 100.0 and self.highest_milestone == 0:
            # A job's startup prints progress bars of its own -- weight downloads, dataset
            # preparation -- and a finished one reads as 100%. Taking that as the run's
            # progress latches the reporter at its ceiling, after which the monotonic rule
            # silences every real milestone. A launch whose work was already complete would
            # have been short-circuited by the done marker before reaching a pod, so a first
            # reading of 100% is somebody else's bar rather than ours.
            logger.info("Ignoring a 100%% reading before any progress was seen; not this run's bar")
            return
        milestone = int(min(percent, 100.0) // self.every) * self.every
        if milestone <= self.highest_milestone or milestone <= 0:
            return
        self.highest_milestone = milestone
        logger.info("Run %s reached %d%%", self.run_id, milestone)
        self.notifier.notify_progress(tpu_name, self.run_id, milestone, f"{percent:.1f}% observed")


def command_with_done_marker(command: str, marker: str | None) -> str:
    """Append marker creation so only a successful command records completion.

    Written by one worker only. The command runs on every worker, and GCS rate-limits
    mutation of a *single* object, so N workers creating the same marker at the same
    instant means one succeeds and the rest get HTTP 429 — which fails their half of the
    chain and reports a finished run as a failure. The worker index comes from the
    hostname's ``-w-<index>`` suffix; TPU_WORKER_ID is not set in the ssh environment. A
    hostname without that suffix is a single host, which therefore writes it too.

    The marker tail is one brace group: ``&&`` binds only to the first command of a
    ``;``-separated list, so an ungrouped tail runs even when the command fails — a crash
    then reports itself finished. ``-n "$h"`` guards the single-host branch for the same
    reason: if the failed chain skipped the hostname assignment, both ``$w`` and ``$h`` are
    empty and ``[ "$w" = "$h" ]`` alone would match.
    """
    if not marker:
        return command
    return (
        f"{command} && "
        f"{{ h=$(hostname); w=${{h##*-w-}}; "
        f'if [ -n "$h" ] && {{ [ "$w" = 0 ] || [ "$w" = "$h" ]; }}; then '
        f"gcloud storage cp /dev/null {marker}; fi; }}"
    )


def iter_uris(plan: CommandPlan, role: UriRole) -> Iterable[str]:
    """Every URI in a plan playing one role, for logging and tests."""
    return (ref.span.text for ref in plan.uris if ref.role is role)
