"""TPU configuration: what a pod IS, and where a job puts things on it.

Almost nothing here is configuration. Zone, NFS, accelerator and runtime are facts about
a pod, so they are discovered (:mod:`tpu_helper.discovery`) rather than declared, and the
zones a spot pod may be raced in come from live quota (:mod:`tpu_helper.quota`).

Only two things must be declared, because they are inputs to *creating* a pod that does
not exist yet and so cannot be read off one:

- ``runtime_version`` per family — a pod built with the wrong runtime boots but cannot run
  the job, and fails much later looking unrelated;
- the accelerator string per family — v5e alone renames ``v5e-N`` to ``v5litepod-N``.

Three dataclasses, each with one lifetime:

- :class:`TPUUserConfig` — policy owned by a person: storage namespaces, home directory.
- :class:`PodConfig` — facts about one pod, holding its user by composition rather than
  copying the user's fields in. A function that needs a zone no longer receives a bucket
  registry.
- :class:`RemoteLayout` — every path a job touches on the pod, derived once from whether
  that pod has a shared filesystem. This is the single answer to "where does X live",
  which used to be re-derived independently in four modules.
"""

from collections.abc import Mapping
import dataclasses
import json
import os

from tpu_helper import discovery
from tpu_helper import quota
from tpu_helper.gcloud import DEFAULT_PROJECT

_SUPPORTED_TPU_FAMILIES = frozenset({"v4", "v5e", "v6e"})

# Deployment-specific, so read from the environment rather than baked in.
#   TPU_HELPER_PROJECT    GCP project holding the TPUs, quota and buckets (see gcloud)
#   TPU_HELPER_USER       key in TPU_USERS to resolve launches against
#   TPU_HELPER_USERS_FILE JSON file registering users
# DEFAULT_PROJECT is re-exported from gcloud rather than restated, so the two cannot drift.
DEFAULT_TPU_USER = os.environ.get("TPU_HELPER_USER", "")
__all__ = ["DEFAULT_PROJECT"]

# The one per-family fact that cannot be discovered, because it is an input to creating a
# pod that does not exist yet. A live pod reports its own runtime and that reading wins.
FAMILY_RUNTIME_VERSIONS: dict[str, str] = {
    "v4": "tpu-ubuntu2204-base",
    "v5e": "v2-alpha-tpuv5-lite",
    "v6e": "v2-alpha-tpuv6e",
}


@dataclasses.dataclass(frozen=True, kw_only=True)
class TPUUserConfig:
    """Storage and resource namespaces owned by one TPU user."""

    resource_owner: str
    nfs_directory: str
    remote_home: str
    gcs_buckets_by_region: Mapping[str, str]
    ssh_user: str | None = None

    @property
    def remote_login(self) -> str:
        """The login name the pod knows this user by, taken from their home directory."""
        return self.remote_home.rstrip("/").rsplit("/", 1)[-1]


# Populated by register_user / register_users_from_file. Deliberately empty: a user maps
# resource names, home directories and buckets onto one deployment, none of which this
# package can guess.
TPU_USERS: dict[str, TPUUserConfig] = {}


def register_user(
    key: str,
    *,
    resource_owner: str,
    remote_home: str,
    nfs_directory: str = "",
    gcs_buckets_by_region: Mapping[str, str] | None = None,
    ssh_user: str | None = None,
) -> None:
    """Register a TPU user.

    Regions absent from ``gcs_buckets_by_region`` resolve to ``<resource_owner>-<region
    abbreviation>`` and are created on demand, so only non-conforming names need listing.
    """
    TPU_USERS[key] = TPUUserConfig(
        resource_owner = resource_owner,
        nfs_directory = nfs_directory or resource_owner,
        remote_home = remote_home,
        gcs_buckets_by_region = dict(gcs_buckets_by_region or {}),
        ssh_user = ssh_user,
    )


def register_users_from_file(path: str | os.PathLike[str]) -> None:
    """Load users from a JSON object of ``{key: {resource_owner, remote_home, ...}}``."""
    with open(path) as handle:
        for key, spec in json.load(handle).items():
            register_user(key, **spec)


_users_file = os.environ.get("TPU_HELPER_USERS_FILE")
if _users_file:
    register_users_from_file(_users_file)


@dataclasses.dataclass(frozen=True, kw_only=True)
class RemoteLayout:
    """Every path a job uses on one pod, decided by whether that pod has a filer.

    A pod in a region with a Filestore shares one tree across workers; a pod without one
    keeps everything in each worker's own home. That single boolean used to be consulted
    separately by the launcher (working dir, sync fan-out), ``code_sync`` (uv root),
    ``setup`` (which steps run) and ``job`` (the preamble), each with its own default for
    the NFS user. It is answered once, here.
    """

    uses_nfs: bool
    nfs_mount_path: str | None
    nfs_user: str
    worker_count: int
    repo_name: str = "repo"
    """Directory the synced code lands in under :attr:`base`: the local checkout's name."""
    working_dir_override: str = ""
    """An explicit working directory, replacing ``<base>/<repo_name>``."""

    @property
    def base(self) -> str:
        """Root the job's own trees hang off."""
        if not self.uses_nfs:
            return "~"
        return f"{self.nfs_mount_path}/{self.nfs_user}" if self.nfs_user else str(self.nfs_mount_path)

    @property
    def working_dir(self) -> str:
        return self.working_dir_override or f"{self.base}/{self.repo_name}"

    def sibling_dir(self, name: str) -> str:
        """Where an extra synced directory lives: beside the working dir, under its own name."""
        return f"{self.base}/{name}"

    @property
    def uv_root(self) -> str:
        # "~" does not expand inside every context this is interpolated into, and the uv
        # root is referenced from shells that do not go through a login path.
        return f"{self.base}/uv" if self.uses_nfs else "$HOME/uv"

    @property
    def venv(self) -> str:
        return f"{self.uv_root}/venv"

    @property
    def shared_workers(self) -> str:
        """Worker spec for work that only needs doing once on a shared filesystem."""
        return "0" if self.uses_nfs else "all"

    @property
    def sync_workers(self) -> list[int] | None:
        """Workers rsync must run against; None means "worker 0 is enough"."""
        return None if self.uses_nfs else list(range(self.worker_count))

    # Per-worker local paths. Identical on both pod kinds: each is deliberately outside the
    # shared tree, because every worker needs its own copy or its own answer.
    log_file = "~/tpu_job_output.log"
    exit_code_file = "~/tpu_job_exit_code"
    certificate_file = "~/tpu_run_id"

    def is_on_shared_filer(self, path: str) -> bool:
        """Whether ``path`` is one tree every worker sees, rather than one copy per worker."""
        return self.uses_nfs and path.startswith(f"{self.nfs_mount_path}/")

    def localize_path(self, path: str) -> str:
        """Rewrite an NFS path for a pod that has no NFS, or return it unchanged.

        A command written for a filer pod carries absolute paths under the mount point —
        a cache directory, say. Landing that command on a local-disk pod would
        have it write into a directory that does not exist and cannot be created. The
        NFS-relative tail is preserved and re-rooted at the worker's own home, so the same
        command means the same thing on both pod kinds.
        """
        mount = discovery.DEFAULT_NFS_MOUNT_PATH.rstrip("/")
        if self.uses_nfs or not (path == mount or path.startswith(f"{mount}/")):
            return path
        tail = path[len(mount) :].lstrip("/")
        # Drop the leading <nfs_user> component: on a local-disk pod the home directory
        # already scopes the path to this user, so keeping it nests a redundant level.
        head, separator, rest = tail.partition("/")
        if separator and head == self.nfs_user:
            tail = rest
        # "$HOME", not "~": the rewritten path is handed to a program as `--flag=<path>`,
        # and a shell expands a tilde only at the start of a word (the rules after "=" vary
        # between shells and versions), whereas "$HOME" expands anywhere. It also survives
        # being matched by later tooling, which cannot know what "~" resolves to on the pod.
        return f"$HOME/{tail}" if tail else "$HOME"


@dataclasses.dataclass(frozen=True, kw_only=True)
class PodConfig:
    """One TPU pod: its shape, where it lives, what storage it has, and whose it is."""

    tpu_type: str
    family: str
    accelerator_type: str
    zone: str
    project: str
    is_spot: bool
    runtime_version: str
    nfs_server: str | None
    nfs_mount_path: str | None
    user_key: str
    user: TPUUserConfig

    @property
    def uses_nfs(self) -> bool:
        """Whether this pod has an NFS filesystem; False means local-disk mode."""
        return self.nfs_server is not None and self.nfs_mount_path is not None

    @property
    def region(self) -> str:
        return region_from_zone(self.zone)

    @property
    def gcs_bucket(self) -> str:
        """The bucket this pod's writes belong in, whether or not it exists yet."""
        return self.user.gcs_buckets_by_region.get(self.region) or canonical_bucket_for_region(
            self.region, resource_owner=self.user.resource_owner
        )

    @property
    def worker_count(self) -> int:
        return get_worker_count(self.tpu_type)

    def layout(self, nfs_user: str | None = None, *, repo_name: str = "repo", working_dir: str = "") -> RemoteLayout:
        """Where a job's files live on this pod."""
        return RemoteLayout(
            uses_nfs = self.uses_nfs,
            nfs_mount_path = self.nfs_mount_path,
            nfs_user = nfs_user or self.user.nfs_directory,
            worker_count = self.worker_count,
            repo_name = repo_name,
            working_dir_override = working_dir,
        )


def _parse_tpu_type(tpu_type: str) -> tuple[str, int]:
    """Parse the family and numeric shape component of a TPU type."""
    family, separator, size_text = tpu_type.partition("-")
    if family not in _SUPPORTED_TPU_FAMILIES or not separator or not size_text.isdigit():
        expected = ", ".join(f"{name}-*" for name in sorted(_SUPPORTED_TPU_FAMILIES))
        raise ValueError(f"Unknown TPU type: {tpu_type}. Expected one of {expected}")
    return family, int(size_text)


def runtime_version_for(family: str) -> str:
    try:
        return FAMILY_RUNTIME_VERSIONS[family]
    except KeyError:
        raise ValueError(f"Unknown TPU family {family!r}. Known: {sorted(FAMILY_RUNTIME_VERSIONS)}") from None


def accelerator_type_for(tpu_type: str) -> str:
    """Accelerator string for a shape. v5e is the only family that renames."""
    family, size = _parse_tpu_type(tpu_type)
    return f"v5litepod-{size}" if family == "v5e" else tpu_type


def region_from_zone(zone: str) -> str:
    """Return the GCP region containing ``zone``."""
    region, separator, zone_suffix = zone.rpartition("-")
    if not separator or not region or len(zone_suffix) != 1 or not zone_suffix.isalpha():
        raise ValueError(f"Invalid zone {zone!r}; expected '<region>-<zone-letter>'")
    return region


def region_abbreviation(region: str) -> str:
    """Abbreviate a region the way existing bucket names do.

    europe-west4 -> euw4, us-central2 -> usc2, us-east1 -> use1.
    """
    locality, separator, direction = region.partition("-")
    if not separator or not direction:
        raise ValueError(f"Invalid region {region!r}; expected '<locality>-<direction><number>'")
    continent = "eu" if locality.startswith("europe") else locality
    digits = "".join(character for character in direction if character.isdigit())
    return f"{continent}{direction[0]}{digits}"


def canonical_bucket_for_region(region: str, *, resource_owner: str) -> str:
    """Bucket a user's writes belong in for ``region``, whether or not it exists yet."""
    return f"{resource_owner}-{region_abbreviation(region)}"


def get_tpu_user(user: str) -> TPUUserConfig:
    """Return a registered TPU user configuration."""
    if not TPU_USERS:
        raise ValueError(
            "No TPU users registered. Call register_user(...), or point TPU_HELPER_USERS_FILE "
            "at a JSON file of {key: {resource_owner, remote_home, ...}}."
        )
    try:
        return TPU_USERS[user]
    except KeyError:
        raise ValueError(f"Unknown TPU user: {user!r}. Known users: {sorted(TPU_USERS)}") from None


def _build_config(
    *,
    tpu_type: str,
    zone: str,
    project: str,
    is_spot: bool,
    runtime_version: str,
    nfs_server: str | None,
    nfs_mount_path: str | None,
    user: str,
) -> PodConfig:
    family, _ = _parse_tpu_type(tpu_type)
    return PodConfig(
        tpu_type=tpu_type,
        family=family,
        accelerator_type=accelerator_type_for(tpu_type),
        zone=zone,
        project=project,
        is_spot=is_spot,
        runtime_version=runtime_version,
        nfs_server=nfs_server,
        nfs_mount_path=nfs_mount_path,
        user_key=user,
        user=get_tpu_user(user),
    )


def resolve_from_pod(
    tpu_name: str,
    *,
    user: str = DEFAULT_TPU_USER,
    project: str = DEFAULT_PROJECT,
    tpu_type: str | None = None,
    zone: str | None = None,
) -> PodConfig:
    """Resolve a config entirely from a pod that already exists.

    Pass ``zone`` whenever it is known. Pod names are unique only WITHIN a zone, and the
    same name can exist in several (spot races reuse low indices per zone). When it is not
    known, :func:`discovery.find_pod` raises on an ambiguous name rather than silently
    picking whichever zone the inventory happened to list first.

    Zone comes from Cloud Asset Inventory, accelerator, runtime and spot-ness from
    ``describe``, and NFS from the region's Filestore instances disambiguated against this
    pod's own mount table. Nothing is assumed from the pod's name.

    Raises:
        ValueError: If no pod of that name exists in the project, or the name is ambiguous.
    """
    if zone is None:
        located = discovery.find_pod(tpu_name, project=project)
        if located is None:
            raise ValueError(
                f"TPU {tpu_name!r} does not exist in project {project!r}. "
                "Non-spot launches target an existing pod; create it first or use a spot launch."
            )
        zone = located.zone

    described = discovery.describe_pod(tpu_name, zone, project)
    resolved_type = tpu_type or _tpu_type_from_accelerator(described.accelerator_type, tpu_name)
    nfs_server, nfs_mount_path = discovery.nfs_for_zone(
        described.zone, project, disambiguate_with=described, ssh_user=get_tpu_user(user).ssh_user
    )
    return _build_config(
        tpu_type=resolved_type,
        zone=described.zone,
        project=project,
        # Read off the pod rather than assumed: a spot pod adopted by a reserved launch used
        # to carry is_spot=False and be relabelled afterwards by whichever caller noticed.
        is_spot=bool(described.spot),
        runtime_version=described.runtime_version or runtime_version_for(_parse_tpu_type(resolved_type)[0]),
        nfs_server=nfs_server,
        nfs_mount_path=nfs_mount_path,
        user=user,
    )


def _tpu_type_from_accelerator(accelerator_type: str | None, tpu_name: str) -> str:
    """Recover a TPU type from the accelerator a live pod reports."""
    if not accelerator_type:
        raise ValueError(f"TPU {tpu_name!r} reports no acceleratorType; cannot infer its type")
    if accelerator_type.startswith("v5litepod-"):
        return f"v5e-{accelerator_type.partition('-')[2]}"
    _parse_tpu_type(accelerator_type)
    return accelerator_type


def spot_race_configs(
    tpu_type: str,
    *,
    user: str = DEFAULT_TPU_USER,
    project: str = DEFAULT_PROJECT,
    region: str | None = None,
    max_zones: int | None = None,
    zones: tuple[str, ...] | None = None,
) -> tuple[PodConfig, ...]:
    """Resolve one config per zone with live spot quota for ``tpu_type``.

    ``zones`` skips the quota lookup and races exactly those zones, in the given order. The
    lookup needs the Cloud Quotas API and credentials allowed to call it; passing zones lets
    a launcher run under an identity that has neither, such as a VM service account.

    NFS is left unresolved: a pod that does not exist yet has no mount table, and probing
    every candidate zone would cost an ssh round trip per zone. Call
    :func:`with_discovered_nfs` on the winner instead.
    """
    family, size = _parse_tpu_type(tpu_type)
    if zones is not None:
        return tuple(
            _build_config(
                tpu_type = tpu_type,
                zone = zone,
                project = project,
                is_spot = True,
                runtime_version = runtime_version_for(family),
                nfs_server = None,
                nfs_mount_path = None,
                user = user,
            )
            for zone in zones
        )
    # One Asset Inventory call establishes which zones actually hold TPUs today; that is
    # the evidence that distinguishes a usable zone from one the default quota merely
    # mentions.
    occupied = frozenset(
        pod.zone
        for pod in discovery.list_all_tpus(project)
        if pod.zone and (region is None or any(pod.zone.startswith(r.strip()) for r in region.split(",")))
    )
    # Each region is asked separately and a region with nothing to offer is skipped rather
    # than fatal: a list like "europe-west4,us-central2" names where a launch is *allowed*
    # to land, and us-central2 having no v5e quota is not a reason to refuse the launch.
    # Only every region coming back empty is an error.
    zones: tuple[str, ...] = ()
    failures: list[str] = []
    for one_region in ([r.strip() for r in region.split(",")] if region else [None]):
        try:
            zones += quota.spot_quota_zones(
                family, size, project=project, occupied_zones=occupied, region=one_region, max_zones=max_zones
            )
        except ValueError as e:
            failures.append(str(e))
    if not zones:
        raise ValueError("; ".join(failures) or f"No eligible zone for {family}-{size}")
    return tuple(
        _build_config(
            tpu_type=tpu_type,
            zone=zone,
            project=project,
            is_spot=True,
            runtime_version=runtime_version_for(family),
            nfs_server=None,
            nfs_mount_path=None,
            user=user,
        )
        for zone in zones
    )


def with_discovered_nfs(config: PodConfig, *, pod: discovery.DiscoveredPod | None = None) -> PodConfig:
    """Attach the NFS a now-existing pod should mount, or leave it in local-disk mode."""
    nfs_server, nfs_mount_path = discovery.nfs_for_zone(
        config.zone, config.project, disambiguate_with=pod, ssh_user=config.user.ssh_user
    )
    return dataclasses.replace(config, nfs_server=nfs_server, nfs_mount_path=nfs_mount_path)


def get_tpu_name_prefix(tpu_type: str, *, resource_owner: str, is_spot: bool, run_token: str = "") -> str:
    """Return the prefix used for TPU resource names, scoped to user, capacity and run.

    ``run_token`` is what keeps two launches racing the same shape at the same moment from
    naming their candidates identically. Without it both compute the same
    ``<prefix>-<highest index + 1>`` in every zone they share — the index is a read of what
    exists, not an atomic reservation — and then one launch's ``_cleanup_losers`` deletes the
    other's winner, because candidates are matched by name and a name says nothing about who
    created it. With a per-run token the indices are counted per run and the names simply
    cannot coincide.

    Only the *index* is scoped. Everything that identifies a pod for reuse still reads:
    the family prefix leads the name and the resource owner remains a substring of it.
    """
    family, size = _parse_tpu_type(tpu_type)
    capacity_suffix = "-spot" if is_spot else ""
    prefix = f"{family}-{resource_owner}{capacity_suffix}-{size}"
    return f"{prefix}-{run_token}" if run_token else prefix


def get_tpu_type_prefix(tpu_type: str) -> str:
    """Extract the type prefix from a TPU type (e.g., 'v6e' from 'v6e-8')."""
    return tpu_type.split("-")[0]


def get_worker_count(tpu_type: str) -> int:
    """Return the number of TPU hosts represented by an accelerator shape.

    v5e and v6e shape numbers count chips, with four chips per host, except that a slice
    of up to eight chips (v5e-1/-4/-8, v6e-1/-4/-8) is a single host. v4 shape numbers
    count TensorCores, with eight TensorCores per host.
    """
    family, size = _parse_tpu_type(tpu_type)
    if family in ("v5e", "v6e") and size <= 8:
        return 1
    units_per_host = 8 if family == "v4" else 4
    return max(1, size // units_per_host)
