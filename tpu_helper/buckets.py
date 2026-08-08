"""Keep writes in the pod's own region, and reads on its own continent.

Storage egress drives zone economics: same-region is free, inter-region within a
continent is $0.02/GiB, and crossing continents is $0.05/GiB. A 43 GB checkpoint written
across regions therefore costs ~$0.86 every save.

So when a race places a pod somewhere new:

- **writes** are redirected into that region's bucket, created if it does not exist;
- **reads** are left alone when the source is on the same continent, and redirected to a
  same-continent replica when it is not.

A fine-tune's base checkpoint is a read that the run cannot start without, so it is
copied into the destination bucket and the path rewritten to match.
"""

import logging
import re
import subprocess

from tpu_helper.config import TPUConfigWithType
from tpu_helper.config import canonical_bucket_for_region
from tpu_helper.config import region_from_zone

logger = logging.getLogger(__name__)

_GCS_TIMEOUT_SECONDS = 300
_COPY_TIMEOUT_SECONDS = 7200

_GCS_URI = re.compile(r"^gs://(?P<bucket>[^/]+)/?(?P<path>.*)$")


def _run(args: list[str], *, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)


def split_uri(uri: str) -> tuple[str, str]:
    """Split ``gs://bucket/path`` into ``(bucket, path)``."""
    match = _GCS_URI.match(uri)
    if match is None:
        raise ValueError(f"Not a GCS URI: {uri!r}")
    return match["bucket"], match["path"]


def bucket_region(bucket: str) -> str | None:
    """Return a bucket's region in lowercase, or None if it does not exist."""
    result = _run(
        ["gcloud", "storage", "buckets", "describe", f"gs://{bucket}", "--format=value(location)"],
        timeout=_GCS_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        return None
    location = result.stdout.strip().lower()
    return location or None


def continent_of(region: str) -> str:
    """Coarse continent key; pods only ever run in the US or the EU."""
    return "eu" if region.startswith("europe") else region.partition("-")[0]


def ensure_regional_bucket(region: str, *, resource_owner: str) -> str:
    """Return the write bucket for ``region``, creating it if absent.

    Idempotent: an existing bucket in the right region is returned untouched. An existing
    bucket in the *wrong* region raises rather than silently writing across regions.
    """
    bucket = canonical_bucket_for_region(region, resource_owner=resource_owner)
    existing_region = bucket_region(bucket)
    if existing_region == region:
        return bucket
    if existing_region is not None:
        raise ValueError(
            f"Bucket gs://{bucket} already exists in {existing_region!r}, not {region!r}; "
            "refusing to write across regions."
        )

    logger.info("Creating write bucket gs://%s in %s", bucket, region)
    result = _run(
        [
            "gcloud", "storage", "buckets", "create", f"gs://{bucket}",
            f"--location={region}",
            "--uniform-bucket-level-access",
        ],
        timeout=_GCS_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Failed to create gs://{bucket} in {region}: {result.stderr.strip()}")
    return bucket


def redirect_write_uri(uri: str, *, bucket: str) -> str:
    """Point a write destination at ``bucket``, preserving its path."""
    _, path = split_uri(uri)
    return f"gs://{bucket}/{path}" if path else f"gs://{bucket}"


def copy_prefix(source_uri: str, destination_uri: str) -> None:
    """Copy a GCS prefix, routing cross-continent transfers through local disk.

    Bucket-to-bucket copies across continents are billed at the higher egress rate and are
    explicitly avoided in this project, so those go source -> local -> destination.
    """
    source_bucket, _ = split_uri(source_uri)
    destination_bucket, _ = split_uri(destination_uri)
    source_region = bucket_region(source_bucket)
    destination_region = bucket_region(destination_bucket)
    if source_region is None:
        raise ValueError(f"Source bucket gs://{source_bucket} does not exist")
    if destination_region is None:
        raise ValueError(f"Destination bucket gs://{destination_bucket} does not exist")

    if continent_of(source_region) != continent_of(destination_region):
        raise NotImplementedError(
            f"Cross-continent copy {source_uri} -> {destination_uri} "
            f"({source_region} -> {destination_region}) must be staged through local disk; "
            "do it explicitly rather than as a side effect of a launch."
        )

    logger.info("Copying %s -> %s (%s -> %s)", source_uri, destination_uri, source_region, destination_region)
    result = _run(["gcloud", "storage", "rsync", "-r", source_uri, destination_uri], timeout=_COPY_TIMEOUT_SECONDS)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to copy {source_uri} -> {destination_uri}: {result.stderr.strip()}")


_GS_URI_IN_COMMAND = re.compile(r"gs://[A-Za-z0-9._\-]+(?:/[^\s'\"]*)?")

# Commands whose GCS arguments are structured: the checkpoint dir is an output to redirect,
# and the data paths are reads that must already exist near the pod rather than be copied.
TRAIN_ENTRYPOINTS = ("train.py", "train_value_function.py")

# Flags whose value is a destination the run writes to. Identified by name rather than by
# whether the path exists: a checkpoint base dir is shared across runs, so it usually does
# exist, and testing existence would misread a write as a read.
WRITE_FLAGS = ("--checkpoint-base-dir", "--assets-base-dir", "--done-marker")


def write_uris(command: str) -> set[str]:
    """URIs that appear as the value of a known write flag."""
    found: set[str] = set()
    for flag in WRITE_FLAGS:
        for match in re.finditer(rf"{re.escape(flag)}[=\s]+(gs://[^\s'\"]+)", command):
            found.add(match.group(1).rstrip("/"))
    return found


def find_gs_uris(command: str) -> tuple[str, ...]:
    """Every distinct gs:// URI appearing in a command, in order of first appearance."""
    seen: dict[str, None] = {}
    for match in _GS_URI_IN_COMMAND.finditer(command):
        seen.setdefault(match.group(0).rstrip("/"), None)
    return tuple(seen)


def is_train_command(command: str) -> bool:
    return any(entrypoint in command for entrypoint in TRAIN_ENTRYPOINTS)


def uri_exists(uri: str) -> bool:
    return _run(["gcloud", "storage", "ls", uri], timeout=_GCS_TIMEOUT_SECONDS).returncode == 0


def is_checkpoint_dir(uri: str) -> bool:
    """A committed checkpoint directory, identified by its commit marker."""
    return uri_exists(f"{uri.rstrip('/')}/commit_success.txt")


def is_object(uri: str) -> bool:
    """A single object rather than a prefix: listing it returns exactly itself."""
    result = _run(["gcloud", "storage", "ls", uri], timeout=_GCS_TIMEOUT_SECONDS)
    if result.returncode != 0:
        return False
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines == [uri.rstrip("/")]


def localize_command(command: str, tpu_config: TPUConfigWithType) -> tuple[str, dict[str, str]]:
    """Rewrite a command's GCS buckets for the region its pod actually landed in.

    Spot allocation can place a pod in any US or EU zone, so a command written against
    one bucket would otherwise read and write across regions for the whole run.

    What happens to each URI depends on what it is:

    - already in the destination bucket: untouched;
    - a training command's output directory: the bucket prefix is swapped, nothing copied,
      because the run creates that content itself;
    - a training command's read paths: swapped only if the same-region replica exists,
      otherwise an error naming what to replicate — silently copying a dataset as a side
      effect of a launch is exactly the cost this is meant to avoid;
    - any other command's URI: copied wholesale when it is a single object or a committed
      checkpoint directory, and rejected otherwise, so an arbitrary prefix is never dragged
      across regions by accident.

    Returns the rewritten command and a map of original URI to replacement.
    """
    region = region_from_zone(tpu_config.zone)
    destination = ensure_regional_bucket(region, resource_owner=tpu_config.resource_owner)
    training = is_train_command(command)
    declared_writes = write_uris(command)
    rewrites: dict[str, str] = {}

    for uri in find_gs_uris(command):
        source_bucket, path = split_uri(uri)
        if source_bucket == destination:
            continue
        target = f"gs://{destination}/{path}" if path else f"gs://{destination}"

        if training:
            # A declared write destination, or a path that does not exist yet: redirect it
            # and copy nothing, because the run produces that content itself.
            if uri in declared_writes or not uri_exists(uri):
                rewrites[uri] = target
                continue

            # An existing path is a read. Inter-region reads within a continent are cheap
            # relative to duplicating a dataset, so leave those alone; only a
            # cross-continent read is worth redirecting, and only to a replica that exists.
            source_region = bucket_region(source_bucket)
            if source_region is None:
                raise ValueError(f"Read source gs://{source_bucket} does not exist")
            if continent_of(source_region) == continent_of(region):
                logger.info("Leaving %s alone: same continent as %s", uri, region)
                continue
            if not uri_exists(target):
                raise ValueError(
                    f"{uri} is in {source_region}, the pod is in {region}, and there is no "
                    f"same-continent replica at {target}. Replicate it first; a launch will "
                    "not copy a dataset for you."
                )
            rewrites[uri] = target
            continue

        if is_object(uri) or is_checkpoint_dir(uri):
            copy_prefix(uri, target)
            rewrites[uri] = target
            continue

        raise ValueError(
            f"Refusing to localize {uri}: it is neither a single object nor a committed "
            "checkpoint directory (no commit_success.txt), so copying it could move an "
            "arbitrary amount of data. Replicate it explicitly if that is what you want."
        )

    localized = command
    for original, replacement in rewrites.items():
        localized = localized.replace(original, replacement)
    if rewrites:
        logger.info("Localized %d GCS path(s) for %s: %s", len(rewrites), region, rewrites)
    return localized, rewrites


def localize_paths(
    tpu_config: TPUConfigWithType,
    *,
    checkpoint_base_dir: str | None = None,
    read_uris: tuple[str, ...] = (),
    fine_tune_base_dir: str | None = None,
) -> dict[str, str]:
    """Rewrite a launch's GCS paths for the region a pod actually landed in.

    Returns a mapping of original URI to rewritten URI; unchanged paths are omitted.
    Reads on the pod's own continent are deliberately left alone — inter-region reads
    within a continent are cheap relative to the cost of duplicating a dataset.
    """
    region = region_from_zone(tpu_config.zone)
    bucket = ensure_regional_bucket(region, resource_owner=tpu_config.resource_owner)
    rewrites: dict[str, str] = {}

    if checkpoint_base_dir is not None:
        redirected = redirect_write_uri(checkpoint_base_dir, bucket=bucket)
        if redirected != checkpoint_base_dir:
            rewrites[checkpoint_base_dir] = redirected

    if fine_tune_base_dir is not None:
        redirected = redirect_write_uri(fine_tune_base_dir, bucket=bucket)
        if redirected != fine_tune_base_dir:
            copy_prefix(fine_tune_base_dir, redirected)
            rewrites[fine_tune_base_dir] = redirected

    for uri in read_uris:
        source_bucket, _ = split_uri(uri)
        source_region = bucket_region(source_bucket)
        if source_region is None:
            raise ValueError(f"Read source gs://{source_bucket} does not exist")
        if continent_of(source_region) == continent_of(region):
            continue
        redirected = redirect_write_uri(uri, bucket=bucket)
        copy_prefix(uri, redirected)
        rewrites[uri] = redirected

    return rewrites
