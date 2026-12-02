"""Tests for command parsing, path placement, acquisition policy and run identity.

None of these touch GCP: every external call in the package funnels through
``run_gcloud``, so the parts that decide *what* to do can be exercised directly and only
the parts that decide *how to ask GCP* need a live project.
"""

import dataclasses
import subprocess
import types

from conftest import OWNER
from conftest import USER
import pytest

from tpu_helper import certificate
from tpu_helper import discovery
from tpu_helper import quota
from tpu_helper.config import PodConfig
from tpu_helper.config import RemoteLayout
from tpu_helper.config import get_tpu_name_prefix
from tpu_helper.config import get_tpu_type_prefix
from tpu_helper.config import get_tpu_user
from tpu_helper.config import get_worker_count
from tpu_helper.filters import PodFilter
from tpu_helper.launch import CommandPlan
from tpu_helper.launch import LaunchConfig
from tpu_helper.launch import ProgressReporter
from tpu_helper.launch import UriRole
from tpu_helper.launch import command_with_done_marker
from tpu_helper.manager import AllocationRequest
from tpu_helper.manager import may_reclaim

MOUNT = discovery.DEFAULT_NFS_MOUNT_PATH

TRAIN_COMMAND = (
    "python train.py my_config --resume "
    "--checkpoint-dir gs://alice-euw4/ckpt "
    "--data-dir gs://alice-euw4/datasets/images "
    f"--cache-dir {MOUNT}/alice/caches/eval "
    "--step 20000"
)


def _launch(command: str = TRAIN_COMMAND, **kwargs) -> LaunchConfig:
    return LaunchConfig(command = command, user = USER, local_code_dir = "/src/myrepo", **kwargs)


def test_parse_finds_the_entrypoint() -> None:
    assert CommandPlan.parse(TRAIN_COMMAND).entrypoint == "train.py"


def test_parse_assigns_uri_roles() -> None:
    roles = {ref.span.text: ref.role for ref in CommandPlan.parse(TRAIN_COMMAND).uris}
    assert roles["gs://alice-euw4/ckpt"] is UriRole.WRITE
    assert roles["gs://alice-euw4/datasets/images"] is UriRole.SHARED_READ


def test_write_flags_and_shared_read_pattern_are_configurable() -> None:
    command = "python run.py --out gs://b/out --weights gs://b/w --corpus-location gs://b/c --data-dir gs://b/d"
    plan = CommandPlan.parse(command, write_flags = ("--out",), shared_read_flag_pattern = r"corpus-location")
    roles = {ref.span.text: ref.role for ref in plan.uris}
    assert roles == {
        "gs://b/out": UriRole.WRITE,
        "gs://b/w": UriRole.READ,
        "gs://b/c": UriRole.SHARED_READ,
        "gs://b/d": UriRole.READ,
    }


def test_nfs_paths_are_located() -> None:
    paths = {ref.flag: ref.span.text for ref in CommandPlan.parse(TRAIN_COMMAND).paths}
    assert paths["cache-dir"] == f"{MOUNT}/alice/caches/eval"


def test_rewrite_does_not_corrupt_a_uri_that_prefixes_another() -> None:
    """The bug a global str.replace had: gs://b/ckpt is a prefix of gs://b/ckpt2."""
    plan = CommandPlan.parse("python train.py --checkpoint-dir gs://b/ckpt --data-dir gs://b/ckpt2")
    short = next(ref for ref in plan.uris if ref.span.text == "gs://b/ckpt")
    rewritten = plan.rewrite({short.span: "gs://other/ckpt"})
    assert rewritten.endswith("gs://b/ckpt2")
    assert "gs://other/ckpt " in rewritten
    assert "gs://other/ckpt2" not in rewritten


def test_rewrite_applies_several_spans_without_shifting_offsets() -> None:
    plan = CommandPlan.parse("python train.py --checkpoint-dir gs://a/x --data-dir gs://a/yy")
    rewritten = plan.rewrite({ref.span: f"gs://z/{i}" for i, ref in enumerate(plan.uris)})
    assert "gs://a/" not in rewritten
    assert rewritten.count("gs://z/") == 2


def test_run_id_is_stable_across_a_re_race_into_another_region() -> None:
    """The whole point of the certificate: the id must survive localization."""
    assert _launch().run_id == _launch(TRAIN_COMMAND.replace("alice-euw4", "alice-usc2")).run_id


def test_run_id_changes_when_the_run_changes() -> None:
    other_step = _launch(TRAIN_COMMAND.replace("--step 20000", "--step 30000"))
    other_path = _launch(TRAIN_COMMAND.replace("/ckpt", "/ckpt2"))
    assert len({_launch().run_id, other_step.run_id, other_path.run_id}) == 3


def test_a_run_name_keeps_one_identity_across_edited_arguments() -> None:
    named = _launch(run_name = "sweep-7")
    edited = _launch(TRAIN_COMMAND.replace("--resume ", ""), run_name = "sweep-7")
    assert named.run_id == edited.run_id
    assert named.run_id.startswith("sweep-7-")
    assert named.run_id != _launch(run_name = "sweep-8").run_id


def test_run_id_is_shell_safe() -> None:
    config = _launch()
    assert certificate.validate_run_id(config.run_id) == config.run_id
    assert config.run_id.startswith("train-")
    named = _launch(run_name = "my run; rm -rf /")
    assert certificate.validate_run_id(named.run_id) == named.run_id


@pytest.mark.parametrize("unsafe", ["a b", "a;rm -rf /", "$(id)", "a'b"])
def test_unsafe_run_ids_are_rejected(unsafe: str) -> None:
    with pytest.raises(ValueError, match = "Unsafe run id"):
        certificate.validate_run_id(unsafe)


def _layout(*, uses_nfs: bool, working_dir: str = "") -> RemoteLayout:
    return RemoteLayout(
        uses_nfs = uses_nfs,
        nfs_mount_path = MOUNT if uses_nfs else None,
        nfs_user = "alice",
        worker_count = 8,
        repo_name = "myrepo",
        working_dir_override = working_dir,
    )


def test_nfs_paths_survive_untouched_on_a_filer_pod() -> None:
    layout = _layout(uses_nfs = True)
    path = f"{MOUNT}/alice/caches/eval"
    assert layout.localize_path(path) == path
    assert layout.working_dir == f"{MOUNT}/alice/myrepo"
    assert layout.venv == f"{MOUNT}/alice/uv/venv"
    assert layout.sync_workers is None
    assert layout.shared_workers == "0"
    assert layout.is_on_shared_filer(path)


def test_nfs_paths_become_home_paths_on_a_local_disk_pod() -> None:
    layout = _layout(uses_nfs = False)
    assert layout.localize_path(f"{MOUNT}/alice/caches/eval") == "$HOME/caches/eval"
    assert layout.localize_path("/data/alice/cache") == "/data/alice/cache"
    # A sibling directory that merely shares the mount path's prefix is not under it.
    assert layout.localize_path(f"{MOUNT}x/alice/cache") == f"{MOUNT}x/alice/cache"
    assert layout.working_dir == "~/myrepo"
    assert layout.venv == "$HOME/uv/venv"
    assert layout.sync_workers == list(range(8))
    assert layout.shared_workers == "all"
    assert not layout.is_on_shared_filer("$HOME/caches/eval")


def test_an_explicit_working_dir_wins() -> None:
    assert _layout(uses_nfs = True, working_dir = "/srv/code").working_dir == "/srv/code"


def test_done_marker_tail_only_runs_after_success() -> None:
    tail = command_with_done_marker("true", "gs://b/marker")
    assert tail.startswith("true && {")
    assert tail.count("gcloud storage cp /dev/null gs://b/marker") == 1
    assert command_with_done_marker("true", None) == "true"


def test_every_us_eu_zone_with_fitting_quota_is_raced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Corroboration orders candidates; it no longer excludes them.

    Excluding on it could never bootstrap a zone: being raced required occupancy and
    occupancy required being raced.
    """
    limits = {"us-central2-b": 64, "europe-west4-a": 2048, "us-east1-d": 1536, "asia-east1-c": 1536}
    monkeypatch.setattr(quota, "_fetch_quota_limits", lambda family, project: limits)
    monkeypatch.setattr(quota, "_fetch_quota_overrides", lambda family, project: frozenset({"us-central2-b"}))

    zones = quota.spot_quota_zones("v4", 64, project = "p")
    # The overridden zone leads despite the smallest grant; off-continent is still excluded.
    assert zones == ("us-central2-b", "europe-west4-a", "us-east1-d")
    assert "asia-east1-c" not in zones


def test_a_zone_holding_a_pod_is_ordered_ahead_of_an_uncorroborated_one(monkeypatch: pytest.MonkeyPatch) -> None:
    limits = {"us-east1-d": 1536, "europe-west4-a": 1536}
    monkeypatch.setattr(quota, "_fetch_quota_limits", lambda family, project: limits)
    monkeypatch.setattr(quota, "_fetch_quota_overrides", lambda family, project: frozenset())

    occupied = frozenset({"us-east1-d"})
    assert quota.spot_quota_zones("v4", 64, project = "p", occupied_zones = occupied)[0] == "us-east1-d"


def test_max_zones_caps_the_blast_radius(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each candidate holds quota in a shared project until a winner is picked."""
    limits = {f"us-west1-{c}": 1536 for c in "abc"} | {"europe-west4-a": 2048}
    monkeypatch.setattr(quota, "_fetch_quota_limits", lambda family, project: limits)
    monkeypatch.setattr(quota, "_fetch_quota_overrides", lambda family, project: frozenset({"europe-west4-a"}))

    assert quota.spot_quota_zones("v4", 64, project = "p", max_zones = 2) == ("europe-west4-a", "us-west1-a")


def test_a_shape_too_big_for_every_grant_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(quota, "_fetch_quota_limits", lambda family, project: {"us-east1-d": 32})
    monkeypatch.setattr(quota, "_fetch_quota_overrides", lambda family, project: frozenset())
    with pytest.raises(ValueError, match = "no zone there has spot quota"):
        quota.spot_quota_zones("v4", 64, project = "p")


def test_region_filter_scopes_the_race(monkeypatch: pytest.MonkeyPatch) -> None:
    limits = {"us-central2-b": 64, "europe-west4-a": 64, "europe-west4-b": 64}
    monkeypatch.setattr(quota, "_fetch_quota_limits", lambda family, project: limits)
    monkeypatch.setattr(quota, "_fetch_quota_overrides", lambda family, project: frozenset(limits))

    assert quota.spot_quota_zones("v4", 64, project = "p", region = "europe-west4") == (
        "europe-west4-a",
        "europe-west4-b",
    )
    with pytest.raises(ValueError, match = "No eligible zone"):
        quota.spot_quota_zones("v4", 64, project = "p", region = "us-east5")


# ---------------------------------------------------------------------------------------
# Placement: the four guarantees ResolvedLaunch enforces, with GCS stubbed out.
# ---------------------------------------------------------------------------------------

BUCKET_REGIONS = {
    "alice-euw4": "europe-west4",
    "alice-usc2": "us-central2",
    "alice-usw1": "us-west1",
}


def _pod(zone: str, *, uses_nfs: bool = True, tpu_type: str = "v4-64") -> PodConfig:
    family = tpu_type.split("-")[0]
    return PodConfig(
        tpu_type = tpu_type,
        family = family,
        accelerator_type = tpu_type,
        zone = zone,
        project = "p",
        is_spot = True,
        runtime_version = "tpu-ubuntu2204-base",
        nfs_server = "10.0.0.1:/share" if uses_nfs else None,
        nfs_mount_path = MOUNT if uses_nfs else None,
        user_key = USER,
        user = get_tpu_user(USER),
    )


@pytest.fixture
def stub_gcs(monkeypatch: pytest.MonkeyPatch):
    """Bucket regions and existence, without talking to GCS."""
    from tpu_helper import buckets as buckets_module
    from tpu_helper.config import canonical_bucket_for_region

    existing: set[str] = set()
    monkeypatch.setattr(buckets_module, "bucket_region", lambda b: BUCKET_REGIONS.get(b))
    monkeypatch.setattr(
        buckets_module,
        "ensure_regional_bucket",
        lambda region, *, resource_owner, bucket = None: bucket
        or canonical_bucket_for_region(region, resource_owner = resource_owner),
    )
    monkeypatch.setattr(buckets_module, "uri_exists", lambda uri: uri in existing)
    return existing


def test_writes_land_in_the_pods_own_region(stub_gcs) -> None:
    stub_gcs.add("gs://alice-usc2/datasets/images")
    resolved = _launch(checkpoint_root = "gs://alice-euw4/ckpt/run7").resolve(_pod("us-central2-b"))
    assert "--checkpoint-dir gs://alice-usc2/ckpt " in resolved.command
    assert resolved.checkpoint_root == "gs://alice-usc2/ckpt/run7"


def test_a_region_absent_from_the_registry_writes_to_its_canonical_bucket(stub_gcs) -> None:
    resolved = _launch("python train.py --checkpoint-dir gs://alice-euw4/ckpt").resolve(_pod("us-west1-c"))
    assert "--checkpoint-dir gs://alice-usw1/ckpt" in resolved.command


def test_same_continent_reads_are_left_alone(stub_gcs) -> None:
    """europe-west4 -> europe-west4: nothing to do, and nothing copied."""
    resolved = _launch().resolve(_pod("europe-west4-a"))
    assert "gs://alice-euw4/datasets/images" in resolved.command


def test_cross_continent_read_resolves_to_the_same_continent_replica(stub_gcs) -> None:
    stub_gcs.add("gs://alice-usc2/datasets/images")
    resolved = _launch().resolve(_pod("us-central2-b"))
    assert "--data-dir gs://alice-usc2/datasets/images " in resolved.command


def test_a_shared_read_resolves_to_the_continent_hub(stub_gcs, hub_regions) -> None:
    """With a hub, a dataset read from us-west1 comes from the US hub, not us-west1's bucket."""
    stub_gcs.add("gs://alice-usc2/datasets/images")
    resolved = _launch().resolve(_pod("us-west1-c"))
    assert "--data-dir gs://alice-usc2/datasets/images " in resolved.command
    assert "--checkpoint-dir gs://alice-usw1/ckpt " in resolved.command


def test_cross_continent_read_without_a_replica_crashes(stub_gcs) -> None:
    """Guarantee 1: crash rather than quietly pay inter-continent egress all run."""
    with pytest.raises(ValueError, match = "no same-continent replica"):
        _launch().resolve(_pod("us-central2-b"))


def test_nfs_args_are_localized_only_on_a_local_disk_pod(stub_gcs) -> None:
    stub_gcs.add("gs://alice-usc2/datasets/images")
    on_filer = _launch().resolve(_pod("europe-west4-a", uses_nfs = True))
    assert f"--cache-dir {MOUNT}/alice/caches/eval" in on_filer.command

    local = _launch().resolve(_pod("us-central2-b", uses_nfs = False))
    assert "--cache-dir $HOME/caches/eval" in local.command
    assert MOUNT not in local.command


def test_staged_files_come_from_the_pods_own_continent(stub_gcs, hub_regions) -> None:
    stub_gcs.add("gs://alice-usc2/datasets/images")
    specs = ("weights/model.npz=~/.cache/model.npz", "gs://elsewhere/tok.json=~/tok.json")
    europe = _launch(stage_files = specs).resolve(_pod("europe-west4-a"))
    assert europe.staged_files == (
        ("gs://alice-euw4/weights/model.npz", "~/.cache/model.npz"),
        ("gs://elsewhere/tok.json", "~/tok.json"),
    )
    america = _launch(stage_files = specs).resolve(_pod("us-west1-c"))
    assert america.staged_files[0] == ("gs://alice-usc2/weights/model.npz", "~/.cache/model.npz")


def test_without_a_hub_staged_files_come_from_the_pods_region(stub_gcs) -> None:
    resolved = _launch(stage_files = ("weights/model.npz=~/m.npz",)).resolve(_pod("europe-west4-a"))
    assert resolved.staged_files == (("gs://alice-euw4/weights/model.npz", "~/m.npz"),)


@pytest.mark.parametrize("spec", ["no-separator", "=~/dest", "src="])
def test_a_malformed_stage_spec_fails_before_acquiring_a_pod(spec: str) -> None:
    with pytest.raises(ValueError, match = "SOURCE=TARGET"):
        _launch(stage_files = (spec,))


PREFILL = "caches/eval.tgz"


def test_a_prefill_from_a_flag_follows_the_pods_continent_and_filesystem(stub_gcs, hub_regions) -> None:
    stub_gcs.add("gs://alice-usc2/datasets/images")
    europe = _launch(prefill_dirs = (f"{PREFILL}=--cache-dir",)).resolve(_pod("europe-west4-a"))
    assert europe.prefills == ((f"gs://alice-euw4/{PREFILL}", f"{MOUNT}/alice/caches/eval"),)

    local = _launch(prefill_dirs = (f"{PREFILL}=--cache-dir",)).resolve(_pod("us-central2-b", uses_nfs = False))
    assert local.prefills == ((f"gs://alice-usc2/{PREFILL}", "$HOME/caches/eval"),)


def test_a_prefill_into_a_literal_path_is_localized(stub_gcs) -> None:
    stub_gcs.add("gs://alice-usc2/datasets/images")
    target = f"{MOUNT}/alice/warm/"
    resolved = _launch(prefill_dirs = (f"gs://x/warm.tgz={target}",)).resolve(_pod("us-central2-b", uses_nfs = False))
    assert resolved.prefills == (("gs://x/warm.tgz", "$HOME/warm"),)


def test_no_prefill_unless_asked(stub_gcs) -> None:
    assert _launch().resolve(_pod("europe-west4-a")).prefills == ()


def test_a_prefill_of_a_flag_the_command_lacks_fails_before_acquiring_a_pod() -> None:
    with pytest.raises(ValueError, match = "no --eval-cache-dir"):
        _launch(prefill_dirs = (f"{PREFILL}=--eval-cache-dir",))


def test_prefill_script_replaces_a_stale_directory(tmp_path) -> None:
    """The target ends up holding exactly the tarball's files, whatever an earlier attempt left."""
    import tarfile

    from tpu_helper.code_sync import prefill_dir_script

    packed = tmp_path / "packed" / "cache_from_another_pod"
    packed.mkdir(parents = True)
    for name in ("a.pkl", "b.pkl"):
        (packed / name).write_bytes(b"x")
    tarball = tmp_path / "cache.tgz"
    with tarfile.open(tarball, "w:gz") as archive:
        archive.add(packed, arcname = packed.name)

    target_dir = tmp_path / "home" / "cache"
    target_dir.mkdir(parents = True)
    (target_dir / "stale.pkl").write_bytes(b"x")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_gcloud = fake_bin / "gcloud"
    fake_gcloud.write_text(f'#!/bin/bash\ncp {tarball} "${{@: -1}}"\n')
    fake_gcloud.chmod(0o755)

    result = subprocess.run(
        ["bash", "-c", prefill_dir_script("gs://bucket/cache.tgz", str(target_dir))],
        env = {"PATH": f"{fake_bin}:/usr/bin:/bin"},
        capture_output = True,
        text = True,
        check = True,
    )
    assert sorted(path.name for path in target_dir.iterdir()) == ["a.pkl", "b.pkl"]
    assert result.stdout.strip().endswith(" 2")


def test_carry_refuses_to_cross_continents_without_the_flag(stub_gcs, monkeypatch) -> None:
    """Guarantee 3: the carry is the one sanctioned copy, and it is gated."""
    from tpu_helper import buckets as buckets_module

    calls: list[tuple] = []

    def fake_carry(source, destination, *, allow_cross_continent = False, root_files = ()):
        calls.append((source, destination, allow_cross_continent, root_files))

    monkeypatch.setattr(buckets_module, "carry_checkpoints", fake_carry)
    stub_gcs.add("gs://alice-usc2/datasets/images")

    carrying = {
        "checkpoint_root": "gs://alice-euw4/ckpt/run7",
        "carry_subdirs": ("stage2",),
        "carry_root_files": ("run_id.txt",),
    }
    resolved = _launch(**carrying).resolve(_pod("us-central2-b"))
    resolved.carry_from("gs://alice-euw4/ckpt/run7")
    # The root (with its files) and the subdirectory, both refusing to cross by default.
    assert calls == [
        ("gs://alice-euw4/ckpt/run7", "gs://alice-usc2/ckpt/run7", False, ("run_id.txt",)),
        ("gs://alice-euw4/ckpt/run7/stage2", "gs://alice-usc2/ckpt/run7/stage2", False, ()),
    ]

    calls.clear()
    permitted = _launch(allow_cross_continent_checkpoint_transfer = True, **carrying).resolve(_pod("us-central2-b"))
    permitted.carry_from("gs://alice-euw4/ckpt/run7")
    assert [c[2] for c in calls] == [True, True]


def test_carry_options_need_a_checkpoint_root() -> None:
    with pytest.raises(ValueError, match = "--checkpoint-root"):
        _launch(carry_checkpoints_from = "gs://alice-euw4/ckpt/run7")
    with pytest.raises(ValueError, match = "gs://"):
        _launch(checkpoint_root = "/local/ckpt")


def test_without_a_checkpoint_root_nothing_is_carried(stub_gcs, monkeypatch) -> None:
    from tpu_helper import buckets as buckets_module

    monkeypatch.setattr(buckets_module, "carry_checkpoints", lambda *a, **k: pytest.fail("carried"))
    _launch().resolve(_pod("europe-west4-a")).carry_from("gs://alice-euw4/ckpt/run7")


def test_mesh_flag_is_added_only_for_v6e(stub_gcs) -> None:
    v6e = _pod("europe-west4-a", tpu_type = "v6e-32")
    assert _launch().resolve(v6e).command.endswith("--fsdp-devices=8")
    assert "--fsdp-devices" not in _launch().resolve(_pod("europe-west4-a")).command
    # Already pinned under a namespace: never appended a second time.
    pinned = _launch(TRAIN_COMMAND + " --model.fsdp-devices=4").resolve(v6e).command
    assert pinned.count("fsdp-devices") == 1
    assert "fsdp-devices" not in _launch(mesh_flag = "").resolve(v6e).command


# --- Race naming ------------------------------------------------------------------------
# Two launches racing the same shape at the same moment must never name their candidates
# identically: candidates are torn down by name, so a shared name means one launch deletes
# the other's winner.


def _request(command: str) -> AllocationRequest:
    return AllocationRequest(run_id = _launch(command).run_id, tpu_type = "v5e-64", spot = True, user = USER)


def test_two_runs_racing_one_shape_get_different_name_prefixes() -> None:
    first = _request(TRAIN_COMMAND)
    second = _request(TRAIN_COMMAND.replace("/ckpt", "/ckpt2"))
    prefixes = {
        get_tpu_name_prefix("v5e-64", resource_owner = OWNER, is_spot = True, run_token = request.name_token)
        for request in (first, second)
    }
    assert len(prefixes) == 2


def test_the_name_token_survives_a_re_race_into_another_region() -> None:
    """A relaunched run must count indices in the namespace its earlier attempt used."""
    european = _request(TRAIN_COMMAND)
    american = _request(TRAIN_COMMAND.replace("alice-euw4", "alice-usc2"))
    assert european.name_token == american.name_token


def test_a_raced_name_stays_recognisable_to_reuse_and_cleanup() -> None:
    """The token goes before the index, so the checks that find a pod later still match."""
    prefix = get_tpu_name_prefix("v5e-64", resource_owner = OWNER, is_spot = True, run_token = "abc12345")
    name = f"{prefix}-0"
    # _find_idle_pod and cleanup_preempted both key on the family prefix.
    assert name.startswith(get_tpu_type_prefix("v5e-64"))
    # Ownership, and therefore the right to reclaim, is a substring test on the name.
    assert OWNER in name
    assert name == "v5e-alice-spot-64-abc12345-0"


def test_an_untokenised_prefix_is_unchanged() -> None:
    """Callers that do not scope by run keep the name they had."""
    assert get_tpu_name_prefix("v6e-32", resource_owner = OWNER, is_spot = True) == "v6e-alice-spot-32"


# --- Progress milestones -----------------------------------------------------------------


class _RecordingNotifier:
    def __init__(self) -> None:
        self.milestones: list[int] = []

    def notify_progress(self, tpu_name: str, run_id: str, percent: int, detail: str = "") -> bool:
        self.milestones.append(percent)
        return True


def _reporter(pattern: str, every: int = 20) -> ProgressReporter:
    return ProgressReporter(
        _launch(progress_pattern = pattern, progress_every = every), _RecordingNotifier(), "run-abc12345"
    )


def test_progress_is_disabled_without_a_pattern() -> None:
    assert not _reporter("").enabled
    assert _reporter(r"(\d+)%\|").enabled


def test_two_groups_read_as_current_over_total() -> None:
    assert _reporter(r"step (\d+)/(\d+)").percent_from("step 5000/20000") == pytest.approx(25.0)


def test_one_group_reads_as_a_percent() -> None:
    assert _reporter(r"(\d+)%\|").percent_from("  45%|####      | 9/20") == pytest.approx(45.0)


def test_the_last_match_in_the_tail_wins() -> None:
    """A log tail holds several updates; only the most recent says where the job is."""
    tail = "10%|# | 1/10\r 20%|## | 2/10\r 30%|### | 3/10"
    assert _reporter(r"(\d+)%\|").percent_from(tail) == pytest.approx(30.0)


def test_a_tail_with_no_progress_reports_nothing() -> None:
    assert _reporter(r"(\d+)%\|").percent_from("Traceback (most recent call last):") is None


def test_milestones_never_repeat_or_go_backwards() -> None:
    """A preemption retry resumes from a checkpoint; it must not replay what it passed."""
    reporter = _reporter(r"(\d+)%\|")
    for tail in ("21%|", "25%|", "44%|", "41%|", "9%|"):
        reporter.observe(tail, "pod-0")
    assert reporter.notifier.milestones == [20, 40]


def test_a_resumed_run_announces_only_where_it_lands() -> None:
    reporter = _reporter(r"(\d+)%\|")
    reporter.observe("83%|", "pod-0")
    assert reporter.notifier.milestones == [80]


def test_division_by_a_zero_total_is_not_fatal() -> None:
    assert _reporter(r"step (\d+)/(\d+)").percent_from("step 0/0") is None


def test_a_startup_progress_bar_does_not_latch_the_reporter() -> None:
    """A job's own startup bars finish at 100%, and taking one silences every real milestone.

    Observed live: `Fetching 2 files: 100%|##########| 2/2` during weight download was read
    as the run being complete, after which the monotonic rule suppressed everything.
    """
    reporter = _reporter(r"(\d+)%\|")
    reporter.observe("Fetching 2 files: 100%|##########| 2/2 [00:02<00:00,  1.26s/it]", "pod-0")
    assert reporter.notifier.milestones == []
    reporter.observe("24%|##        |", "pod-0")
    assert reporter.notifier.milestones == [20]


def test_the_step_pattern_ignores_small_startup_bars() -> None:
    """The training bar's total has five or more digits; a startup bar's does not."""
    reporter = _reporter(r"(\d+)/(\d{5,}) \[")
    assert reporter.percent_from("Fetching 2 files: 100%|###| 2/2 [00:02<00:00]") is None
    assert reporter.percent_from(" 24%|##  | 56175/230000 [01:02<03:04]") == pytest.approx(24.42, abs = 0.01)


def test_a_run_resuming_high_still_reports() -> None:
    """The guard must not suppress a legitimate late-stage resume."""
    reporter = _reporter(r"(\d+)/(\d{5,}) \[")
    reporter.observe(" 96%|####| 220000/230000 [01:02<03:04]", "pod-0")
    assert reporter.notifier.milestones == [80]


# --- Shapes and regions -----------------------------------------------------------------


def test_a_spot_launch_may_name_several_shapes() -> None:
    request = AllocationRequest(run_id = "r-1", tpu_type = "v5e-64,v6e-32", spot = True, user = USER)
    assert request.shapes == ("v5e-64", "v6e-32")
    assert request.single_shape is None


def test_one_shape_still_reads_as_one() -> None:
    request = AllocationRequest(run_id = "r-1", tpu_type = "v5e-64", spot = True, user = USER)
    assert request.shapes == ("v5e-64",)
    assert request.single_shape == "v5e-64"


def test_a_launch_may_name_several_regions() -> None:
    """The safe zones for a launch are defined by pod properties -- a filer, an existing
    bucket -- and those span regions, so a single-region filter cannot express them."""
    request = AllocationRequest(run_id = "r-1", region = "europe-west4,us-central2", spot = True, user = USER)
    assert request.regions == ("europe-west4", "us-central2")
    assert request.in_region("europe-west4-b")
    assert request.in_region("us-central2-b")
    assert not request.in_region("us-south1-a")


def test_no_region_means_unrestricted() -> None:
    request = AllocationRequest(run_id = "r-1", spot = True, user = USER)
    assert request.regions == ()
    assert request.in_region("us-west1-c")


def test_a_single_region_still_works() -> None:
    request = AllocationRequest(run_id = "r-1", region = "europe-west4", spot = True, user = USER)
    assert request.regions == ("europe-west4",)
    assert request.in_region("europe-west4-a")
    assert not request.in_region("us-central2-b")


# --- The certificate probe's shell ---------------------------------------------------
# Exercised against a stubbed pgrep rather than a pod: the failure this pins cost every
# reuse attempt in a launch session, and it is invisible to reading the Python.


def _probe_fields(result: subprocess.CompletedProcess) -> dict[str, str]:
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if line.startswith(("PYS=", "CERT=")))


def _run_probe(tmp_path, pgrep_stdout: str, pgrep_exit: int, run_id: str = "run-abc12345") -> dict[str, str]:
    """Run the real probe command under sh with pgrep stubbed, and parse what it printed."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "pgrep"
    stub.write_text(f"#!/bin/sh\nprintf '{pgrep_stdout}'\nexit {pgrep_exit}\n")
    stub.chmod(0o755)
    result = subprocess.run(
        ["sh", "-c", certificate.probe_command(run_id)],
        capture_output = True,
        text = True,
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)},
        check = False,
    )
    return _probe_fields(result)


def test_an_idle_pod_is_claimable(tmp_path) -> None:
    """`pgrep -c` prints its count AND exits non-zero when that count is zero.

    An `|| echo 0` fallback therefore fired as well, making pys "0\\n0" -- which is not
    equal to "0", so the probe reported the pod busy. Every idle pod read as BUSY, reuse
    could never succeed, and a reclaim was aimed at pods doing nothing wrong.
    """
    fields = _run_probe(tmp_path, pgrep_stdout = "0\\n", pgrep_exit = 1)
    assert fields["PYS"].strip() == "0"
    assert fields["CERT"] == "run-abc12345"


def test_a_pod_running_python_is_not_claimed(tmp_path) -> None:
    fields = _run_probe(tmp_path, pgrep_stdout = "3\\n", pgrep_exit = 0)
    assert fields["PYS"].strip() == "3"
    assert fields["CERT"] == ""
    assert not (tmp_path / "tpu_run_id").exists()


def test_an_existing_certificate_is_never_overwritten(tmp_path) -> None:
    (tmp_path / "tpu_run_id").write_text("someone-elses-run\n")
    fields = _run_probe(tmp_path, pgrep_stdout = "0\\n", pgrep_exit = 1)
    assert fields["CERT"].strip() == "someone-elses-run"
    assert (tmp_path / "tpu_run_id").read_text().strip() == "someone-elses-run"


def _run_accelerator_probe(tmp_path, lsof_stdout: str, run_id: str = "run-abc12345") -> dict[str, str]:
    """Run the accelerator-holder variant of the probe with `sudo lsof` and pgrep stubbed.

    pgrep always reports python processes, so a claim can only come from the device check.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("sudo", f"printf '{lsof_stdout}'\n"), ("pgrep", "printf '97\\n'\n")):
        stub = bin_dir / name
        stub.write_text(f"#!/bin/sh\n{body}")
        stub.chmod(0o755)
    result = subprocess.run(
        ["sh", "-c", certificate.probe_command(run_id, count_accelerator_holders = True)],
        capture_output = True,
        text = True,
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path)},
        check = False,
    )
    return _probe_fields(result)


def test_python_services_off_the_accelerator_do_not_block_the_accelerator_probe(tmp_path) -> None:
    """A reserved pod hosting python services that never open a TPU device is claimable."""
    fields = _run_accelerator_probe(tmp_path, lsof_stdout = "")
    assert fields["PYS"].strip() == "0"
    assert fields["CERT"] == "run-abc12345"


def test_a_held_accelerator_blocks_the_accelerator_probe(tmp_path) -> None:
    lsof_stdout = "COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\\npython 7 u 3u CHR 1,2 0t0 9 /dev/accel0\\n"
    fields = _run_accelerator_probe(tmp_path, lsof_stdout = lsof_stdout)
    assert fields["PYS"].strip() == "1"
    assert fields["CERT"] == ""
    assert not (tmp_path / "tpu_run_id").exists()


def test_the_accelerator_busy_check_needs_a_named_pod() -> None:
    from tpu_helper import manager

    request = AllocationRequest(
        run_id = "r-1", tpu_type = "v4-64", spot = True, accelerator_busy_check = True, user = USER
    )
    with pytest.raises(ValueError, match = "--tpu-name"):
        manager.acquire(request)


# --- Reclaiming ---------------------------------------------------------------------------


def test_a_certificate_holder_is_never_reclaimed() -> None:
    """Between a claim and its job starting, a pod runs no python for several minutes.

    Judging by processes alone read that as idle and took the pod from the run setting up
    on it, deleting its certificate and writing another.
    """
    held = certificate.PodProbe(state = certificate.PodState.BUSY, certificate = "someone-elses-run")
    assert not may_reclaim(held, owned = True, reclaim_owned = True)


def test_stale_processes_with_no_certificate_may_be_reclaimed() -> None:
    stale = certificate.PodProbe(state = certificate.PodState.BUSY, python_processes = 3)
    assert may_reclaim(stale, owned = True, reclaim_owned = True)
    # Ownership still gates it: never kill work on a pod that is not ours.
    assert not may_reclaim(stale, owned = False, reclaim_owned = True)
    assert not may_reclaim(stale, owned = True, reclaim_owned = False)


def test_an_unreachable_pod_is_never_reclaimed() -> None:
    unreachable = certificate.PodProbe(state = certificate.PodState.UNREACHABLE)
    assert not may_reclaim(unreachable, owned = True, reclaim_owned = True)


# --- PodFilter ----------------------------------------------------------------------------


def _filter(**kwargs) -> PodFilter:
    kwargs.setdefault("resource_owner", OWNER)
    return PodFilter.parse(**kwargs)


def test_the_filter_rejects_a_foreign_pod_of_the_wrong_shape() -> None:
    """Both halves of the failure that put a v5e/v6e launch on a colleague's v4."""
    f = _filter(tpu_type = "v5e-64,v6e-32", only_my_pods = True)
    assert "not this user's pod" in f.rejects(name = "v4-bob-spot-64-0", zone = "us-central2-b")
    # Even our own pod of an unasked-for shape is refused.
    assert "families" in f.rejects(name = "v4-alice-spot-64-0", zone = "us-central2-b")
    assert f.rejects(name = "v5e-alice-spot-64-0", zone = "europe-west4-b") is None


def test_a_reported_accelerator_beats_the_name() -> None:
    """A name is a guess; what the pod reports is authoritative."""
    f = _filter(tpu_type = "v5e-64")
    assert f.rejects(name = "v5e-alice-spot-64-0", zone = "europe-west4-b", accelerator_type = "v5litepod-64") is None
    assert "accelerator" in f.rejects(
        name = "v5e-alice-spot-64-0", zone = "europe-west4-b", accelerator_type = "v5litepod-256"
    )


def test_zone_region_and_continent_filters() -> None:
    assert _filter(zone = "europe-west4-a").rejects(name = "p", zone = "europe-west4-b") is not None
    assert _filter(zone = "europe-west4-a").rejects(name = "p", zone = "europe-west4-a") is None
    assert _filter(region = "europe-west4").rejects(name = "p", zone = "us-central2-b") is not None
    assert _filter(continent = "eu").rejects(name = "p", zone = "us-central2-b") is not None
    assert _filter(continent = "eu").rejects(name = "p", zone = "europe-west4-c") is None
    assert _filter(continent = "us,eu").rejects(name = "p", zone = "us-west1-a") is None


def test_an_empty_filter_accepts_everything() -> None:
    assert _filter().rejects(name = "anything", zone = "us-west1-a") is None
    assert _filter().describe() == "unrestricted"


def test_the_resume_sweep_drops_only_the_shape() -> None:
    """A relaunched launcher does not know which shape won, but still must not stray."""
    f = _filter(tpu_type = "v5e-64", region = "europe-west4", only_my_pods = True).without_types()
    assert f.rejects(name = "v6e-alice-spot-32-0", zone = "europe-west4-a") is None
    assert f.rejects(name = "v6e-bob-spot-32-0", zone = "europe-west4-a") is not None
    assert f.rejects(name = "v6e-alice-spot-32-0", zone = "us-west1-a") is not None


def test_a_reserved_launch_keeps_its_named_pod_across_retries() -> None:
    """A reserved pod does not disappear, so a retry must not go looking elsewhere.

    Dropping the name sent the retry to _find_idle_pod, which matched the family prefix
    and took a colleague's v4 for a launch pinned to one pod.
    """
    reserved = _launch("python train.py", tpu_name = "v4-64-0", tpu_type = "v4-64")
    assert reserved.tpu_name_for_attempt(0) == "v4-64-0"
    assert reserved.tpu_name_for_attempt(3) == "v4-64-0"

    spot = _launch("python train.py", tpu_name = "v4-64-0", tpu_type = "v4-64", spot = True)
    assert spot.tpu_name_for_attempt(0) == "v4-64-0"
    assert spot.tpu_name_for_attempt(1) is None


# ---------------------------------------------------------------------------------------
# The spot race honours the same placement restriction as the reuse pass.
# ---------------------------------------------------------------------------------------


def test_race_keeps_only_zones_the_launch_allows(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--zone`` narrowed the reuse pass but not the race, which once put a launch pinned
    to one zone on a pod on another continent with no filer."""
    from tpu_helper import manager

    quota_zones = ("europe-west4-b", "us-east1-d", "europe-west4-a", "us-west1-c")
    monkeypatch.setattr(manager, "spot_race_configs", lambda *_, **__: tuple(_pod(z) for z in quota_zones))

    def request(**kwargs) -> AllocationRequest:
        return AllocationRequest(run_id = "r-1", tpu_type = "v5e-64", spot = True, user = USER, **kwargs)

    assert [c.zone for c in manager.race_zone_configs("v5e-64", request(zone = "europe-west4-a"))] == [
        "europe-west4-a"
    ]
    assert [c.zone for c in manager.race_zone_configs("v5e-64", request(continent = "eu"))] == [
        "europe-west4-b",
        "europe-west4-a",
    ]
    assert [c.zone for c in manager.race_zone_configs("v5e-64", request())] == list(quota_zones)
    with pytest.raises(RuntimeError, match = "placement restriction"):
        manager.race_zone_configs("v5e-64", request(zone = "us-central2-b"))


def test_skip_spot_quota_lookup_races_the_given_zones(monkeypatch: pytest.MonkeyPatch) -> None:
    """The quota lookup can be unavailable to the launcher's identity, so it must not run at all."""
    from tpu_helper import config as tpu_config
    from tpu_helper import manager

    def _fail(*_, **__):
        raise AssertionError("quota or discovery was queried")

    monkeypatch.setattr(tpu_config.quota, "spot_quota_zones", _fail)
    monkeypatch.setattr(tpu_config.discovery, "list_all_tpus", _fail)

    request = AllocationRequest(
        run_id = "r-1",
        tpu_type = "v5e-64",
        spot = True,
        user = USER,
        zone = "europe-west4-b,europe-west4-a",
        skip_spot_quota_lookup = True,
    )
    configs = manager.race_zone_configs("v5e-64", request)
    assert [c.zone for c in configs] == ["europe-west4-b", "europe-west4-a"]
    assert all(c.is_spot for c in configs)

    without_zone = AllocationRequest(
        run_id = "r-1", tpu_type = "v5e-64", spot = True, user = USER, skip_spot_quota_lookup = True
    )
    with pytest.raises(ValueError, match = "requires --zone"):
        manager.race_zone_configs("v5e-64", without_zone)


@pytest.mark.parametrize(
    ("tpu_type", "expected_workers"),
    [("v5e-4", 1), ("v5e-8", 1), ("v5e-16", 4), ("v5e-64", 16), ("v6e-8", 1), ("v6e-32", 8), ("v4-64", 8)],
)
def test_worker_count_treats_slices_up_to_eight_chips_as_one_host(tpu_type: str, expected_workers: int) -> None:
    assert get_worker_count(tpu_type) == expected_workers


# --- Preempted-resource cleanup -----------------------------------------------------------


def _stub_cleanup(monkeypatch: pytest.MonkeyPatch, pods, queued_by_zone: dict[str, list[dict]]):
    from tpu_helper import manager

    deleted_vms: list[str] = []
    deleted_queued: list[str] = []
    monkeypatch.setattr(manager.discovery, "list_all_tpus", lambda project: pods)
    monkeypatch.setattr(manager, "list_queued_resources", lambda zone, project, filter_expr: queued_by_zone[zone])
    monkeypatch.setattr(manager, "delete_tpu_vm", lambda name, zone, project: deleted_vms.append(name))
    monkeypatch.setattr(manager, "delete_queued_resource", lambda name, zone, project: deleted_queued.append(name))
    return deleted_vms, deleted_queued


def test_cleanup_preempted_only_touches_this_owners_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    from tpu_helper import manager

    pods = (
        discovery.DiscoveredPod(name = "v5e-alice-spot-16-abc12345-0", zone = "europe-west4-b", state = "PREEMPTED"),
        discovery.DiscoveredPod(name = "v5e-bob-spot-16-9", zone = "europe-west4-b", state = "PREEMPTED"),
        discovery.DiscoveredPod(name = "v5e-carol-spot-16-21", zone = "europe-west4-b", state = "READY"),
    )
    queued = {
        "europe-west4-b": [
            {"name": "projects/p/locations/europe-west4-b/queuedResources/v5e-alice-spot-16-abc12345-1"},
            {"name": "projects/p/locations/europe-west4-b/queuedResources/v5e-carol-spot-16-21"},
            {"name": "projects/p/locations/europe-west4-b/queuedResources/team-spot-v5e-32-queued-1-head"},
        ]
    }
    deleted_vms, deleted_queued = _stub_cleanup(monkeypatch, pods, queued)

    manager.cleanup_preempted("v5e-16", project = "p", resource_owner = OWNER)

    assert deleted_vms == ["v5e-alice-spot-16-abc12345-0"]
    assert deleted_queued == ["v5e-alice-spot-16-abc12345-1"]


def test_cleanup_preempted_honours_a_multi_region_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A comma-separated --region used to match no zone, so nothing was ever cleaned up."""
    from tpu_helper import manager

    pods = (
        discovery.DiscoveredPod(name = "v5e-alice-spot-16-a-0", zone = "europe-west4-b", state = "PREEMPTED"),
        discovery.DiscoveredPod(name = "v5e-alice-spot-16-a-1", zone = "us-central2-b", state = "PREEMPTED"),
        discovery.DiscoveredPod(name = "v5e-alice-spot-16-a-2", zone = "us-west1-c", state = "PREEMPTED"),
    )
    queued = {"europe-west4-b": [], "us-central2-b": [], "us-west1-c": []}
    deleted_vms, _ = _stub_cleanup(monkeypatch, pods, queued)

    manager.cleanup_preempted("v5e-16", project = "p", resource_owner = OWNER, region = "europe-west4,us-central2")

    assert deleted_vms == ["v5e-alice-spot-16-a-0", "v5e-alice-spot-16-a-1"]


def test_cleanup_preempted_requires_an_owner() -> None:
    from tpu_helper import manager

    with pytest.raises(ValueError, match = "resource_owner"):
        manager.cleanup_preempted("v5e-16", project = "p", resource_owner = "")


@pytest.mark.parametrize(
    ("state", "requeued"),
    [("FAILED", True), ("SUSPENDED", True), (None, True), ("PROVISIONING", False), ("ACTIVE", False)],
)
def test_requeue_resubmits_dead_queued_resources(monkeypatch: pytest.MonkeyPatch, *, state, requeued: bool) -> None:
    from tpu_helper import manager

    queued = None if state is None else {"state": {"state": state}}
    calls: list[str] = []
    monkeypatch.setattr(manager, "describe_queued_resource", lambda name, zone, project: queued)
    monkeypatch.setattr(manager, "delete_queued_resource", lambda name, zone, project: calls.append("delete"))
    monkeypatch.setattr(manager, "create_tpu", lambda config, tpu_name: calls.append("create"))
    # _requeue_failed reads only zone and project; create_tpu (which needs the rest) is patched out.
    config = types.SimpleNamespace(zone = "europe-west4-b", project = "p")

    assert manager._requeue_failed("v5e-alice-spot-64-abc12345-0", config) is requeued
    expected = [] if not requeued else (["create"] if state is None else ["delete", "create"])
    assert calls == expected


def test_a_registry_bucket_is_used_for_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A region the user maps to a non-conforming bucket must write there, not to the canonical name."""
    from tpu_helper import buckets as buckets_module
    from tpu_helper import config as tpu_config

    tpu_config.register_user(
        "dave", resource_owner = "dave", remote_home = "/home/dave", gcs_buckets_by_region = {"europe-west4": "team-shared-eu"}
    )
    asked: list[str | None] = []

    def fake_ensure(region, *, resource_owner, bucket = None):
        asked.append(bucket)
        return bucket

    monkeypatch.setattr(buckets_module, "ensure_regional_bucket", fake_ensure)
    pod = dataclasses.replace(_pod("europe-west4-a"), user_key = "dave", user = get_tpu_user("dave"))
    resolved = LaunchConfig(command = "python train.py --checkpoint-dir gs://x/ckpt", user = "dave").resolve(pod)
    assert asked == ["team-shared-eu"]
    assert "--checkpoint-dir gs://team-shared-eu/ckpt" in resolved.command
