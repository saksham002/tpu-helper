"""Shared fixtures: one fake user, so nothing depends on the caller's environment."""

import pytest

from tpu_helper import config

USER = "alice"
OWNER = "alice"

config.register_user(
    USER,
    resource_owner = OWNER,
    remote_home = "/home/alice",
    gcs_buckets_by_region = {"europe-west4": "alice-euw4", "us-central2": "alice-usc2"},
)


@pytest.fixture
def hub_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployment with one shared-read bucket per continent."""
    monkeypatch.setenv("TPU_HELPER_HUB_REGIONS", "us=us-central2,eu=europe-west4")


@pytest.fixture(autouse = True)
def no_hub_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests opt into a hub explicitly; the caller's own setting must not leak in."""
    monkeypatch.delenv("TPU_HELPER_HUB_REGIONS", raising = False)
