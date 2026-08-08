# tpu_helper

Allocate, set up and babysit Google Cloud TPU pods — including racing spot capacity across
every zone that can actually serve it.

The premise is that a TPU pod describes itself. Zone, NFS, accelerator and runtime are not
configured anywhere; they are read from GCP at launch time. The only values that must be
declared are the ones you have to supply in order to *create* a pod that does not exist yet.

## What it does

```
run_on_tpu.py --tpu-type v5e-64 --spot --command "python train.py ..."
   │
   ├─ reuse    an idle pod you own, in any zone            (Cloud Asset Inventory)
   ├─ reclaim  a busy pod you own running stale processes  (never one running your work)
   └─ race     one queued resource per eligible zone, keep the first READY and
               HEALTHY pod, delete the losers
   │
   ├─ localize GCS paths for the region the pod landed in
   ├─ adjust   flags the pod's shape constrains, such as the FSDP mesh axis
   ├─ set up   NFS mount, or per-worker local-disk environment
   ├─ sync     code (one worker on NFS, all workers without)
   └─ run      with an RSS guard, preemption retry, and a completion marker
```

## Install

```bash
pip install -e .
```

Requires the `gcloud` CLI, authenticated (`gcloud auth login`) with access to the TPU,
Cloud Quotas, Cloud Asset Inventory, Filestore and Cloud Storage APIs.

## Usage

```bash
# Spot: race for capacity, retry through preemptions
python scripts/run_on_tpu.py \
    --tpu-type v5e-64 --spot --retry-on-preemption \
    --done-marker gs://my-bucket/markers/run-1 \
    --command "python train.py --resume"

# A specific pod that already exists (it describes itself; errors if absent)
python scripts/run_on_tpu.py --tpu-name v5e-mine-64-0 --tpu-type v5e-64 \
    --command "python train.py"

# Under SLURM, so the launcher outlives your login session
sbatch scripts/launch_preemptible.sh --tpu-type v6e-32 \
    --done-marker gs://my-bucket/markers/run-1 --command "python train.py --resume"
```

## Discovered vs declared

Nothing in the left column appears in this repo. Change a quota grant or add a Filestore
and the next launch picks it up with no code change.

| Discovered | Source |
| ---------- | ------ |
| candidate zones | Cloud Quotas, kept only where a zone has an explicit per-zone override or currently holds a TPU |
| where a pod is | Cloud Asset Inventory — one call covers every location |
| accelerator, runtime | `gcloud compute tpus tpu-vm describe` |
| NFS server and mount | Filestore instances in the pod's **region**, disambiguated against a live pod's mount table |
| write bucket | derived from the winning zone's region, created on demand |

| Declared | Where | Why it cannot be discovered |
| -------- | ----- | --------------------------- |
| `runtime_version` | `config.TPU_FAMILY_SPECS` | An input to creating the pod. The wrong one boots and then cannot run the job. |
| accelerator naming | `config.accelerator_type_for` | v5e alone renames `v5e-64` to `v5litepod-64`. |
| `host_ram_gb` | `config.TPU_FAMILY_SPECS` | The RSS ceiling is per-family and no API reports it. |
| quota metric ID | `quota.SPOT_QUOTA_IDS` | Which metric governs a family. The limits behind it are live. |

## Configure it

Nothing about a deployment is baked in. Three environment variables and a user registry:

```bash
export TPU_HELPER_PROJECT=my-gcp-project
export TPU_HELPER_USER=alice
export TPU_HELPER_USERS_FILE=~/.config/tpu_helper/users.json
```

```json
{
  "alice": {
    "resource_owner": "alice",
    "remote_home": "/home/alice",
    "nfs_directory": "alice",
    "gcs_buckets_by_region": {"europe-west4": "alice-euw4"}
  }
}
```

Or register programmatically:

```python
from tpu_helper.config import register_user
register_user("alice", resource_owner="alice", remote_home="/home/alice")
```

`resource_owner` is what appears in pod names (`v5e-alice-spot-64-0`) and gates both reuse
and reclamation, so it must be unique per person on a shared project. Regions absent from
`gcs_buckets_by_region` resolve to `<resource_owner>-<region abbreviation>` and are created
on demand, so only non-conforming bucket names need listing.

Optional:

| Variable | Effect |
| -------- | ------ |
| `TPU_HELPER_SSH_USER` | prefix `<user>@` on ssh, for a workstation whose local user differs from the pod's |
| `TPU_HELPER_REPO_DIR` | repo the SLURM wrapper cds into; defaults to the wrapper's parent |
| `TPU_HELPER_VENV` | virtualenv the SLURM wrapper sources; skipped if unset |

Large read-only assets a job needs on a pod without shared storage are copied per worker:

```bash
--stage-files "gs://my-bucket/weights.npz=~/.cache/my_model/weights.npz"
```

## Design notes

Most of these exist because the failure they prevent is slow and looks unrelated.

**A failed API call is not a fact.** An expired credential makes `gcloud describe` return
nothing, which is indistinguishable from a deleted pod unless you check the exit code.
The same shape appears in `is_tpu_available`: an ssh that fails produces empty stdout,
which would read as "no python running" and mark an unreachable pod as idle. Both are
checked explicitly.

**Every gcloud call is bounded.** `gcloud ssh` retries internally and will sit on an
unreachable or already-deleted pod indefinitely. Without a ceiling a launcher wedges with
no output and no error — observed at eleven minutes before the timeout existed.

**Readiness is state, not reachability.** `_is_tpu_usable` reads state and health from the
API and stops there. An ssh probe was tried and removed: it is precisely what hangs when a
pod is deleted underneath the launcher, and READY/HEALTHY is the condition that matters.
The reuse path applies the same bar, having previously used a weaker one and adopted pods
that failed later during sync.

**NFS is region-scoped, not zone-scoped.** A region can hold several Filestore instances
and a pod may mount one from a neighbouring zone. Matching on zone picks the wrong share;
the pod boots and fails much later. Ties are broken by reading a live pod's mount table,
and an unresolvable tie raises rather than guessing.

**Quota over-reports.** A project-wide default grant covers dozens of zones that have
never served capacity. Racing all of them creates queued resources that wait forever, so a
zone qualifies only if it has an explicit quota override or currently holds a TPU.

**Race candidates are keyed by zone.** TPU names are per-zone, so every empty zone yields
the same next-free name; keying by name silently collapses the race to one candidate. This
bug existed twice — once when building the candidate set, once in the poll loop — and the
second copy meant a pod that came up READY was never examined. Names take the highest
existing index plus one, so a deleted pod's number is never reused.

**A pod's shape constrains its flags.** The physical mesh is `[4, hosts, 1]`, four chips
per host, and an FSDP axis is only assignable if it is a product of a subset of those
sizes. A config written for a sixteen-host v5e fails on a v6e-32 with `Failed to find
assignment for logical_axis_index 1 of size 16`. The host count is always an axis, so it
is used when the command does not pin the value.

**apt is masked, not stopped.** `unattended-upgrades` holds the dpkg lock on a fresh VM,
and its timers restart it between a kill and an install — which surfaces as `apt` exit 100
several minutes into setup. The services are masked and the lock files cleared first.

**Two create failures mean opposite things.** `code 8` ("no more capacity") is a stockout —
the queued resource waits and the zone stays in. `code 429` ("quota exceeded") is a
ceiling that retrying never clears, so the zone is dropped for the rest of that race.

**Reclamation never touches your own work.** A busy pod is taken back only if its name
carries your owner *and* its processes belong to someone else. Ownership that cannot be
determined counts as yours.

**The RSS guard does not retry.** A worker over `host_ram_gb x 0.95` is about to be
OOM-killed and will drop the JAX coordinator; relaunching reproduces it. It kills,
reports, and stops.

**Completion is a marker, not a checkpoint.** The launcher appends
`&& gcloud storage cp /dev/null <marker>` to your command, so only success records
completion. A fresh launcher seeing the marker returns 0 and deletes it — a one-shot
handshake that cannot go stale, and one that keeps this usable for non-training jobs.

## Storage

Spot allocation can place a pod in any eligible zone, so `buckets.localize_command`
rewrites the command's GCS prefixes for wherever it landed:

| URI | Action |
| --- | ------ |
| already in the destination bucket | untouched |
| a training command's declared write flag | rewrite, no copy |
| a training read on the same continent | untouched — inter-region reads are cheap |
| a training read on another continent | rewrite only if a replica exists, else raise |
| any other command: object, or dir with `commit_success.txt` | copy wholesale |
| anything else | raise |

Same-region writes are free, inter-region is $0.02/GiB, cross-continent $0.05/GiB. At
43 GB a checkpoint, a cross-region save costs about $0.86.

## Layout

```
tpu_helper/
  config.py      resolution: resolve_from_pod (exists) / spot_race_configs (does not)
  discovery.py   Asset Inventory, describe, Filestore, mount probe
  quota.py       live spot quota per family
  manager.py     reuse, reclaim, race, cleanup; TPUAllocation
  buckets.py     regional write buckets and command localization
  setup.py       NFS mount or local-disk setup
  code_sync.py   rsync, per-worker fan-out, uv envs, weight staging
  job.py         start and monitor a remote job
  gcloud.py      thin gcloud wrappers
  slack.py       notifications
scripts/
  run_on_tpu.py           the launcher
  launch_preemptible.sh   SLURM wrapper holding an allocation
```

## Status

Exercised against live GCP: allocation (reuse, reclaim and a race across four zones),
discovery, storage localization, and the local-disk path through to a training job
stepping on a v6e in us-east1. Most of the design notes above record a failure seen on a
real launch rather than one reasoned about in advance.

Less travelled: reserved (non-spot) launches, and cross-continent read redirection, which
refuses rather than copying and so has only been observed refusing.
