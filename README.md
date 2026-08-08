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
   └─ race     one queued resource per eligible zone, keep the first that is
               READY *and* answers ssh on every worker, delete the losers
   │
   ├─ localize GCS paths for the region the pod landed in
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
| candidate zones | Cloud Quotas API, filtered to zones with an explicit override or a live TPU |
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

## Configure this for your project

These carry the values of the deployment it was extracted from. Change them before use:

| What | Where |
| ---- | ----- |
| GCP project | `config.DEFAULT_PROJECT` |
| users: resource-name owner, remote home, per-region buckets | `config.TPU_USERS` |
| default user | `config.DEFAULT_TPU_USER` |
| continents pods may run on | `quota.ALLOWED_CONTINENT_PREFIXES` |
| project id fallbacks | `gcloud.py`, `manager.py` |
| gemma-helper sync/install (specific to the source project) | `scripts/run_on_tpu.py` |
| validation-cache chmod path | `setup.fix_val_cache_permissions` |
| NFS-relative uv root (`<mount>/<user>/uv`) | `code_sync.install_deps` |
| PaliGemma weight staging URI | `scripts/run_on_tpu.PALIGEMMA_WEIGHTS_URI` |

Bucket names follow `<resource_owner>-<region abbreviation>`, where europe-west4 becomes
`euw4` and us-east1 becomes `use1` (`config.region_abbreviation`).

## Design notes

Most of these exist because the failure they prevent is slow and looks unrelated.

**A failed API call is not a fact.** An expired credential makes `gcloud describe` return
nothing, which is indistinguishable from a deleted pod unless you check the exit code.
The same shape appears in `is_tpu_available`: an ssh that fails produces empty stdout,
which would read as "no python running" and mark an unreachable pod as idle. Both are
checked explicitly.

**NFS is region-scoped, not zone-scoped.** A region can hold several Filestore instances
and a pod may mount one from a neighbouring zone. Matching on zone picks the wrong share;
the pod boots and fails much later. Ties are broken by reading a live pod's mount table,
and an unresolvable tie raises rather than guessing.

**Quota over-reports.** A project-wide default grant covers dozens of zones that have
never served capacity. Racing all of them creates queued resources that wait forever, so a
zone qualifies only if it has an explicit quota override or currently holds a TPU.

**Race candidates are keyed by zone.** TPU names are per-zone, so every empty zone yields
the same next-free name; keying by name silently collapses the race to one candidate.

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

Extracted from a working setup; the allocation, discovery and storage paths have been
exercised against live GCP. The local-disk (no-NFS) path is newer and less travelled.
