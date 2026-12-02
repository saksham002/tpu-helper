# tpu_helper

Allocate, set up and babysit Google Cloud TPU pods — including racing spot capacity across
every zone that can actually serve it.

The premise is that a TPU pod describes itself. Zone, NFS, accelerator and runtime are not
configured anywhere; they are read from GCP at launch time. The only values that must be
declared are the ones you have to supply in order to *create* a pod that does not exist yet.

## What it does

```
run_on_tpu.py --tpu-type v5e-64,v6e-32 --spot --command "python train.py ..."
   │
   ├─ done?    a completion marker from an earlier launch makes this one a no-op
   ├─ resume   a pod anywhere already carrying this run's certificate: attach to it
   ├─ reuse    an idle pod of an accepted shape, in any allowed zone, claimed atomically
   ├─ reclaim  a pod you own running stale processes  (never one holding a certificate)
   └─ race     one queued resource per eligible zone and shape, keep the first READY
               and HEALTHY pod, delete the losers
   │
   ├─ claim    write the run certificate before anything else touches the pod
   ├─ localize GCS paths for the region the pod landed in, NFS paths for a pod without one
   ├─ carry    the newest committed checkpoint from wherever the last attempt wrote
   ├─ set up   NFS mount, or per-worker local-disk environment
   ├─ stage    per-worker files and pre-filled directories, from the pod's own continent
   ├─ sync     code (one worker on NFS, all workers without), build the uv environment
   └─ run      with preemption retry, progress milestones, and a completion marker
```

## Install

```bash
pip install -e .
```

Requires the `gcloud` CLI, authenticated (`gcloud auth login`) with access to the TPU,
Cloud Asset Inventory, Filestore and Cloud Storage APIs, and Cloud Quotas unless every
race names its zones (`--skip-spot-quota-lookup`).

## Usage

Run the launcher from the root of the project it should sync (or pass `--local-code-dir`):

```bash
cd ~/my-project

# Spot: race for capacity, retry through preemptions, carry checkpoints between regions
python /path/to/tpu_helper/scripts/run_on_tpu.py \
    --tpu-type v5e-64,v6e-32 --spot --retry-on-preemption \
    --done-marker gs://my-bucket/markers/run-1 \
    --checkpoint-root gs://my-bucket/ckpt/run-1 \
    --command "python train.py --resume --checkpoint-dir gs://my-bucket/ckpt/run-1"

# A specific pod that already exists (it describes itself; errors if absent or busy)
python /path/to/tpu_helper/scripts/run_on_tpu.py --tpu-name v5e-mine-64-0 --tpu-type v5e-64 \
    --command "python train.py"

# Under SLURM, so the launcher outlives your login session
sbatch /path/to/tpu_helper/scripts/launch_preemptible.sh --tpu-type v6e-32 \
    --done-marker gs://my-bucket/markers/run-1 --command "python train.py --resume"
```

Every option is listed by `python scripts/run_on_tpu.py --help`.

## Discovered vs declared

Nothing in the left column appears in this repo. Change a quota grant or add a Filestore
and the next launch picks it up with no code change.

| Discovered | Source |
| ---------- | ------ |
| candidate zones | Cloud Quotas: every US/EU zone whose grant fits the shape, known-good zones first |
| where a pod is | Cloud Asset Inventory — one call covers every location |
| accelerator, runtime, spot or reserved | `gcloud compute tpus tpu-vm describe` |
| NFS server and mount | Filestore instances in the pod's **region**, disambiguated against a live pod's mount table |
| write bucket | derived from the winning zone's region, created on demand |

| Declared | Where | Why it cannot be discovered |
| -------- | ----- | --------------------------- |
| runtime version | `config.FAMILY_RUNTIME_VERSIONS` | An input to creating the pod. The wrong one boots and then cannot run the job. |
| accelerator naming | `config.accelerator_type_for` | v5e alone renames `v5e-64` to `v5litepod-64`. |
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

`resource_owner` is what appears in pod names (`v5e-alice-spot-64-<run token>-0`) and gates
reuse, reclamation and preempted-resource cleanup, so it must be unique per person on a
shared project. Regions absent from `gcs_buckets_by_region` resolve to
`<resource_owner>-<region abbreviation>` and are created on demand, so only non-conforming
bucket names need listing; a listed name is used for that region's writes too.

Optional:

| Variable | Effect |
| -------- | ------ |
| `TPU_HELPER_HUB_REGIONS` | `us=us-central2,eu=europe-west4`: the region whose bucket is each continent's shared-read hub. Unset means no hub |
| `TPU_HELPER_NFS_MOUNT_PATH` | where a filer is mounted on a pod that has not mounted one yet; default `/mnt/nfs` |
| `TPU_HELPER_SPOT_TPU_TYPES` | shapes an untyped spot launch races; default `v4-64,v5e-64,v6e-32` |
| `TPU_HELPER_SSH_USER` | prefix `<user>@` on ssh, for a workstation whose local user differs from the pod's |
| `TPU_HELPER_REAUTH_ACCOUNT` | account named in the re-authentication command sent when credentials expire |
| `SLACK_BOT_TOKEN` + `SLACK_USER_ID`, or `SLACK_WEBHOOK_URL` | notifications by DM or webhook (`--slack-webhook-url` also works) |
| `TPU_HELPER_REPO_DIR` | project the SLURM wrapper cds into and syncs; defaults to the submit directory |
| `TPU_HELPER_VENV` | virtualenv activate script the SLURM wrapper sources; skipped if unset |

Slack is told when a job starts, completes or fails, when a pod is preempted, when a
`--progress-pattern` milestone is crossed, and when gcloud credentials expire.

## Launch options

The command is parsed once into located GCS URIs and absolute paths; every rewrite below
is a splice at a known offset, never a search-and-replace.

**Where it may run.** `--region`, `--zone` and `--continent` each take a comma-separated
list and restrict every acquisition path — resume, reuse, the race and preempted-resource
cleanup — through one filter that logs why each pod was skipped. `--only-my-pods` refuses
pods without your `resource_owner`. `--tpu-type` takes several shapes for a spot launch;
they race concurrently and the first usable pod of any of them wins. `--max-race-zones`
caps how many queued resources one race opens. `--skip-spot-quota-lookup` races exactly the
`--zone` list without calling Cloud Quotas, so a launcher can run under an identity that
lacks that API (a VM service account, say).

**What it reads and writes.** Values of `--write-flags` (default `--checkpoint-dir
--output-dir`) are outputs. A flag whose name matches `--shared-read-flag-pattern` (default:
contains `data` or `store`, ends in `dir`) is a shared read, resolved to the continent hub.
Any other GCS URI is a read.

**Run identity.** The run id is the command with bucket names masked, hashed with the user.
It is written to `~/tpu_run_id` on the pod, and a relaunched launcher that finds its own id
on a pod re-attaches to that job instead of starting a second copy. `--run-name` fixes the
identity when a relaunch edits its arguments.

**Checkpoints across regions.** `--checkpoint-root` names the GCS directory holding this
run's committed steps (`<root>/<step>/commit_success.txt`). On every attempt the newest
committed step is carried from where the previous attempt wrote (or, on the first, from
`--carry-checkpoints-from`) into the bucket this pod writes to. `--carry-subdirs` carries
subdirectories that hold checkpoints of their own; `--carry-root-files` carries files beside
the steps that a resume reads back. Crossing continents is refused, with the size and cost
in the log, unless `--allow-cross-continent-checkpoint-transfer` is passed.

**Files and directories on every worker.** `--stage-files SOURCE=~/dest` copies a file to
every worker unless already there. `--prefill-dirs SOURCE.tgz=TARGET` replaces TARGET on
every worker, after setup and before the job, with the single directory packed in the
tarball; TARGET is a path or the name of a command flag (`--cache-dir`) whose value is the
path, and a launch whose command lacks that flag is refused before any pod is acquired. A
target on the shared filer is filled once. For both, a SOURCE without `gs://` is
bucket-relative and resolves to the pod's continent hub (or its regional bucket without a
hub), so each pod reads its own continent's copy.

**Environment.** `--install-command` (default `uv sync`) builds the venv when absent or
with `--install-deps`. `--extra-sync-dirs` syncs further local checkouts beside the working
directory, and `--setup-command` runs on every launch after sync with the venv active — for
example `uv pip install -e ../my-lib --no-deps`. `--host-packages` are apt-installed when a
pod is first set up, and `--nfs-writable-subdirs` are created world-writable under your NFS
root. `--mesh-flag` (default `--fsdp-devices`, empty to disable) is set to the host count on
v6e pods.

**Around the job.** `--done-marker`, `--post-launch-hook`, `--endpoint-file` and
`--progress-pattern` are described under Design notes and in `--help`.

## Design notes

Most of these exist because the failure they prevent is slow and looks unrelated.

**One certificate is the only occupancy signal.** `~/tpu_run_id` holds the id of the run
on a pod. A launcher claims it with `noclobber` in the same ssh round trip that reads it and
counts python processes, so two launchers sweeping at once cannot both win. It is claimed
the moment a pod is assigned — before localization, setup and sync, which take minutes with
no python running — and released by the job's own EXIT trap and again by the launcher.
There is no staleness timeout: a certificate that outlives its run is cleared by the next
launcher that finds the pod otherwise idle.

**Reclamation never takes a pod mid-setup.** A pod carrying a certificate is held by a live
launcher even when it runs no python, so only an uncertificated pod with stale processes is
reclaimed — and only if its name carries your owner and the processes are someone else's.
Ownership that cannot be determined counts as yours.

**`pgrep -c` prints its count and exits non-zero at zero.** An `|| echo 0` fallback
therefore produced `0\n0` on every idle pod, which read as busy. The probe's shell is
exercised against stubs in `tests/` because reading the Python cannot catch this.

**A failed API call is not a fact.** An expired credential makes `gcloud describe` return
nothing, which is indistinguishable from a deleted pod unless you check the exit code, and
an unanswered describe is reported as unknown, never as preempted. The same shape appears in
the session probe: an ssh that fails produces empty stdout, which would read as "job ended".

**Every gcloud call is bounded.** `gcloud ssh` retries internally and will sit on an
unreachable or already-deleted pod indefinitely. Monitor probes get 60 seconds, so a
preempted pod is noticed by the next control-plane check rather than after 45 minutes of
retried ssh.

**Readiness is state, not reachability.** A pod is usable when the API says READY and not
unhealthy. An ssh probe was tried and removed: it is precisely what hangs when a pod is
deleted underneath the launcher.

**One filter decides which pods a launch may use.** Named, reuse and race paths each used to
apply their own subset of restrictions; a retry that dropped `--tpu-name` once fell through
to reuse and took a colleague's pod of a shape the launch never asked for. A named reserved
pod is kept across retries, since only a spot pod can vanish.

**NFS is region-scoped, not zone-scoped.** A region can hold several Filestore instances and
a pod may mount one from a neighbouring zone. Ties are broken by reading a live pod's mount
table, and an unresolvable tie raises rather than guessing. On a pod with no filer, paths
under the mount become `$HOME/...` — not `~/...`, which a shell does not expand after `=`.

**Quota orders, it does not exclude.** Requiring a zone to already hold a TPU before racing
it meant a zone could never bootstrap. Every US/EU zone whose grant fits is raced; zones with
an explicit override or a live TPU go first, which matters when `--max-race-zones` caps it.

**Two create failures mean opposite things.** `code 8` ("no more capacity") is a stockout —
the queued resource waits. `code 429` ("quota exceeded") frees when someone's pods are
deleted, so the zone stays in. A zone that does not offer the shape is dropped for the race,
and a FAILED or SUSPENDED queued resource is re-submitted rather than polled forever.

**Race candidates are keyed by zone, and named per run.** TPU names are per-zone, so every
empty zone yields the same next-free name; keying by name collapses the race to one
candidate. Names carry a token from the run id, so two launches racing one shape cannot
delete each other's winner, and indices only move forward.

**Exactly one shape keeps its pod.** In a multi-shape race, winning is a single guarded
transition: losing shapes see the cancellation on their next candidate and tear their queued
resources down. The winner returns at once and losers are deleted in the background; a race
with no winner waits for every teardown, since returning early is how a failed launch leaks
pods.

**Cleanup touches only your resources.** The project is shared, so preempted VMs and
suspended queued resources are deleted only when their name carries your `resource_owner`,
and only inside the launch's regions.

**A launcher host may be small.** Race submissions run on at most 8 threads, and the
checkpoint carry pins gcloud to one process, one thread and no sliced downloads — a
default-parallelism copy of a 40 GiB checkpoint has taken down a 7 GB VM.

**A pod's shape constrains its flags.** The physical mesh is `[4, hosts, 1]`, and an FSDP
axis is only assignable if it is a product of a subset of those sizes. A config written for
a sixteen-host v5e fails on a v6e-32 with `Failed to find assignment for logical_axis_index
1 of size 16`, so the host count is passed unless the command already pins the value.

**Shared caches are opened up for every uid.** The same user maps to a different uid on
every worker of every pod. rsync runs without `-t`, since `utime()` needs ownership, and the
uv install runs under `umask 000` so the next pod can write the cache the last one made.

**apt is masked, not stopped.** `unattended-upgrades` holds the dpkg lock on a fresh VM,
and its timers restart it between a kill and an install. The services are masked and the
lock files cleared first.

**Completion is a marker, not a checkpoint.** The launcher appends a grouped
`&& { ... gcloud storage cp /dev/null <marker>; }` to your command, written by worker 0 only
— GCS rate-limits mutation of one object, and N workers writing it turned a finished run
into 429 failures. A fresh launcher seeing the marker returns 0 and deletes it: a one-shot
handshake that cannot go stale, and one that keeps this usable for non-training jobs.

**Progress is a regex.** `--progress-pattern` with one group reads a percentage, with two a
`(current, total)`. Milestones only move forward across retries, and a first reading of
100% is ignored, since that is a startup download bar rather than the run.

## Storage

Spot allocation can place a pod in any eligible zone, so each GCS URI in the command is
placed for wherever it landed:

| URI | Action |
| --- | ------ |
| already in the destination bucket | untouched |
| value of a `--write-flags` flag | rewritten to the pod's regional bucket, nothing copied |
| shared read, hub configured | rewritten to the continent hub if not already there |
| read on the same continent | untouched — inter-region reads are cheap |
| read on another continent | rewritten only if the same-continent replica exists, else the launch fails |
| `--checkpoint-root` | localized like a write; the newest committed step is carried into it |

Nothing is ever copied as a side effect of localization; the checkpoint carry is the one
sanctioned copy. Same-region traffic is free, inter-region is $0.02/GiB, cross-continent
$0.05/GiB.

## Layout

```
tpu_helper/
  launch.py      LaunchConfig, CommandPlan, ResolvedLaunch: placement, carry, run id
  manager.py     resume, named, reuse, reclaim, race, cleanup; Acquisition
  certificate.py the run certificate: probe, claim, release
  filters.py     PodFilter: which pods a launch may use
  config.py      PodConfig, RemoteLayout, user registry, resolve_from_pod / spot_race_configs
  discovery.py   Asset Inventory, describe, Filestore, mount probe
  quota.py       live spot quota per family
  buckets.py     regional buckets, hub mapping, checkpoint carry
  setup.py       NFS mount or local-disk setup
  code_sync.py   rsync, uv environment, file staging, directory prefill
  job.py         start and monitor a remote job
  gcloud.py      gcloud wrappers with retry, timeout and credential-expiry alerts
  slack.py       notifications
scripts/
  run_on_tpu.py           the launcher
  launch_preemptible.sh   SLURM wrapper holding an allocation
tests/                    placement, policy and on-pod shell, none touching GCP
```

```bash
pip install -e . pytest && pytest tests
```

## Status

Exercised against live GCP: allocation (reuse, reclaim and a race across four zones),
discovery, storage localization, and the local-disk path through to a training job
stepping on a v6e in us-east1. The certificate, the carry and the multi-shape race were
developed against live launches in the project this package was extracted from, as were
most of the design notes above.

Less travelled: reserved (non-spot) launches, and cross-continent read redirection, which
refuses rather than copying and so has only been observed refusing.
