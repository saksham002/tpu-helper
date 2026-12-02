#!/bin/bash
#SBATCH --job-name=launch_preemptible
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=launch_preemptible_%j.log
#
# SLURM entry point for a spot TPU run. Everything this used to do itself — creating and
# recreating the pod, polling for preemption, relaunching, re-attaching to its own run,
# deciding when the run is finished — lives in scripts/run_on_tpu.py. This exists only to hold
# a SLURM allocation so the launcher survives the login session, and it must stay in the
# foreground for that to work.
#
# Zones are not passed: run_on_tpu.py reads live spot quota and races every eligible US/EU
# zone, so there is nothing here to keep in sync with a pod's actual location.
#
# Usage:
#   sbatch scripts/launch_preemptible.sh \
#       --tpu-type v5e-64 \
#       --done-marker gs://<your-bucket>/markers/<run-id> \
#       --command "python train.py --resume --checkpoint-dir gs://<your-bucket>/ckpt ..."

set -u

TPU_TYPE=""
TRAIN_COMMAND=""
DONE_MARKER=""
EXTRA_ARGS=()

# Deployment-specific; export these or edit here. REPO_DIR is the project the launcher syncs
# to the pod, defaulting to the directory sbatch was run from.
REPO_DIR="${TPU_HELPER_REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV="${TPU_HELPER_VENV:-}"

while [ $# -gt 0 ]; do
    case "$1" in
        --tpu-type)     TPU_TYPE="$2";      shift 2;;
        --command)      TRAIN_COMMAND="$2"; shift 2;;
        --done-marker)  DONE_MARKER="$2";   shift 2;;
        # Anything else is handed straight to run_on_tpu.py, so its flags do not have to
        # be mirrored here.
        *)              EXTRA_ARGS+=("$1"); shift;;
    esac
done

# --tpu-type is optional: without it run_on_tpu.py races every shape in its
# DEFAULT_SPOT_TPU_TYPES (TPU_HELPER_SPOT_TPU_TYPES) and keeps whichever lands first.
for required in TRAIN_COMMAND; do
    if [ -z "${!required}" ]; then
        echo "missing required arg: --$(echo "$required" | tr 'A-Z_' 'a-z-')" >&2
        exit 2
    fi
done

log() { echo "[$(date -Is)] $*"; }

log "spot launch: tpu_type=${TPU_TYPE:-any default shape}"
log "command: $TRAIN_COMMAND"
# Logged because they decide where checkpoints come from and when the run is considered
# finished; without them the log cannot explain what the launcher actually did.
log "done-marker: ${DONE_MARKER:-none}"
log "extra args: ${EXTRA_ARGS[*]:-none}"

cd "$REPO_DIR" || exit 1
if [ -n "$VENV" ]; then
    # shellcheck disable=SC1090
    source "$VENV"
fi

ARGS=(
    --spot
    --retry-on-preemption
    --command "$TRAIN_COMMAND"
)
[ -n "$TPU_TYPE" ] && ARGS+=(--tpu-type "$TPU_TYPE")
[ -n "$DONE_MARKER" ] && ARGS+=(--done-marker "$DONE_MARKER")
[ ${#EXTRA_ARGS[@]} -gt 0 ] && ARGS+=("${EXTRA_ARGS[@]}")

# Located through the installed package: under sbatch this script runs from a spool copy,
# so its own path says nothing about where tpu_helper lives.
LAUNCHER="$(python -c 'import pathlib, tpu_helper; print(pathlib.Path(tpu_helper.__file__).resolve().parents[1])')/scripts/run_on_tpu.py"
python "$LAUNCHER" "${ARGS[@]}"
STATUS=$?
log "run_on_tpu.py exited with $STATUS"
exit $STATUS
