#!/bin/bash
#SBATCH --job-name=ccglib-make-commands
#SBATCH --partition=rbq
#SBATCH --time=00:10:00
#
# Make the commands file for one GPU type on DAS-6 at ASTRON.
#
# create_tuning_commands.py reads the name and the memory size of the GPU, so it
# must run on a node with that GPU. This job does that and writes
# tuning_commands_<device>.txt in the directory from which you submit the job.
#
# Usage, from the root of the repository on das6-astron. Give the GPU type with
# --gres, and the API as the first argument (hip for AMD, cuda for NVIDIA):
#   sbatch --gres=gpu:R9700:1 --nodelist=gpu01 job_das6_astron_make_commands.sh hip
#   sbatch --gres=gpu:W7700:1 --nodelist=gpu01 job_das6_astron_make_commands.sh hip
#   sbatch --gres=gpu:B4000:1 job_das6_astron_make_commands.sh cuda
# More arguments go to create_tuning_commands.py, for example to limit the size
# of the problems to the memory of a smaller GPU (14 GB):
#   sbatch --gres=gpu:R9700:1 --nodelist=gpu01 job_das6_astron_make_commands.sh hip --max-memory 14
# The log is slurm-<jobid>.out. It shows the GPU and the name of the file.
#
# --nodelist=gpu01 is there because ROCm works on gpu01 only for now.

set -u

# Slurm runs a copy of this script, so use the submit directory
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}" || exit 1

if [ $# -lt 1 ] || { [ "$1" != "hip" ] && [ "$1" != "cuda" ]; }; then
    echo "Usage: sbatch --gres=gpu:TYPE:1 job_das6_astron_make_commands.sh hip|cuda [create_tuning_commands.py arguments]" >&2
    exit 1
fi
API="$1"
shift

if [ ! -d .venv ]; then
    echo "No .venv found. Run 'uv sync' on the login node first." >&2
    exit 1
fi

module load spack/2026.12.11 || exit 1
case "$API" in
    cuda) module load "${CUDA_MODULE:-cuda/13.3.1}" || exit 1 ;;
    hip) module load "${ROCM_MODULE:-rocm/10.1.0}" || exit 1 ;;
esac

echo "$(date): Job ${SLURM_JOB_ID:-} on $(hostname)"
case "$API" in
    cuda)
        nvidia-smi -L || { echo "No NVIDIA GPU on $(hostname)" >&2; exit 1; }
        ;;
    hip)
        gpu_info="$(rocminfo 2>&1)"
        echo "$gpu_info" | grep -E "Marketing Name|Name:.*gfx"
        echo "$gpu_info" | grep -q -E "Name:.*gfx[0-9]" || {
            echo "No AMD GPU on $(hostname). rocminfo says:" >&2
            echo "$gpu_info" | head -5 >&2
            exit 1
        }
        ;;
esac

# ccglib is not next to this repository on the cluster
ccglib_dir="${CCGLIB_DIR:-$HOME/projects/github.com/nlesc-recruit/ccglib}"

before="$(mktemp)"
ls tuning_commands_*.txt > "$before" 2> /dev/null
uv run --no-sync --project . ./create_tuning_commands.py --api "$API" --ccglib-dir "$ccglib_dir" "$@" || exit 1

echo
echo "New or changed commands files:"
for f in tuning_commands_*.txt; do
    if [ "$f" -nt "$before" ] || ! grep -qx "$f" "$before"; then
        echo "  $f: $(wc -l < "$f") commands"
    fi
done
rm -f "$before"
