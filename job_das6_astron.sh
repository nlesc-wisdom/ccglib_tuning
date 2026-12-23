#!/bin/bash
#SBATCH --job-name=ccglib-tuning
#SBATCH --partition=rbq
#SBATCH --time=2-00:00:00
#
# Run the tuning commands on one GPU of the DAS-6 cluster at ASTRON.
#
# Usage, from the root of the repository on das6-astron:
#   sbatch --gres=gpu:TYPE:1 [--nodelist=NODE] [--time=D-HH:MM:SS] job_das6_astron.sh COMMANDS_FILE
#
# TYPE is the Slurm GRES name of the GPU (sinfo -o "%N %G"). The GPUs of the
# partition rbq are AD4000, B4000, B6000 and AD5000 (NVIDIA), and W7700 and
# R9700 (AMD). For a GPU of the partition defq, add --partition=defq
# and a time of at most 1 day.
#
# COMMANDS_FILE depends on the GPU. Make it with job_das6_astron_make_commands.sh
# on a node with the same GPU. The script reads the API from the commands: the
# backend cupy runs with CUDA, and the backend hip runs with ROCm.
#
# Set up once, on the login node:
#   NVIDIA: uv sync --extra cupy13
#           module load spack/2026.12.11 cuda/13.3.1
#           PMT_DIR=$PWD/.pmt-nvidia ./build_pmt.sh nvidia
#   AMD:    uv sync
#           module load spack/2026.12.11 rocm/10.1.0
#           ./build_pmt.sh amdsmi        # ROCm 10.1 has no ROCm-SMI
# Use only one of `uv sync --extra cupy13` and `uv sync` at a time. A plain
# `uv sync` removes cupy. A PMT build has the sensors of one vendor. To use
# another directory, add --export=ALL,PMT_DIR=DIRECTORY.
#
# To run many commands at the same time, use a job array. Task k of N runs
# every N-th command. For example, with 24 tasks, one at a time:
#   sbatch --gres=gpu:R9700:1 --array=0-23%1 job_das6_astron.sh COMMANDS_FILE
# To run again only some tasks of a finished array, say how many tasks the whole
# array has:
#   sbatch --gres=gpu:R9700:1 --array=7,12 --export=ALL,ARRAY_TASKS=24 job_das6_astron.sh COMMANDS_FILE
# Without ARRAY_TASKS, the job takes the number of tasks from the array that you
# submit now, so a partial array would run the wrong commands.
#
# Only the node gpu01 has working AMD GPUs. Add --nodelist=gpu01 for them.
# The partition rbq has a time limit of 2 days. The default CUDA and ROCm
# modules are cuda/13.3.1 and rocm/10.1.0. To use others, add
# --export=ALL,CUDA_MODULE=NAME or --export=ALL,ROCM_MODULE=NAME.

set -u

if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Do not run this script. Submit it with sbatch." >&2
    exit 1
fi

# Slurm runs a copy of the job script, so use the submit directory
cd "${SLURM_SUBMIT_DIR:-.}" || exit 1

if [ $# -lt 1 ]; then
    echo "Usage: sbatch --gres=gpu:TYPE:1 job_das6_astron.sh COMMANDS_FILE" >&2
    exit 1
fi
COMMANDS="$1"

if [ ! -f "$COMMANDS" ]; then
    echo "Commands file not found: $COMMANDS" >&2
    exit 1
fi

# The commands depend on the API: the backend cupy needs CUDA, the backend hip
# needs ROCm. Take the API from the commands. Do not run a file for another type
# of GPU, or a file with both backends.
has_cupy=0; has_hip=0
grep -q -- "--backend=cupy" "$COMMANDS" && has_cupy=1
grep -q -- "--backend=hip" "$COMMANDS" && has_hip=1
if [ "$has_cupy" -eq 1 ] && [ "$has_hip" -eq 0 ]; then
    GPU_API=cuda
elif [ "$has_hip" -eq 1 ] && [ "$has_cupy" -eq 0 ]; then
    GPU_API=hip
else
    echo "$COMMANDS must have commands with only one of --backend=cupy and --backend=hip." >&2
    exit 1
fi

if [ ! -d .venv ]; then
    echo "No .venv found. Run 'uv sync' on the login node first." >&2
    exit 1
fi

# Kernel Tuner does not create the directory for the result files
mkdir -p cache/raw || exit 1

module load spack/2026.12.11 || exit 1
case "$GPU_API" in
    cuda)
        module load "${CUDA_MODULE:-cuda/13.3.1}" || exit 1
        ;;
    hip)
        module load "${ROCM_MODULE:-rocm/10.1.0}" || exit 1
        ;;
esac

# PMT is not in the environment. build_pmt.sh makes it. Use .pmt in the
# repository, unless PMT_DIR points to another one. A build has the sensors of
# one vendor only (build_pmt.sh nvidia or rocm).
# For CUDA the default is .pmt-nvidia.
if [ -z "${PMT_DIR:-}" ]; then
    pmt_default=.pmt
    [ "$GPU_API" = cuda ] && pmt_default=.pmt-nvidia
    [ -d "$pmt_default/build" ] && PMT_DIR="$PWD/$pmt_default"
fi
if [ -n "${PMT_DIR:-}" ]; then
    export PYTHONPATH="$PMT_DIR/build/python/site-packages:${PYTHONPATH:-}"
    export LD_LIBRARY_PATH="$PMT_DIR/build:${LD_LIBRARY_PATH:-}"
fi

# Show which GPU the job has, so the log shows if the GRES works
echo "$(date): Job $SLURM_JOB_ID on $(hostname)"
# Stop at once if the node has no usable GPU. Otherwise every command fails in
# a second and a job array goes through all its tasks without any result.
case "$GPU_API" in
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

# In a job array, task k of N runs the commands k, k+N, k+2N, and so on.
# The commands are sorted by size, so this gives each task a mix of sizes.
if [ -n "${ARRAY_TASKS:-}" ]; then
    task_count="$ARRAY_TASKS"
    task_index="${SLURM_ARRAY_TASK_ID:-0}"
else
    task_count="${SLURM_ARRAY_TASK_COUNT:-1}"
    task_index=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
fi

failed=0
n=0
while read -r line; do
    [ -z "$line" ] && continue
    n=$((n + 1))
    [ $(( (n - 1) % task_count )) -eq "$task_index" ] || continue
    echo "$(date): Running tuning command: $line"
    # $line is not quoted on purpose: it holds a command with arguments
    # shellcheck disable=SC2086
    if ! uv run --no-sync --project . $line; then
        echo "$(date): FAILED: $line" >&2
        failed=$((failed + 1))
    fi
done < "$COMMANDS"

echo "$(date): Done, $failed command(s) failed"
[ "$failed" -eq 0 ]
