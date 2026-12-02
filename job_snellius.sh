#!/bin/bash
#SBATCH --job-name=ccglib-tuning
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out
#
# Run the tuning commands on one NVIDIA GPU on Snellius.
#
# Usage, from the root of the repository:
#   sbatch [-A ACCOUNT] --partition=PARTITION [--time=HH:MM:SS] job_snellius.sh COMMANDS_FILE
#
# COMMANDS_FILE is a file that create_tuning_commands.py wrote. There is no
# default, because the commands depend on the GPU: the memory of the GPU limits
# the shapes, and the name of the GPU is in the names of the result files. Make
# the file on a node of the partition that you use, not on the login node.
#
# Partitions (the default is gpu_a100). Use one GPU of each type, and make the
# commands file on the same type:
#   gpu_a100   NVIDIA A100 (40 GB)
#   gpu_h100   NVIDIA H100 (94 GB)
#   gpu_mig    a MIG slice of an A100 (1g.5gb, 5 GB). Its results are not
#              comparable with a full GPU.
# For example, for the H100:
#   srun --partition=gpu_h100 --gpus=1 --time=00:10:00 --pty bash
#     module load 2025 CUDA/12.9.1
#     uv run --no-sync --project . ./create_tuning_commands.py --api cuda
#     exit
#   sbatch --partition=gpu_h100 --time=14:00:00 job_snellius.sh tuning_commands_nvidia_h100.txt
# The script names the commands file after the GPU (tuning_commands_<device>.txt).
# The result files in cache/raw/ have the same device name, so the results of
# different GPUs do not mix. Combine each device on its own (see combine_cache.py).
#
# Make the environment on the login node first. The compute nodes have no
# internet access, so the job uses --no-sync and cannot install packages:
#   module load 2025 Python
#   uv sync --extra cupy12           # use cupy13 for CUDA 13
#   uv lock --check
# Do not run uv sync again later, or any uv run without --no-sync, if you
# installed another version of a package by hand (for example Kernel Tuner).
# uv puts the version from uv.lock back.
#
# One command can take about an hour, so run many commands in parallel with a job
# array. Each array task runs every N-th command of the file (N is the number of
# tasks), for example 24 tasks, one GPU each:
#   sbatch --partition=gpu_a100 --array=0-23 --time=14:00:00 job_snellius.sh COMMANDS_FILE
# Without --array, this job runs all commands one after the other. The
# partition sets the number of GPUs that you can get and the longest time limit
# (see `sinfo -p PARTITION -o "%P %l %D %G"`).
#
# To run again only some tasks of a finished array (for example task 7 and 12 of
# 40), say how many tasks the whole array has:
#   sbatch --array=7,12 --export=ALL,ARRAY_TASKS=40 job_snellius.sh COMMANDS_FILE
# Without ARRAY_TASKS, the job takes the number of tasks from the array that you
# submit now, so a partial array would run the wrong commands. A shape that
# did not finish continues from its file in cache/raw/.
#
# Set these variables with --export=ALL,NAME=value to change the modules or to
# use PMT, for example:
#   sbatch --export=ALL,CUDA_MODULE=CUDA/12.6.0,PMT_DIR=$PWD/.pmt job_snellius.sh COMMANDS_FILE
# CUDA_MODULE must match the cupy extra that you installed. PMT_DIR is the
# directory that build_pmt.sh made. It is needed for commands with
# --observer=pmt (the default of create_tuning_commands.py).
# ccglib must be where the commands file says (see --ccglib-dir in README.md).

set -u

# Slurm runs a copy of this script, so use the submit directory
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}" || exit 1

if [ $# -lt 1 ]; then
    echo "Usage: sbatch --partition=PARTITION job_snellius.sh COMMANDS_FILE" >&2
    echo "Make COMMANDS_FILE with create_tuning_commands.py on a node of the same partition." >&2
    exit 1
fi
COMMANDS="$1"

if [ ! -d .venv ]; then
    echo "No .venv found. Run 'uv sync' on the login node first." >&2
    exit 1
fi

if [ ! -f "$COMMANDS" ]; then
    echo "Commands file not found: $COMMANDS" >&2
    exit 1
fi

# Kernel Tuner does not create the directory for the result files
mkdir -p cache/raw || exit 1

module load 2025 "${CUDA_MODULE:-CUDA/12.9.1}" || exit 1

if [ -n "${PMT_DIR:-}" ]; then
    export PYTHONPATH="$PMT_DIR/build/python/site-packages:${PYTHONPATH:-}"
    export LD_LIBRARY_PATH="$PMT_DIR/build:${LD_LIBRARY_PATH:-}"
fi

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
