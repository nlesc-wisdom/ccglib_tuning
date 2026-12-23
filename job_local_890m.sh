#!/bin/bash
# Run the tuning commands on the local AMD Radeon 890M (gfx1150).
#
# This machine has no job scheduler, so run the script directly:
#   uv sync                          # once, to make .venv
#   ./job_local_890m.sh [COMMANDS_FILE]
#
# COMMANDS_FILE is a file that create_tuning_commands.py wrote. The default
# is tuning_commands_amd_radeon_890m.txt. If you do not give a file and the
# default file does not exist, this script makes it with
# `create_tuning_commands.py --api hip`.
#
# The power measurement (--observer=pmt) needs PMT. Build it once with
# `./build_pmt.sh amdsmi`. The script uses .pmt. To use another build, set
# PMT_DIR, for example:
#   PMT_DIR=$HOME/src/pmt ./job_local_890m.sh
# ccglib must be next to this repository (see README.md).

set -u

# This script is in the root of the repository
cd "$(dirname "$(readlink -f "$0")")"

COMMANDS="${1:-tuning_commands_amd_radeon_890m.txt}"

if [ ! -d .venv ]; then
    echo "No .venv found. Run 'uv sync' first." >&2
    exit 1
fi

uv lock --check || {
    echo "uv.lock is out of date. Run 'uv lock' and 'uv sync'." >&2
    exit 1
}

# PMT is not in the environment. build_pmt.sh amdsmi makes it in .pmt. Use that,
# unless PMT_DIR points to another build.
if [ -z "${PMT_DIR:-}" ] && [ -d .pmt/build ]; then
    PMT_DIR="$PWD/.pmt"
fi
if [ -n "${PMT_DIR:-}" ]; then
    export PYTHONPATH="$PMT_DIR/build/python/site-packages:${PYTHONPATH:-}"
    export LD_LIBRARY_PATH="$PMT_DIR/build:${LD_LIBRARY_PATH:-}"
fi

# if [ ! -f "$COMMANDS" ]; then
#     if [ $# -gt 0 ]; then
#         echo "Commands file not found: $COMMANDS" >&2
#         exit 1
#     fi
#     echo "$(date): $COMMANDS not found, making it"
#     uv run --no-sync ./create_tuning_commands.py --api hip || exit 1
# fi

failed=0
while read -r line; do
    [ -z "$line" ] && continue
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
