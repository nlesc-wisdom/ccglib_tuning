#!/usr/bin/env python
"""Convert Parquet files from combine_cache.py to Kernel Launcher wisdom files for ccglib.

The output has the format that ccglib reads on the branch kernel_launcher_wisdom, with the
Kernel Launcher fork nlesc-wisdom/kernel_launcher (branch expand-hip-support):

- One file for each tuning key: <kernel_name>_<type_in>_to_<type_out>.wisdom
- problem_size is (M, N, K) without padding. The batch size is the feature BATCH_SIZE.
- The configuration has the parameters of ccglib: M_PER_BLOCK, N_PER_BLOCK, M_PER_WARP,
  N_PER_WARP and NBUFFER.

Kernel Launcher writes a warning for each record that is not valid on the GPU that reads the
file. For example, NBUFFER must be 1 on AMD. Thus, make separate output directories for NVIDIA
and AMD:

    uv run ./parquet_to_wisdom.py cache/nvidia_*.parquet --output wisdom/nvidia
    uv run ./parquet_to_wisdom.py cache/amd_*.parquet --output wisdom/amd
"""

import argparse
import json
import os
import sys

import polars

WISDOM_VERSION = "1.0"
OBJECTIVE = "time"

# The order must be the same as in ccglib (src/mma/Kernel.cpp, Kernel::LoadWisdom)
TUNABLE_PARAMETERS = ["M_PER_BLOCK", "N_PER_BLOCK", "M_PER_WARP", "N_PER_WARP", "NBUFFER"]

SHAPE = ["batch_size", "m_global", "n_global", "k_global"]

# Kernel Launcher uses the architecture if the device name is not in the wisdom file. The
# Parquet metadata does not have the architecture, so it comes from this table or from --arch.
ARCHITECTURES = {
    "AMD Radeon 890M": "gfx1150",
    "AMD Radeon AI PRO R9700": "gfx1201",
    "AMD Radeon Pro W7700": "gfx1101",
    "NVIDIA A100-SXM4-40GB": "sm_80",
    "NVIDIA H100": "sm_90",
    "NVIDIA RTX 4000 Ada Generation": "sm_89",
    "NVIDIA RTX A4000": "sm_86",
    "NVIDIA RTX PRO 4000 Blackwell": "sm_120",
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": "sm_120",
}


def parse_arch(value):
    name, sep, arch = value.rpartition("=")
    if not sep or not name or not arch:
        raise argparse.ArgumentTypeError(f"expected DEVICE_NAME=ARCH, got: {value}")
    return name, arch


def read_records(fname, architectures, top):
    """The best `top` configurations of each shape in a Parquet file, as wisdom records."""
    metadata = polars.read_parquet_metadata(fname)
    missing = [k for k in ("device_name", "kernel_name", "type_in", "type_out") if k not in metadata]
    if missing:
        sys.exit(f"Error: {fname} does not have the metadata {', '.join(missing)}. Make it again with combine_cache.py.")

    device_name = metadata["device_name"]
    if device_name not in architectures:
        sys.exit(f'Error: the architecture of "{device_name}" is not known. Give it with --arch "{device_name}=<arch>".')

    key = f"{metadata['kernel_name']}_{metadata['type_in']}_to_{metadata['type_out']}"
    environment = {
        "device_name": device_name,
        "compute_capability": architectures[device_name],
        "source": os.path.basename(fname),
    }

    df = polars.read_parquet(fname, columns=SHAPE + TUNABLE_PARAMETERS + [OBJECTIVE])
    best = (
        df.sort(OBJECTIVE)
        .group_by(SHAPE, maintain_order=True)
        .head(top)
        .sort(SHAPE + [OBJECTIVE])
    )

    records = []
    for row in best.iter_rows(named=True):
        records.append(
            {
                "config": [int(row[p]) for p in TUNABLE_PARAMETERS],
                "problem_size": [int(row["m_global"]), int(row["n_global"]), int(row["k_global"])],
                "features": {"BATCH_SIZE": int(row["batch_size"])},
                "environment": environment,
                OBJECTIVE: float(row[OBJECTIVE]),
            }
        )
    return key, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parquet", nargs="+", help="Parquet files from combine_cache.py")
    parser.add_argument("--output", required=True, help="Directory for the wisdom files")
    parser.add_argument("--top", type=int, default=1, help="Number of configurations for each shape (default: 1)")
    parser.add_argument(
        "--arch",
        type=parse_arch,
        action="append",
        default=[],
        metavar="DEVICE_NAME=ARCH",
        help='Architecture of a device, for example "NVIDIA H100=sm_90". Can be given more than once.',
    )
    args = parser.parse_args()

    if args.top < 1:
        sys.exit("Error: --top must be 1 or more.")

    architectures = {**ARCHITECTURES, **dict(args.arch)}

    # One wisdom file for each tuning key, with the records of all devices
    files = {}
    for fname in args.parquet:
        key, records = read_records(fname, architectures, args.top)
        files.setdefault(key, []).extend(records)

    # Never replace an existing wisdom file. Check all files before writing one.
    os.makedirs(args.output, exist_ok=True)
    paths = {key: os.path.join(args.output, f"{key}.wisdom") for key in files}
    existing = [path for path in paths.values() if os.path.exists(path)]
    if existing:
        sys.exit(f"Error: {', '.join(existing)} exists. Move or delete it first. No output file is written.")

    for key, records in files.items():
        header = {"version": WISDOM_VERSION, "objective": OBJECTIVE, "tunable_parameters": TUNABLE_PARAMETERS, "key": key}
        # Mode "x" fails if the file was made while this script ran
        with open(paths[key], "x") as fp:
            fp.write(json.dumps(header) + "\n")
            fp.writelines(json.dumps(record) + "\n" for record in records)
        devices = sorted({r["environment"]["device_name"] for r in records})
        print(f"{paths[key]}: {len(records)} records for {len(devices)} devices")
