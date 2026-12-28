#!/usr/bin/env python

import argparse
import datetime
import json
import os
import re
import sys

import polars
import tqdm


def is_complete(fname):
    """A Kernel Tuner cache file is valid JSON only after the tuning of the shape has finished."""
    with open(fname, "r") as fp:
        try:
            json.loads(fp.read())
        except json.decoder.JSONDecodeError:
            return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_cache", nargs="+", help="Cachefiles to combine")
    args = parser.parse_args()

    # Stop before any work if the tuning of a shape did not finish. Without it, the results
    # for this shape would be only partly in the output, and nothing would show this.
    incomplete = [fname for fname in tqdm.tqdm(args.input_cache, desc="Checking") if not is_complete(fname)]
    if incomplete:
        print(f"\nError: {len(incomplete)} of {len(args.input_cache)} cache files are incomplete:", file=sys.stderr)
        for fname in incomplete:
            print(f"  {fname}", file=sys.stderr)
        print(
            "The tuning of these shapes did not finish: a job is still running, or it stopped early.\n"
            "Wait for the job, or run the tuning commands for these shapes again.\n"
            "Kernel Tuner continues from the results in the file. No output file is written.",
            file=sys.stderr,
        )
        sys.exit(1)

    # f"{name}_{kernel_name}_{type_in}_to_{type_out}_{batch_size}x{m_global}x{n_global}x{k_global}.json"
    fname_re = re.compile(r"_([a-z]+\d+)_to_([a-z]+\d+)_(\d+)x(\d+)x(\d+)x(\d+)\.json")

    # Use first cache file to build data structure
    fname = args.input_cache[0]
    ref = {}
    ref["type_in"], ref["type_out"] = fname_re.search(fname).group(1, 2)

    with open(fname, "r") as fp:
        cache = json.loads(fp.read())

    ref["device_name"] = cache["device_name"]
    ref["kernel_name"] = cache["kernel_name"]
    ref["tune_params_keys"] = cache["tune_params_keys"]
    # Kernel Tuner writes these to each cache file. They are stored in the Parquet metadata.
    ref["tune_params"] = cache.get("tune_params")
    ref["objective"] = cache.get("objective")

    # Never replace an existing Parquet file: it can hold results whose raw cache files are gone.
    output_fname = f"cache/{ref['device_name'].lower().replace(' ', '_')}_{ref['kernel_name']}_{ref['type_in']}_to_{ref['type_out']}.parquet"
    if os.path.exists(output_fname):
        print(f"Error: {output_fname} exists. Move or delete it first. No output file is written.", file=sys.stderr)
        sys.exit(1)

    derived_keys = ["batch_size", "m_global", "n_global", "k_global"]
    # Sizes after padding, from the problem_size that tune_gemm.py gives to Kernel Tuner.
    # The padding rule can change between versions of tune_gemm.py, so store what was run.
    padded_keys = ["m_padded", "n_padded"]
    result_keys = list(next(iter(cache["cache"].values())).keys())

    
    data = {k: [] for k in derived_keys + padded_keys + result_keys}
    n_errors = 0

    # add results from each cache file, with some sanity checks
    for fname in tqdm.tqdm(args.input_cache, desc="Cache files"):
        values = {}
        values["type_in"], values["type_out"], values["batch_size"], values["m_global"], values["n_global"], values["k_global"] = fname_re.search(fname).group(*range(1, 7))
        for key in ("type_in", "type_out"):
            assert values[key] == ref[key], f"{key}: {values[key]} != {ref[key]}"

        with open(fname, "r") as fp:
            cache = json.loads(fp.read())

        for key in ("device_name", "kernel_name", "tune_params_keys", "tune_params", "objective"):
            assert cache.get(key) == ref[key], f"{key}: {cache.get(key)} != {ref[key]}"

        # tune_gemm.py: problem_size = (n_padded, m_padded, batch_size)
        n_padded, m_padded, batch_size = cache["problem_size"]
        assert batch_size == int(values["batch_size"]), f"{fname}: problem_size {cache['problem_size']} does not match batch_size"
        assert m_padded >= int(values["m_global"]) and n_padded >= int(values["n_global"]), f"{fname}: problem_size {cache['problem_size']} is smaller than the shape"

        for result in cache["cache"].values():
            if "__error__" not in result:
                for key in derived_keys:
                    data[key].append(int(values[key]))
                data["m_padded"].append(m_padded)
                data["n_padded"].append(n_padded)
                for key in result_keys:
                    data[key].append(result[key])
            else:
                n_errors += 1

    # Convert to parquet
    df = polars.DataFrame(data)
    # The rows do not show the search space or the failed configurations, so keep them here.
    # Parquet metadata values must be strings: lists and dicts are stored as JSON.
    metadata = {
        "device_name": ref["device_name"],
        "kernel_name": ref["kernel_name"],
        "type_in": ref["type_in"],
        "type_out": ref["type_out"],
        "tune_params_keys": json.dumps(ref["tune_params_keys"]),
        "tune_params": json.dumps(ref["tune_params"]),
        "objective": json.dumps(ref["objective"]),
        "n_cache_files": str(len(args.input_cache)),
        "n_results": str(df.height),
        "n_errors": str(n_errors),
        "created_by": "combine_cache.py",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    # Mode "xb" fails if the file was made while this script ran.
    with open(output_fname, "xb") as fp:
        df.write_parquet(fp, metadata=metadata)
