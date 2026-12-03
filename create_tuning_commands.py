#!/usr/bin/env python
import argparse
import os
from pathlib import Path


class CudaGpu:
    """NVIDIA GPU, accessed via cuda-python."""

    def __init__(self):
        try:
            from cuda.bindings import driver
            from cuda.core import Device

            self._driver = driver
            self._device = Device()
            self._device.set_current()
        except (ImportError, RuntimeError) as e:
            raise RuntimeError(
                f"Failed to initialize the CUDA GPU ({e}). "
                "Is the NVIDIA driver installed and is an NVIDIA GPU available? "
                "Use --api hip for an AMD GPU."
            ) from e

    @property
    def name(self):
        return self._device.name

    @property
    def total_memory(self):
        err, _free_mem, total_mem = self._driver.cuMemGetInfo()
        assert total_mem is not None, f"Failed to get size of GPU memory ({err})"
        return total_mem


class HipGpu:
    """AMD GPU, accessed via hip-python."""

    def __init__(self):
        try:
            from hip import hip

            self._hip = hip
            self._check(*hip.hipInit(0))
            self._check(*hip.hipSetDevice(0))
        except (ImportError, RuntimeError) as e:
            raise RuntimeError(
                f"Failed to initialize the HIP GPU ({e}). "
                "Is ROCm (libamdhip64.so) installed and is an AMD GPU available? "
                "Use --api cuda for an NVIDIA GPU."
            ) from e

    @staticmethod
    def _check(err, *_results):
        if err != 0:
            raise RuntimeError(f"HIP call failed with error code {err}")

    @property
    def name(self):
        err, props = self._hip.hipGetDeviceProperties(0)
        self._check(err)
        return props.name

    @property
    def total_memory(self):
        err, _free_mem, total_mem = self._hip.hipMemGetInfo()
        self._check(err)
        return total_mem


GPU_CLASSES = {"cuda": CudaGpu, "hip": HipGpu}

# Kernel Tuner backend for each GPU API
BACKENDS = {"cuda": "cupy", "hip": "hip"}


def type_to_size(type_name):
    match type_name:
        case "bfloat16":
            type_size = 2
        case "int1":
            type_size = 1./8
        case "int32":
            type_size = 4
        case "float8e4m3":
            type_size = 1
        case "float8e5m2":
            type_size = 1
        case "float16":
            type_size = 2
        case "float32":
            type_size = 4
        case _:
            raise ValueError(f"Unknown input type: {type_name}")
    return type_size


def check_memory_requirement(b, m, n, k, type_in_size, type_out_size, max_size):
    sizeA = 2 * b * m * k * type_in_size
    sizeB = 2 * b * n * k * type_in_size
    sizeC = 2 * b * m * n * type_out_size
    return (sizeA + sizeB + sizeC) < max_size


def construct_axis_search_space(type_in, type_out, max_size):
    type_in_size = type_to_size(type_in)
    type_out_size = type_to_size(type_out)

    batch_sizes = [1, 32, 1024]

    mnk_min = 16
    mnk_max = 8192

    mnk_typical = 256

    fixed = mnk_typical
    variable = mnk_min
    while variable <= mnk_max:
        for b in batch_sizes:
            if check_memory_requirement(b, variable, variable, variable, type_in_size, type_out_size, max_size):
                yield f"-b {b} -m {variable} -n {variable} -k {variable}"
            # fixed M
            if check_memory_requirement(b, fixed, variable, variable, type_in_size, type_out_size, max_size):
                yield f"-b {b} -m {fixed} -n {variable} -k {variable}"
            # fixed N
            if check_memory_requirement(b, variable, fixed, variable, type_in_size, type_out_size, max_size):
                yield f"-b {b} -m {variable} -n {fixed} -k {variable}"
            # fixed K
            if check_memory_requirement(b, variable, variable, fixed, type_in_size, type_out_size, max_size):
                yield f"-b {b} -m {variable} -n {variable} -k {fixed}"
            # only M variable
            if check_memory_requirement(b, variable, fixed, fixed, type_in_size, type_out_size, max_size):
                yield f"-b {b} -m {variable} -n {fixed} -k {fixed}"
            # only N variable
            if check_memory_requirement(b, fixed, variable, fixed, type_in_size, type_out_size, max_size):
                yield f"-b {b} -m {fixed} -n {variable} -k {fixed}"
            # only K variable
            if check_memory_requirement(b, fixed, fixed, variable, type_in_size, type_out_size, max_size):
                yield f"-b {b} -m {fixed} -n {fixed} -k {variable}"
        variable *= 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the commands to tune ccglib on this GPU")
    parser.add_argument("--api", choices=sorted(GPU_CLASSES), required=True, help="GPU API: cuda (NVIDIA) or hip (AMD)")
    parser.add_argument(
        "--ccglib-dir",
        type=Path,
        default=Path(os.environ.get("CCGLIB_DIR", Path(__file__).resolve().parent.parent / "ccglib")),
        help="Path to the ccglib repository (default: $CCGLIB_DIR if set, else ../ccglib next to this repository)",
    )
    parser.add_argument("--gpus", nargs="+", type=int, default=None, help="Space-separate list of GPUs to use (default: %(default)s)")
    args = parser.parse_args()

    ccglib_dir = args.ccglib_dir.expanduser().resolve()
    if not (ccglib_dir / "tuning" / "tune_gemm.py").is_file():
        parser.exit(1, f"{parser.prog}: error: tuning/tune_gemm.py not found in ccglib directory {ccglib_dir}\n")

    try:
        gpu = GPU_CLASSES[args.api]()
    except RuntimeError as e:
        parser.exit(1, f"{parser.prog}: error: {e}\n")

    device_slug = gpu.name.lower().replace(" ", "_")

    fixed_args = {
        "type_in": "float16",
        "type_out": "float32",
        "observer": "pmt",
        "kernel": "opt",
        "backend": BACKENDS[args.api],
        "ccglib": ccglib_dir,
        "name": f"cache/raw/{device_slug}"
    }

    fixed_arg_str = " ".join((f"--{k}={v}" for k, v in fixed_args.items()))

    tuning_args = []
    for item in construct_axis_search_space(fixed_args["type_in"], fixed_args["type_out"], gpu.total_memory):
        # avoid duplicates
        if item not in tuning_args:
            tuning_args.append(item)

    # create command line for each run
    gpu_indices = args.gpus if args.gpus else [0]
    # indices should be unique
    if len(gpu_indices) != len(set(gpu_indices)):
        raise ValueError("GPU indices must be unique")

    for i in gpu_indices:
        if len(gpu_indices) == 1:
            fname = f"tuning_commands_{device_slug}.txt"
        else:
            fname = f"tuning_commands_{device_slug}_{i}.txt"
        with open(fname, "w") as fp:
            for item in tuning_args[gpu_indices.index(i)::len(gpu_indices)]:
                fp.write(f"{ccglib_dir}/tuning/tune_gemm.py {fixed_arg_str} {item}\n")
