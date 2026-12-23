# ccglib tuning

This repository has scripts to tune the complex-valued GEMM (matrix-matrix multiplication) kernels of `ccglib` on a GPU.

See also tuning results at the time of the ccglib paper [here](https://github.com/nlesc-recruit/beamformer-results/tree/main/tuning).

## Requirements

- An NVIDIA GPU (CUDA) or an AMD GPU (ROCm).
- For an AMD GPU: ROCm 10 and `hip-python` 10. The scripts use the `hip-python` 10 form of `hipGetDeviceProperties(device)`. Older versions of `hip-python` do not work with `create_tuning_commands.py`. The version of `hip-python` must match the version of ROCm.
- The `ccglib` repository. By default, the scripts look for it in the same parent directory as this repository. To use another location, see [the `ccglib` location](#the-ccglib-location).
- Python 3.11 or later.
- [uv](https://docs.astral.sh/uv/).

If `uv` is not installed, you can install it in your home directory. You do not need root access:

```
pip install --user uv
```

This needs `pip`. On a cluster, load a Python module first. For example, on Snellius use `module load 2025 Python`. Make sure that `~/.local/bin` is in your `PATH`. You can also use the [standalone installer](https://docs.astral.sh/uv/getting-started/installation/) from the uv documentation.

Install the Python packages with this command:

```
uv sync
```

This command makes a `.venv` directory and installs the packages that `pyproject.toml` lists. The list has the packages for both GPU APIs: `cuda-bindings` and `cuda-core` for CUDA (NVIDIA GPU), and `hip-python` for HIP (AMD GPU). You select the API with the `--api` argument of the script. An AMD GPU also needs the ROCm HIP runtime. `hip-python` uses it.

To run a script in this environment, put `uv run` before the command. For example:

```
uv run ./create_tuning_commands.py
```

The script `create_tuning_commands.py` has the required argument `--api`. There is no default. Use `--api cuda` for an NVIDIA GPU. Use `--api hip` for an AMD GPU. The script also sets the backend for the API: `cupy` for `cuda` and `hip` for `hip`. For example:

```
uv run ./create_tuning_commands.py --api hip
```

The commands in `tuning_commands_<device_name>.txt` run `tune_gemm.py` from `ccglib`. This script has its own requirements (for example `kernel_tuner`, `cupy` and `pmt`). Install them in the same environment before you run the commands.

### The `ccglib` location

The commands that `create_tuning_commands.py` makes run `tuning/tune_gemm.py` from `ccglib`. The commands file has the absolute path to this script. If `ccglib` is not next to this repository, set the location in one of these ways. The first way that applies is used:

1. Use the argument `--ccglib-dir`. For example: `uv run ./create_tuning_commands.py --api hip --ccglib-dir ../../nlesc-recruit/ccglib`.
2. Set the environment variable `CCGLIB_DIR`.
3. Put `ccglib` in the same parent directory as this repository. This is the default.

A relative path is relative to the directory from which you run the script. A path with `~` also works. The script stops with an error message if it cannot find `tuning/tune_gemm.py` in the directory.

## Workflow

The tuning has three steps.

1. Make a list of tuning commands.
2. Run the commands. Each command makes one JSON cache file.
3. Combine the JSON cache files into one Parquet file.

### Step 1: Make the tuning commands

Run this command:

```
uv run ./create_tuning_commands.py --api cuda   # or --api hip for an AMD GPU
```

The script writes the file `tuning_commands_<device_name>.txt`. The device name is the name of the GPU in lower case, with an underscore for each space. For example, the file for an NVIDIA RTX A4000 is `tuning_commands_nvidia_rtx_a4000.txt`. Each line in this file is one command. Each command runs `ccglib/tuning/tune_gemm.py` for one matrix size.

The script uses these fixed settings:

| Setting | Value |
| --- | --- |
| Input type | `float16` |
| Output type | `float32` |
| Observer | `pmt` |
| Kernel | `opt` |
| Backend | `cupy` |
| Output name | `cache/raw/<device_name>` |

To change a setting, edit `fixed_args` in the script.

The script chooses the matrix sizes as follows:

- The batch size (`b`) is 1, 32 or 1024.
- One "variable" size starts at 16 and doubles until it reaches 8192.
- One "fixed" size is always 256.
- For each variable size and batch size, the script makes seven shapes:
  - M, N and K all have the variable size.
  - M has the fixed size. N and K have the variable size.
  - N has the fixed size. M and K have the variable size.
  - K has the fixed size. M and N have the variable size.
  - Only M has the variable size.
  - Only N has the variable size.
  - Only K has the variable size.

The script removes a shape when the matrices A, B and C do not fit in GPU memory. The script also removes duplicate shapes.

#### Split the commands for multiple GPUs

To divide the commands over multiple GPUs, give the GPU indices with the argument `--gpus`. For example:

```
uv run ./create_tuning_commands.py --api cuda --gpus 0 1
```

With two or more indices, the script writes one file for each index: `tuning_commands_<device_name>_<index>.txt`. Each command goes into only one file. With one index, or without `--gpus`, the file name is `tuning_commands_<device_name>.txt`. The indices must be unique.

The indices only divide the commands and name the files. The commands do not select a GPU. When you run a file, select the GPU yourself, for example with `CUDA_VISIBLE_DEVICES` (NVIDIA) or `HIP_VISIBLE_DEVICES` (AMD). The script reads the name and memory size of the first visible GPU only, so use GPUs of the same model.

### Step 2: Run the tuning commands

Run each line of `tuning_commands_<device_name>.txt`, or of each file for each GPU. You can run the lines one after the other, or you can use a job scheduler.

Each command writes one JSON file in `cache/raw/`. The name of the file contains the matrix size:

```
<name>_<kernel>_<type_in>_to_<type_out>_<batch>x<m>x<n>x<k>.json
```

### Step 3: Combine the cache files

Make sure that the `cache/` directory exists. Then run this command:

```
uv run ./combine_cache.py cache/raw/*.json
```

The script reads the matrix size and the types from each file name. It reads the tuning results from the file content.

The script does these checks:

- All files must be complete. A file is incomplete if the tuning of its shape did not finish. The script lists all incomplete files and stops without output.
- All files must have the same device name, kernel name, tuning parameter names, input type and output type.
- If a check fails, the script stops with an error message.

The script ignores each tuning configuration that has an `__error__` entry.

The script writes one Parquet file:

```
cache/<device_name>_<kernel>_<type_in>_to_<type_out>.parquet
```

Each row in the Parquet file is one tuning configuration. The columns are:

- `batch_size`, `m_global`, `n_global` and `k_global`
- all tuning parameters
- all measured results

Use one cache file for each device. Do not combine files from different devices.
