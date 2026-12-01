#!/bin/bash
#SBATCH --gres=gpu:A4000
#SBATCH -t 1-00:00:00

module load spack/2026.10.06
module load python/3.13.5 cuda/13.3.1

. $HOME/wisdom/.venv/bin/activate

export PYTHONPATH=$HOME/wisdom/pmt/build/python/site-packages:$PYTHONPATH
export LD_LIBRARY_PATH=$HOME/wisdom/pmt/build:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/var/software/spack/2026.10.06/opt/spack/linux-x86_64_v3/cuda-13.3.1-7uj4js2wm73fwkhvziz4x5dtviizdulo/lib64:$LD_LIBRARY_PATH


cd $HOME/wisdom/ccglib_tuning

while read line; do
    echo "$(date): Running tuning command: $line"
    $line
done < tuning_commands_a4000.txt
