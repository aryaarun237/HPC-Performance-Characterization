#!/bin/bash
#SBATCH --job-name=allocation_test
#SBATCH --partition=gpu
#SBATCH --account=tutor
#SBATCH --qos=training
#SBATCH --gres=gpu:1
#SBATCH --time=00:03:00
#SBATCH --output=outputs/system_snapshots/allocation_%j.out
#SBATCH --error=outputs/system_snapshots/allocation_%j.err

cd ~/PROJECT/HPC-Performance-Characterization
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hpc-pytorch

python - <<'PY'
import json
from framework.discovery.system_discovery import discover_system

system = discover_system()

print("HOST:", system["operating_system"])
print("\nSLURM ALLOCATION:")
print(json.dumps(
    system["hpc_environment"]["slurm_allocation"],
    indent=2
))
PY
