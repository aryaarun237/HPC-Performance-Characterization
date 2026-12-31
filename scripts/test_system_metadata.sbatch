#!/bin/bash
#SBATCH --job-name=metadata_test
#SBATCH --partition=gpu
#SBATCH --account=tutor
#SBATCH --qos=training
#SBATCH --gres=gpu:1
#SBATCH --time=00:03:00
#SBATCH --output=outputs/system_snapshots/metadata_%j.out
#SBATCH --error=outputs/system_snapshots/metadata_%j.err

cd ~/PROJECT/HPC-Performance-Characterization

source ~/miniconda3/etc/profile.d/conda.sh
conda activate hpc-pytorch

python - <<'PY'
import json
from framework.metadata.system_metadata import collect_system_metadata

metadata = collect_system_metadata()

print("EXECUTION CONTEXT")
print(json.dumps(metadata["execution_context"], indent=2))

print("\nGPU INFORMATION")
print(json.dumps(metadata["system"]["gpu"], indent=2))
PY
