#!/bin/bash
#SBATCH --job-name=system_discovery
#SBATCH --partition=gpu
#SBATCH --account=tutor
#SBATCH --qos=training
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --output=outputs/system_snapshots/discovery_%j.out
#SBATCH --error=outputs/system_snapshots/discovery_%j.err

echo "===== COMPUTE NODE DISCOVERY ====="
echo "Date: $(date)"
echo "Hostname: $(hostname)"
echo "Slurm Job ID: $SLURM_JOB_ID"

echo ""
echo "===== GPU INFORMATION ====="
nvidia-smi

echo ""
echo "===== PYTHON ENVIRONMENT ====="
which python
python --version

echo ""
echo "===== FRAMEWORK SYSTEM DISCOVERY ====="

python - <<'PY'
import json
import socket
import os
from pathlib import Path

from framework.metadata.system_metadata import collect_system_metadata

metadata = collect_system_metadata()

metadata["execution_context"] = {
    "hostname": socket.gethostname(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "slurm_partition": os.environ.get("SLURM_JOB_PARTITION")
}

output_dir = Path("outputs/system_snapshots")
output_dir.mkdir(parents=True, exist_ok=True)

job_id = metadata["execution_context"]["slurm_job_id"]
output_file = output_dir / f"compute_node_{job_id}.json"

with output_file.open("w") as f:
    json.dump(metadata, f, indent=4)

print("Metadata saved to:", output_file)
print("GPU:", metadata["system"]["gpu"])
print("CPU:", metadata["system"]["cpu"])
print("System discovery completed.")
PY
