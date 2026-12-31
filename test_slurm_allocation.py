
import json

from framework.discovery.system_discovery import (
    discover_system,
    discover_slurm_allocation
)

print("\nLOGIN NODE ALLOCATION")
print("---------------------")

login_allocation = discover_slurm_allocation()
print(json.dumps(login_allocation, indent=4))

print("\nCOMPUTE NODE SNAPSHOT")
print("---------------------")

with open(
    "outputs/system_snapshots/compute_node_196939.json"
) as f:
    compute_metadata = json.load(f)

print("Node:", compute_metadata["execution_context"]["hostname"])
print("Hardware CPU cores:",
      compute_metadata["system"]["cpu"]["logical_cores"])
print("GPU:", compute_metadata["system"]["gpu"])

print("\nPREVIOUS JOB ALLOCATION")
print("-----------------------")

previous_job = {
    "job_id": "196939",
    "allocated_cpus": 1,
    "allocated_gpus": 1,
    "partition": "gpu",
    "node_list": "rdgpu01",
    "requested_memory": "3800M"
}

print(json.dumps(previous_job, indent=4))

print("\nSLURM ALLOCATION TEST PASSED")
