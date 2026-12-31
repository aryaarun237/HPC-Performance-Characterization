
"""
Collect and structure HPC system metadata.
"""

from datetime import datetime, timezone

from framework.discovery.system_discovery import discover_system


def collect_system_metadata():
    """Collect hardware and current execution environment metadata."""

    system = discover_system()
    hpc = system.get("hpc_environment", {})
    allocation = hpc.get("slurm_allocation", {})

    execution_context = {
        "hostname": __import__("socket").gethostname(),
        "inside_slurm_job": allocation.get("inside_slurm_job", False),
        "slurm_job_id": allocation.get("job_id"),
        "partition": allocation.get("partition"),
        "node_list": allocation.get("node_list"),
        "allocated_cpus": allocation.get("allocated_cpus"),
        "cpus_per_task": allocation.get("cpus_per_task"),
        "allocated_gpus": allocation.get("allocated_gpus"),
        "memory_limit": allocation.get("memory_limit"),
        "account": allocation.get("account"),
        "qos": allocation.get("qos"),
    }

    return {
        "schema_version": "1.1",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "system": system,
        "execution_context": execution_context,
    }
