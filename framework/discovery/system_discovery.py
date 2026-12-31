"""
System discovery module for the HPC Performance Characterization Framework.
"""

import os
import platform
import shutil
import subprocess


def run_command(command):
    """Run a system command safely and return its output."""

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )

        if result.returncode == 0:
            return result.stdout.strip()

    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    return None


def discover_cpu():
    """Discover CPU information."""

    cpu_model = platform.processor() or "Unknown"
    logical_cores = os.cpu_count()

    physical_cores = None

    cpu_info = run_command(["lscpu"])

    if cpu_info:
        for line in cpu_info.splitlines():
            if line.startswith("Model name:"):
                cpu_model = line.split(":", 1)[1].strip()

            elif line.startswith("Core(s) per socket:"):
                cores_per_socket = int(line.split(":", 1)[1].strip())

            elif line.startswith("Socket(s):"):
                sockets = int(line.split(":", 1)[1].strip())

        try:
            physical_cores = cores_per_socket * sockets
        except UnboundLocalError:
            physical_cores = None

    return {
        "model": cpu_model,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
    }


def discover_memory():
    """Discover system memory information."""

    memory = {
        "total_kb": None,
        "available_kb": None,
    }

    try:
        with open("/proc/meminfo", "r") as file:
            for line in file:
                if line.startswith("MemTotal:"):
                    memory["total_kb"] = int(line.split()[1])

                elif line.startswith("MemAvailable:"):
                    memory["available_kb"] = int(line.split()[1])

    except (FileNotFoundError, PermissionError, ValueError):
        pass

    return memory


def discover_gpu():
    """Discover NVIDIA GPU information."""

    output = run_command([
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader",
    ])

    if not output:
        return {
            "available": False,
            "devices": [],
        }

    devices = []

    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]

        if len(parts) == 3:
            devices.append({
                "name": parts[0],
                "memory": parts[1],
                "driver_version": parts[2],
            })

    return {
        "available": bool(devices),
        "devices": devices,
    }



def discover_slurm_allocation():
    """Collect resources allocated to the current Slurm job."""

    job_id = os.environ.get("SLURM_JOB_ID")

    if not job_id:
        return {
            "inside_slurm_job": False,
            "job_id": None,
            "job_name": None,
            "partition": None,
            "node_list": None,
            "allocated_cpus": None,
            "cpus_per_task": None,
            "allocated_gpus": None,
            "memory_limit": None,
            "account": None,
            "qos": None,
        }

    allocation = {
        "inside_slurm_job": True,
        "job_id": job_id,
        "job_name": os.environ.get("SLURM_JOB_NAME"),
        "partition": os.environ.get("SLURM_JOB_PARTITION"),
        "node_list": os.environ.get("SLURM_JOB_NODELIST"),
        "allocated_cpus": None,
        "cpus_per_task": None,
        "allocated_gpus": None,
        "memory_limit": None,
        "account": os.environ.get("SLURM_JOB_ACCOUNT"),
        "qos": os.environ.get("SLURM_JOB_QOS"),
    }

    # CPU allocation
    cpus = os.environ.get("SLURM_CPUS_ON_NODE")

    if cpus:
        try:
            allocation["allocated_cpus"] = int(cpus)
        except ValueError:
            pass

    cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK")

    if cpus_per_task:
        try:
            allocation["cpus_per_task"] = int(cpus_per_task)
        except ValueError:
            pass

    # GPU allocation
    gpu_count = os.environ.get("SLURM_GPUS_ON_NODE")

    if gpu_count:
        try:
            allocation["allocated_gpus"] = int(gpu_count)
        except ValueError:
            allocation["allocated_gpus"] = gpu_count

    else:
        gpu_devices = os.environ.get("CUDA_VISIBLE_DEVICES")

        if gpu_devices and gpu_devices not in ["NoDevFiles", ""]:
            allocation["allocated_gpus"] = len(
                [device for device in gpu_devices.split(",") if device]
            )

    # Memory limit (Slurm environment variable, if available)
    allocation["memory_limit"] = (
        os.environ.get("SLURM_MEM_PER_NODE")
        or os.environ.get("SLURM_MEM_PER_CPU")
    )

    # Query Slurm for additional allocation information
    output = run_command([
        "scontrol",
        "show",
        "job",
        job_id
    ])

    if output:
        for field in output.split():

            if field.startswith("NumCPUs="):
                try:
                    allocation["allocated_cpus"] = int(
                        field.split("=", 1)[1]
                    )
                except ValueError:
                    pass

            elif field.startswith("CPUs/Task="):
                try:
                    allocation["cpus_per_task"] = int(
                        field.split("=", 1)[1]
                    )
                except ValueError:
                    pass

            elif field.startswith("ReqTRES="):
                tres = field.split("=", 1)[1]

                for item in tres.split(","):
                    if item.startswith("gres/gpu="):
                        try:
                            allocation["allocated_gpus"] = int(
                                item.split("=", 1)[1]
                            )
                        except ValueError:
                            pass

            elif field.startswith("MinMemoryCPU="):
                allocation["memory_limit"] = (
                    field.split("=", 1)[1]
                )

            elif field.startswith("Account="):
                allocation["account"] = field.split("=", 1)[1]

            elif field.startswith("QOS="):
                allocation["qos"] = field.split("=", 1)[1]

    return allocation


def discover_hpc_environment():
    """Discover Slurm, MPI and current job allocation."""

    return {
        "slurm_available": bool(shutil.which("sinfo")),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_allocation": discover_slurm_allocation(),
        "mpi_available": bool(
            shutil.which("mpirun") or shutil.which("mpiexec")
        ),
        "mpi_command": (
            shutil.which("mpirun") or shutil.which("mpiexec")
        ),
    }



def discover_performance_tools():
    """Check availability of common benchmark and profiling tools."""

    tools = [
        "fio",
        "ior",
        "mdtest",
        "darshan-parser",
        "perf",
        "iostat",
        "pidstat",
        "vmstat",
        "nvidia-smi",
    ]

    return {
        tool: shutil.which(tool) is not None
        for tool in tools
    }




def discover_storage():
    """Discover mounted filesystems and storage capacity."""

    output = run_command([
        "df",
        "-PT",
        "-k",
    ])

    filesystems = []

    if not output:
        return {"filesystems": filesystems}

    lines = output.splitlines()[1:]

    for line in lines:
        parts = line.split()

        if len(parts) < 7:
            continue

        filesystem, fs_type, total, used, available, usage, mount = parts[:7]

        filesystems.append({
            "filesystem": filesystem,
            "filesystem_type": fs_type,
            "total_kb": int(total),
            "used_kb": int(used),
            "available_kb": int(available),
            "usage_percent": usage,
            "mount_point": mount,
        })

    return {"filesystems": filesystems}

def discover_system():
    """Collect all available system information."""

    return {
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "distribution": platform.platform(),
            "architecture": platform.machine(),
        },
        "cpu": discover_cpu(),
        "memory": discover_memory(),
        "storage": discover_storage(),
        "gpu": discover_gpu(),
        "hpc_environment": discover_hpc_environment(),
        "performance_tools": discover_performance_tools(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(discover_system(), indent=4))
