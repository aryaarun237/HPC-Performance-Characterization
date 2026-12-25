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


def discover_hpc_environment():
    """Discover Slurm and MPI availability."""

    return {
        "slurm_available": bool(shutil.which("sinfo")),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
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
