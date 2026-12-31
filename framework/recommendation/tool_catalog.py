
"""
Catalogue of benchmark and profiling tool capabilities.

This catalogue describes tool capabilities and requirements.
Availability is checked separately by the recommendation engine.
"""

TOOL_CATALOG = {

    "pytorch_profiler": {
        "category": "application_profiling",
        "purpose": "Analyze PyTorch operators, CPU/GPU activity and execution time.",
        "capabilities": [
            "application_profiling",
            "cpu_profiling",
            "gpu_profiling"
        ],
        "supported_frameworks": ["pytorch"],
        "workload_characteristics": [
            "compute_intensive",
            "gpu_workload",
            "deep_learning"
        ],
        "requirements": ["pytorch"],
        "availability_check": "python_package",
        "priority": "high"
    },

    "nvidia_smi": {
        "category": "system_profiling",
        "purpose": "Monitor GPU utilization, memory and device activity.",
        "capabilities": [
            "gpu_monitoring",
            "gpu_memory_monitoring"
        ],
        "supported_frameworks": ["pytorch", "tensorflow", "any"],
        "workload_characteristics": ["gpu_workload"],
        "requirements": ["nvidia_gpu", "nvidia_smi"],
        "availability_check": "system_command",
        "priority": "high"
    },

    "darshan": {
        "category": "application_profiling",
        "purpose": "Characterize application file I/O behaviour.",
        "capabilities": ["application_io_profiling"],
        "supported_frameworks": ["any"],
        "workload_characteristics": [
            "io_intensive",
            "data_intensive"
        ],
        "requirements": ["darshan"],
        "availability_check": "system_command",
        "priority": "medium"
    },

    "fio": {
        "category": "benchmarking",
        "purpose": "Measure storage throughput and latency.",
        "capabilities": ["storage_benchmarking"],
        "supported_frameworks": ["any"],
        "workload_characteristics": [
            "io_intensive",
            "data_intensive"
        ],
        "requirements": ["fio"],
        "availability_check": "system_command",
        "priority": "medium"
    },

    "ior": {
        "category": "benchmarking",
        "purpose": "Measure parallel filesystem performance.",
        "capabilities": ["parallel_filesystem_benchmarking"],
        "supported_frameworks": ["any"],
        "workload_characteristics": [
            "io_intensive",
            "parallel_workload"
        ],
        "requirements": ["ior"],
        "availability_check": "system_command",
        "priority": "medium"
    },

    "perf": {
        "category": "system_profiling",
        "purpose": "Analyze CPU performance and hardware events.",
        "capabilities": ["cpu_profiling", "hardware_event_profiling"],
        "supported_frameworks": ["any"],
        "workload_characteristics": [
            "compute_intensive",
            "cpu_workload"
        ],
        "requirements": ["perf"],
        "availability_check": "system_command",
        "priority": "medium"
    }
}
