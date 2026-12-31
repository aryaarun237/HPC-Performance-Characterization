
"""
Metadata-driven recommendation and execution-readiness checks.
"""

from framework.recommendation.tool_catalog import TOOL_CATALOG


def characterize_workload(workload_metadata):
    """Infer workload characteristics from configured metadata."""

    workload = workload_metadata.get("workload", {})
    dataset = workload_metadata.get("dataset", {})
    training = workload_metadata.get("training", {})

    framework = (workload.get("framework") or "").lower()
    model = (workload.get("model") or "").lower()

    characteristics = set()

    if framework in ["pytorch", "tensorflow"]:
        characteristics.add("deep_learning")

    if framework == "pytorch":
        characteristics.add("compute_intensive")

    train_samples = dataset.get("train_samples", 0)
    image_size = dataset.get("image_size", 0)
    channels = dataset.get("channels", 0)

    if train_samples and image_size and channels:
        if train_samples >= 10000:
            characteristics.add("data_intensive")

    batch_size = training.get("batch_size", 0)
    num_workers = training.get("num_workers", 0)

    if batch_size >= 64:
        characteristics.add("compute_intensive")

    if num_workers >= 2:
        characteristics.add("data_intensive")

    if model:
        characteristics.add("model_training")

    return sorted(characteristics)


def check_tool_installed(tool_name, details, system_metadata):
    """
    Check whether the tool's software and hardware requirements
    are available in the current execution environment.
    """

    system = system_metadata.get("system", {})
    execution_context = system_metadata.get("execution_context", {})

    requirements = details.get("requirements", [])
    tools = system.get("performance_tools", {})
    gpu = system.get("gpu", {})

    for requirement in requirements:

        # PyTorch installation
        if requirement == "pytorch":
            try:
                import torch

                if torch is None:
                    return False

            except ImportError:
                return False

        # NVIDIA GPU availability and Slurm allocation
        elif requirement == "nvidia_gpu":

            if not gpu.get("available", False):
                return False

            if execution_context.get("inside_slurm_job", False):
                allocated_gpus = execution_context.get(
                    "allocated_gpus"
                )

                if allocated_gpus is None or allocated_gpus <= 0:
                    return False

        # NVIDIA management utility
        elif requirement == "nvidia_smi":

            if not tools.get("nvidia-smi", False):
                return False

        # Other performance tools
        else:

            if not tools.get(requirement, False):
                return False

    return True


def recommend_tools(
    system_metadata,
    workload_metadata,
    registered_adapters=None
):
    """
    Recommend suitable tools and report their execution readiness.

    Checks:
    1. Workload suitability
    2. Software installation
    3. Hardware availability
    4. Slurm resource allocation
    5. Adapter registration
    """

    system = system_metadata.get("system", {})
    execution_context = system_metadata.get(
        "execution_context", {}
    )

    workload = workload_metadata.get("workload", {})

    framework = (workload.get("framework") or "").lower()

    registered_adapters = set(registered_adapters or [])

    characteristics = set(
        characterize_workload(workload_metadata)
    )

    # Determine GPU availability in the current execution context.
    if execution_context.get("inside_slurm_job", False):

        allocated_gpus = execution_context.get("allocated_gpus")

        gpu_available = (
            allocated_gpus is not None
            and allocated_gpus > 0
            and system.get("gpu", {}).get("available", False)
        )

    else:

        gpu_available = system.get(
            "gpu", {}
        ).get("available", False)

    if gpu_available:
        characteristics.add("gpu_workload")

    recommendations = []

    for tool_name, details in TOOL_CATALOG.items():

        supported_frameworks = details.get(
            "supported_frameworks", []
        )

        # Check framework compatibility.
        if (
            "any" not in supported_frameworks
            and framework not in supported_frameworks
        ):
            continue

        # Check workload characteristics.
        matched_characteristics = (
            characteristics
            & set(details.get("workload_characteristics", []))
        )

        if not matched_characteristics:
            continue

        suitable = True

        # Check software and hardware requirements.
        installed = check_tool_installed(
            tool_name,
            details,
            system_metadata
        )

        # Check adapter registration.
        adapter_registered = (
            tool_name in registered_adapters
        )

        # A tool is executable only when all checks pass.
        executable = (
            suitable
            and installed
            and adapter_registered
        )

        matched = ", ".join(
            sorted(matched_characteristics)
        )

        reason = (
            f"Matched workload characteristics: {matched}."
        )

        if not installed:
            reason += (
                " Required software or hardware is unavailable "
                "in the current execution environment."
            )

        elif not adapter_registered:
            reason += (
                " Tool adapter is not registered with the orchestrator."
            )

        else:
            reason += (
                " Tool is installed and its adapter is registered."
            )

        recommendations.append({
            "tool": tool_name,
            "category": details["category"],
            "purpose": details["purpose"],
            "priority": details["priority"],
            "reason": reason,
            "matched_characteristics": sorted(
                matched_characteristics
            ),
            "suitable": suitable,
            "installed": installed,
            "adapter_registered": adapter_registered,
            "executable": executable,
            "user_approval_required": True
        })

    return recommendations
