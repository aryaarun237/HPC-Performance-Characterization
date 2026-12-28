
"""
Unified System Profiler.

Coordinates all system profiling adapters.
"""

from datetime import datetime, timezone

from profiling.system.iostat_adapter import IostatAdapter
from profiling.system.pidstat_adapter import PidstatAdapter
from profiling.system.vmstat_adapter import VmstatAdapter
from profiling.system.nvidia_smi_adapter import NvidiaSmiAdapter
from profiling.system.network_adapter import NetworkAdapter


class SystemProfiler:

    def __init__(self):
        self.adapters = {
            "iostat": IostatAdapter(),
            "pidstat": PidstatAdapter(),
            "vmstat": VmstatAdapter(),
            "nvidia_smi": NvidiaSmiAdapter(),
            "network": NetworkAdapter()
        }

        self.results = {}

    def validate(self):
        """Validate all profiling tools."""

        availability = {}

        for name, adapter in self.adapters.items():

            try:
                availability[name] = adapter.validate()

            except Exception as exc:
                availability[name] = {
                    "status": "error",
                    "message": str(exc)
                }

        return availability

    def collect(
        self,
        interval=1,
        count=3,
        strict=False
    ):
        """Collect metrics from all available adapters."""

        if not isinstance(interval, int) or interval <= 0:
            raise ValueError(
                "interval must be a positive integer."
            )

        if not isinstance(count, int) or count <= 0:
            raise ValueError(
                "count must be a positive integer."
            )

        collected = {}
        errors = {}

        for name, adapter in self.adapters.items():

            try:
                validation = adapter.validate()

                if validation.get("status") != "available":
                    raise RuntimeError(
                        validation.get("reason", "Tool unavailable")
                    )

                collected[name] = adapter.collect(
                    interval=interval,
                    count=count
                )

            except Exception as exc:

                errors[name] = str(exc)

                if strict:
                    raise

        self.results = {
            "project": "HPC Performance Characterization Framework",
            "component": "System Profiling",
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "status": (
                "success"
                if not errors
                else "partial_success"
                if collected
                else "failed"
            ),
            "tools": collected,
            "errors": errors
        }

        return self.results

    def collect_results(self):
        """Return unified profiling results."""

        if not self.results:
            raise RuntimeError(
                "No profiling results available. "
                "Run collect() first."
            )

        return self.results
