
"""
System profiling adapter for iostat.

Collects CPU and disk I/O statistics using sysstat iostat
and returns structured JSON-compatible results.
"""

import json
import shutil
import subprocess
from datetime import datetime, timezone


class IostatAdapter:

    def __init__(self, executable="iostat"):
        self.executable = executable
        self.results = None

    def validate(self):
        """Check whether iostat is available."""

        executable_path = shutil.which(self.executable)

        if executable_path is None:
            raise FileNotFoundError(
                "iostat is not installed or not available in PATH."
            )

        return {
            "status": "available",
            "executable": executable_path
        }

    def collect(self, interval=1, count=2):
        """Execute iostat and collect JSON statistics."""

        if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
            raise ValueError("interval must be a positive integer.")

        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("count must be a positive integer.")

        self.validate()

        command = [
            self.executable,
            "-x",
            "-o",
            "JSON",
            str(interval),
            str(count)
        ]

        try:
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=interval * count + 30,
                check=False
            )

        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("iostat collection timed out.") from exc

        if process.returncode != 0:
            raise RuntimeError(
                f"iostat execution failed: {process.stderr.strip()}"
            )

        if not process.stdout.strip():
            raise RuntimeError("iostat returned empty output.")

        self.results = self.parse_output(process.stdout)

        return self.results

    def parse_output(self, output):
        """Parse iostat JSON output into structured metrics."""

        try:
            data = json.loads(output)

        except json.JSONDecodeError as exc:
            raise ValueError("Invalid iostat JSON output.") from exc

        sysstat = data.get("sysstat", {})
        hosts = sysstat.get("hosts", [])

        if not hosts:
            raise ValueError("No host statistics found in iostat output.")

        host = hosts[0]

        statistics = host.get("statistics", [])

        if not statistics:
            raise ValueError("No statistics samples found.")

        samples = []

        for index, report in enumerate(statistics):

            cpu_data = report.get("avg-cpu", {})

            cpu_metrics = {
                key: float(value)
                for key, value in cpu_data.items()
            }

            disk_data = report.get("disk", [])

            devices = []

            for disk in disk_data:

                device_name = disk.get("disk_device")

                if not device_name:
                    continue

                metrics = {}

                for key, value in disk.items():

                    if key == "disk_device":
                        continue

                    try:
                        metrics[key] = float(value)
                    except (TypeError, ValueError):
                        metrics[key] = value

                devices.append({
                    "device": device_name,
                    "metrics": metrics
                })

            samples.append({
                "sample_index": index + 1,
                "sample_type": (
                    "since_boot"
                    if index == 0
                    else "interval"
                ),
                "cpu": cpu_metrics,
                "devices": devices
            })

        return {
            "tool": "iostat",
            "status": "success",
            "collected_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "host": {
                "nodename": host.get("nodename"),
                "sysname": host.get("sysname"),
                "release": host.get("release"),
                "machine": host.get("machine"),
                "number_of_cpus": host.get("number-of-cpus")
            },
            "samples": samples
        }

    def collect_results(self):
        """Return previously collected statistics."""

        if self.results is None:
            raise RuntimeError(
                "No iostat results available. Run collect() first."
            )

        return self.results
