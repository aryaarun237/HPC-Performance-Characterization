
"""
NVIDIA GPU System Profiling Adapter.

Collects GPU utilization, memory, temperature,
and power consumption using nvidia-smi.
"""

import csv
import io
import shutil
import subprocess
import time
from datetime import datetime, timezone


class NvidiaSmiAdapter:

    def __init__(self, executable="nvidia-smi"):
        self.executable = executable
        self.results = None

    # --------------------------------------------------
    # 1. Validate NVIDIA SMI availability
    # --------------------------------------------------

    def validate(self):
        executable_path = shutil.which(self.executable)

        if executable_path is None:
            raise FileNotFoundError(
                "nvidia-smi is not installed or unavailable."
            )

        process = subprocess.run(
            [executable_path],
            capture_output=True,
            text=True,
            timeout=15,
            check=False
        )

        if process.returncode != 0:
            raise RuntimeError(
                process.stderr.strip() or
                "Unable to communicate with NVIDIA GPU."
            )

        return {
            "status": "available",
            "executable": executable_path
        }

    # --------------------------------------------------
    # 2. Parse numeric values
    # --------------------------------------------------

    @staticmethod
    def parse_number(value):
        value = value.strip()

        if not value or value.upper() in ("N/A", "[N/A]"):
            return None

        try:
            return float(value)
        except ValueError:
            return None

    # --------------------------------------------------
    # 3. Collect GPU metrics
    # --------------------------------------------------

    def collect(self, interval=1, count=2):

        if (
            not isinstance(interval, int)
            or isinstance(interval, bool)
            or interval < 1
        ):
            raise ValueError(
                "interval must be a positive integer."
            )

        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1
        ):
            raise ValueError(
                "count must be a positive integer."
            )

        validation = self.validate()

        command = [
            validation["executable"],
            "--query-gpu=name,utilization.gpu,"
            "memory.used,memory.total,"
            "temperature.gpu,power.draw",
            "--format=csv,noheader,nounits"
        ]

        samples = []

        for index in range(count):

            try:
                process = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=False
                )

            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    "GPU metric collection timed out."
                ) from exc

            if process.returncode != 0:
                raise RuntimeError(
                    process.stderr.strip() or
                    "nvidia-smi collection failed."
                )

            reader = csv.reader(io.StringIO(process.stdout))
            devices = []

            for row in reader:

                if len(row) != 6:
                    continue

                name, utilization, memory_used, memory_total, temperature, power = row

                devices.append({
                    "gpu_name": name.strip(),
                    "gpu_utilization_percent": self.parse_number(
                        utilization
                    ),
                    "memory_used_mb": self.parse_number(
                        memory_used
                    ),
                    "memory_total_mb": self.parse_number(
                        memory_total
                    ),
                    "temperature_celsius": self.parse_number(
                        temperature
                    ),
                    "power_draw_watts": self.parse_number(
                        power
                    )
                })

            if not devices:
                raise ValueError(
                    "No valid GPU records found in nvidia-smi output."
                )

            samples.append({
                "sample_index": index + 1,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "devices": devices
            })

            if index < count - 1:
                time.sleep(interval)

        self.results = {
            "tool": "nvidia-smi",
            "status": "success",
            "collected_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "number_of_samples": len(samples),
            "samples": samples
        }

        return self.results

    # --------------------------------------------------
    # 4. Retrieve collected results
    # --------------------------------------------------

    def collect_results(self):

        if self.results is None:
            raise RuntimeError(
                "No NVIDIA GPU results available. "
                "Run collect() first."
            )

        return self.results


# ------------------------------------------------------
# 5. Standalone execution
# ------------------------------------------------------

if __name__ == "__main__":

    adapter = NvidiaSmiAdapter()

    try:
        print("Validating NVIDIA GPU...")
        print(adapter.validate())

        print("\nCollecting GPU metrics...")

        results = adapter.collect(
            interval=1,
            count=2
        )

        print("\nCollection successful.")

        for sample in results["samples"]:

            print("\nSample:", sample["sample_index"])

            for device in sample["devices"]:

                for metric, value in device.items():
                    print(f"{metric}: {value}")

    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print("GPU profiling error:", exc)
