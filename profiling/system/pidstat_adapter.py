
"""
System Profiling Adapter for pidstat.

Collects per-process CPU and memory statistics using
the Linux sysstat pidstat utility.

Supported metrics:
- Process ID (PID)
- User ID (UID)
- Process command
- CPU utilization
- User and system CPU time
- Minor and major page faults
- Virtual memory size (VSZ)
- Resident memory size (RSS)
- Memory utilization
"""

import shutil
import subprocess
from datetime import datetime, timezone


class PidstatAdapter:

    def __init__(self, executable="pidstat"):
        self.executable = executable
        self.results = None

    # --------------------------------------------------
    # 1. Validate pidstat availability
    # --------------------------------------------------

    def validate(self):
        """Check whether pidstat is installed."""

        executable_path = shutil.which(self.executable)

        if executable_path is None:
            raise FileNotFoundError(
                "pidstat is not installed or unavailable in PATH."
            )

        return {
            "status": "available",
            "executable": executable_path
        }

    # --------------------------------------------------
    # 2. Collect process statistics
    # --------------------------------------------------

    def collect(self, interval=1, count=2):
        """Execute pidstat and collect CPU/memory statistics."""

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

        self.validate()

        command = [
            self.executable,
            "-u",
            "-r",
            "-h",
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
            raise RuntimeError(
                "pidstat collection timed out."
            ) from exc

        if process.returncode != 0:
            raise RuntimeError(
                f"pidstat execution failed: "
                f"{process.stderr.strip()}"
            )

        if not process.stdout.strip():
            raise RuntimeError(
                "pidstat returned empty output."
            )

        self.results = self.parse_output(process.stdout)

        return self.results

    # --------------------------------------------------
    # 3. Parse pidstat text output
    # --------------------------------------------------

    def parse_output(self, output):
        """
        Parse pidstat text output.

        Supports timestamps with and without AM/PM.
        Preserves process command names containing spaces.
        """

        samples = []

        for line in output.splitlines():

            line = line.strip()

            if not line:
                continue

            # Skip column headers.
            if line.startswith("#"):
                continue

            raw_parts = line.split()

            if len(raw_parts) < 15:
                continue

            # Detect timestamps containing AM or PM.
            has_ampm = (
                len(raw_parts) > 1
                and raw_parts[1].upper() in ("AM", "PM")
            )

            time_columns = 2 if has_ampm else 1

            # Preserve the command name as one field.
            parts = line.split(
                maxsplit=time_columns + 13
            )

            if len(parts) < time_columns + 14:
                continue

            if has_ampm:
                timestamp = parts[0] + " " + parts[1]
            else:
                timestamp = parts[0]

            offset = time_columns

            try:
                uid = int(parts[offset])
                pid = int(parts[offset + 1])

                metrics = {
                    "cpu_user_percent": float(parts[offset + 2]),
                    "cpu_system_percent": float(parts[offset + 3]),
                    "cpu_guest_percent": float(parts[offset + 4]),
                    "cpu_wait_percent": float(parts[offset + 5]),
                    "cpu_percent": float(parts[offset + 6]),

                    "cpu_core": (
                        int(parts[offset + 7])
                        if parts[offset + 7].isdigit()
                        else None
                    ),

                    "minor_faults_per_second": float(
                        parts[offset + 8]
                    ),

                    "major_faults_per_second": float(
                        parts[offset + 9]
                    ),

                    "virtual_memory_kb": int(
                        parts[offset + 10]
                    ),

                    "resident_memory_kb": int(
                        parts[offset + 11]
                    ),

                    "memory_percent": float(
                        parts[offset + 12]
                    )
                }

            except (ValueError, IndexError):
                # Skip summary/header rows that are not
                # valid individual process records.
                continue

            command_name = parts[offset + 13]

            sample_type = (
                "average"
                if timestamp.lower().startswith("average")
                else "interval"
            )

            samples.append({
                "timestamp": timestamp,
                "sample_type": sample_type,
                "uid": uid,
                "pid": pid,
                "command": command_name,
                "metrics": metrics
            })

        if not samples:
            raise ValueError(
                "No valid process records found in pidstat output."
            )

        return {
            "tool": "pidstat",
            "status": "success",
            "collected_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "samples": samples
        }

    # --------------------------------------------------
    # 4. Retrieve collected results
    # --------------------------------------------------

    def collect_results(self):
        """Return previously collected process statistics."""

        if self.results is None:
            raise RuntimeError(
                "No pidstat results available. "
                "Run collect() first."
            )

        return self.results


# ------------------------------------------------------
# 5. Standalone execution
# ------------------------------------------------------

if __name__ == "__main__":

    adapter = PidstatAdapter()

    try:
        print("Validating pidstat...")
        print(adapter.validate())

        print("\nCollecting process statistics...")

        results = adapter.collect(
            interval=1,
            count=2
        )

        print("\nCollection successful.")
        print("Total process records:", len(results["samples"]))

        for process in results["samples"][:10]:

            print("\nPID:", process["pid"])
            print("Command:", process["command"])

            print(
                "CPU:",
                process["metrics"]["cpu_percent"],
                "%"
            )

            print(
                "RSS:",
                process["metrics"]["resident_memory_kb"],
                "KB"
            )

            print(
                "Memory:",
                process["metrics"]["memory_percent"],
                "%"
            )

    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print("Profiling error:", exc)
