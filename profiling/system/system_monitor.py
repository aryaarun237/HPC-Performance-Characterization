
"""
Workload-aware system monitoring.

Runs an AI/ML workload while collecting system metrics
through the unified SystemProfiler.
"""

import json
import subprocess
import threading
import time

from datetime import datetime, timezone
from pathlib import Path

from profiling.system.system_profiler import SystemProfiler


class SystemMonitor:

    def __init__(self):
        self.profiler = SystemProfiler()
        self.stop_event = threading.Event()
        self.samples = []
        self.errors = []
        self.monitor_thread = None
        self.running = False

    def validate(self):
        """Validate the system profiling environment."""

        return self.profiler.validate()

    def _monitor_loop(self, interval, count):
        """Collect system metrics in the background."""

        while not self.stop_event.is_set():

            timestamp = datetime.now(
                timezone.utc
            ).isoformat()

            try:
                result = self.profiler.collect(
                    interval=interval,
                    count=count
                )

                self.samples.append({
                    "timestamp": timestamp,
                    "status": result["status"],
                    "tools": result["tools"],
                    "errors": result["errors"]
                })

            except Exception as exc:
                self.errors.append({
                    "timestamp": timestamp,
                    "error": str(exc)
                })

            # Avoid unnecessary busy looping.
            self.stop_event.wait(0.1)

    def run(
        self,
        command,
        interval=1,
        count=2,
        timeout=None,
        output_file="outputs/system_profiling/workload_monitor.json"
    ):
        """
        Execute a workload while collecting system metrics.

        command: List of command arguments.
        interval: Sampling interval in seconds.
        count: Samples collected per adapter per cycle.
        timeout: Optional workload timeout in seconds.
        """

        if not isinstance(command, (list, tuple)) or not command:
            raise ValueError(
                "command must be a non-empty list or tuple."
            )

        if not isinstance(interval, int) or interval <= 0:
            raise ValueError(
                "interval must be a positive integer."
            )

        if not isinstance(count, int) or count <= 0:
            raise ValueError(
                "count must be a positive integer."
            )

        if self.running:
            raise RuntimeError(
                "System monitor is already running."
            )

        self.samples = []
        self.errors = []
        self.stop_event.clear()
        self.running = True

        workload_start = None
        workload_end = None
        return_code = None
        stdout = ""
        stderr = ""
        workload_error = None

        try:
            # Start monitoring thread.
            self.monitor_thread = threading.Thread(
                target=self._monitor_loop,
                args=(interval, count),
                daemon=True
            )

            self.monitor_thread.start()

            # Start workload.
            workload_start = datetime.now(
                timezone.utc
            ).isoformat()

            start_time = time.monotonic()

            process = subprocess.Popen(
                list(command),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )

            try:
                stdout, stderr = process.communicate(
                    timeout=timeout
                )

            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()

                workload_error = (
                    f"Workload exceeded timeout of {timeout} seconds."
                )

            return_code = process.returncode

            if return_code != 0 and workload_error is None:
                workload_error = (
                    f"Workload exited with return code {return_code}."
                )

            execution_time = round(
                time.monotonic() - start_time, 3
            )

            workload_end = datetime.now(
                timezone.utc
            ).isoformat()

        except Exception as exc:
            execution_time = None
            workload_error = str(exc)

        finally:
            # Stop monitoring and wait for current collection.
            self.stop_event.set()

            if self.monitor_thread is not None:
                self.monitor_thread.join()

            self.running = False

        result = {
            "component": "System Monitor",
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "workload": {
                "command": list(command),
                "start_time": workload_start,
                "end_time": workload_end,
                "execution_time_seconds": execution_time,
                "return_code": return_code,
                "status": (
                    "completed"
                    if workload_error is None
                    else "failed"
                ),
                "error": workload_error,
                "stdout": stdout,
                "stderr": stderr
            },
            "monitoring": {
                "status": (
                    "success" if self.samples else "failed"
                ),
                "number_of_collection_cycles": len(
                    self.samples
                ),
                "samples": self.samples,
                "errors": self.errors
            }
        }

        # Save consolidated report.
        path = Path(output_file)
        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4)

        return result

    def collect_results(self):
        """Return monitoring samples."""

        if not self.samples:
            raise RuntimeError(
                "No monitoring samples available."
            )

        return self.samples
