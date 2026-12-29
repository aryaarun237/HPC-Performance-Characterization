
"""
Workload-aware concurrent system monitoring.

Collects system metrics from all registered adapters concurrently
while an application workload executes.
"""

import json
import subprocess
import threading
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from profiling.system.system_profiler import SystemProfiler


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class SystemMonitor:

    def __init__(self):
        self.profiler = SystemProfiler()
        self.stop_event = threading.Event()
        self.samples = []
        self.errors = []
        self.monitor_thread = None
        self.running = False
        self.lock = threading.Lock()

    def validate(self):
        return self.profiler.validate()

    def _collect_adapter(self, name, adapter, interval, count):
        started = time.monotonic()
        started_at = utc_now()

        try:
            validation = adapter.validate()

            if validation.get("status") != "available":
                raise RuntimeError(
                    validation.get("reason", "Tool unavailable")
                )

            metrics = adapter.collect(
                interval=interval,
                count=count
            )

            return {
                "status": "success",
                "started_at": started_at,
                "finished_at": utc_now(),
                "duration_seconds": round(
                    time.monotonic() - started, 4
                ),
                "metrics": metrics
            }

        except Exception as exc:
            return {
                "status": "failed",
                "started_at": started_at,
                "finished_at": utc_now(),
                "duration_seconds": round(
                    time.monotonic() - started, 4
                ),
                "error": str(exc)
            }

    def _collect_cycle(self, interval, count):

        cycle_start = time.monotonic()

        cycle = {
            "cycle_number": len(self.samples) + 1,
            "started_at": utc_now(),
            "tools": {}
        }

        adapters = self.profiler.adapters

        with ThreadPoolExecutor(
            max_workers=len(adapters)
        ) as executor:

            futures = {
                executor.submit(
                    self._collect_adapter,
                    name,
                    adapter,
                    interval,
                    count
                ): name
                for name, adapter in adapters.items()
            }

            for future in as_completed(futures):
                name = futures[future]

                try:
                    cycle["tools"][name] = future.result()
                except Exception as exc:
                    cycle["tools"][name] = {
                        "status": "failed",
                        "error": str(exc)
                    }

        cycle_end = time.monotonic()

        cycle["finished_at"] = utc_now()
        cycle["duration_seconds"] = round(
            cycle_end - cycle_start, 4
        )

        cycle["_start_monotonic"] = cycle_start
        cycle["_end_monotonic"] = cycle_end

        with self.lock:
            self.samples.append(cycle)

    def _monitor_loop(self, interval, count):

        while not self.stop_event.is_set():

            try:
                self._collect_cycle(interval, count)

            except Exception as exc:
                with self.lock:
                    self.errors.append({
                        "timestamp": utc_now(),
                        "error": str(exc)
                    })

            if self.stop_event.wait(0.1):
                break

    def run(
        self,
        command,
        interval=1,
        count=2,
        timeout=None,
        output_file="outputs/system_profiling/workload_monitor.json"
    ):

        if not isinstance(command, (list, tuple)) or not command:
            raise ValueError("command must be a non-empty list or tuple.")

        if not isinstance(interval, int) or interval <= 0:
            raise ValueError("interval must be a positive integer.")

        if not isinstance(count, int) or count <= 0:
            raise ValueError("count must be a positive integer.")

        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive.")

        if self.running:
            raise RuntimeError("System monitor is already running.")

        self.samples = []
        self.errors = []
        self.stop_event.clear()
        self.running = True

        process = None
        stdout = ""
        stderr = ""
        return_code = None
        workload_error = None
        workload_start = None
        workload_end = None
        execution_time = None
        workload_start_mono = None
        workload_end_mono = None

        try:
            self.monitor_thread = threading.Thread(
                target=self._monitor_loop,
                args=(interval, count),
                daemon=True
            )

            self.monitor_thread.start()

            workload_start = utc_now()
            workload_start_mono = time.monotonic()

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

            workload_end_mono = time.monotonic()
            workload_end = utc_now()

            execution_time = round(
                workload_end_mono - workload_start_mono, 4
            )

            return_code = process.returncode

            if return_code != 0 and workload_error is None:
                workload_error = (
                    f"Workload exited with return code {return_code}."
                )

        except Exception as exc:
            workload_error = str(exc)

            if process is not None and process.poll() is None:
                process.kill()
                stdout, stderr = process.communicate()

            workload_end_mono = time.monotonic()
            workload_end = utc_now()

            if workload_start_mono is not None:
                execution_time = round(
                    workload_end_mono - workload_start_mono, 4
                )

            if process is not None:
                return_code = process.returncode

        finally:
            self.stop_event.set()

            if self.monitor_thread is not None:
                self.monitor_thread.join()

            self.running = False

        # Identify collection cycles that overlap the workload.
        for sample in self.samples:

            start = sample.pop("_start_monotonic")
            end = sample.pop("_end_monotonic")

            overlaps = (
                workload_start_mono is not None
                and workload_end_mono is not None
                and start <= workload_end_mono
                and end >= workload_start_mono
            )

            sample["overlaps_workload"] = overlaps
            sample["measurement_scope"] = (
                "workload" if overlaps else "outside_workload"
            )

        successful = sum(
            1 for sample in self.samples
            if any(
                tool.get("status") == "success"
                for tool in sample["tools"].values()
            )
        )

        monitoring_status = (
            "success"
            if successful == len(self.samples) and successful > 0
            else "partial_success"
            if successful > 0
            else "failed"
        )

        result = {
            "component": "System Monitor",
            "timestamp": utc_now(),

            "workload": {
                "command": list(command),
                "start_time": workload_start,
                "end_time": workload_end,
                "execution_time_seconds": execution_time,
                "return_code": return_code,
                "status": (
                    "completed"
                    if workload_error is None and return_code == 0
                    else "failed"
                ),
                "error": workload_error,
                "stdout": stdout,
                "stderr": stderr
            },

            "monitoring": {
                "status": monitoring_status,
                "collection_method": "concurrent",
                "requested_interval_seconds": interval,
                "requested_samples_per_tool": count,
                "number_of_collection_cycles": len(self.samples),
                "samples": self.samples,
                "errors": self.errors
            }
        }

        path = Path(output_file)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4)

        return result

    def collect_results(self):

        if not self.samples:
            raise RuntimeError("No monitoring samples available.")

        return self.samples
