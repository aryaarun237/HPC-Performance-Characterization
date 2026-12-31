
"""
Workload-aware concurrent system monitoring.

Runs all registered profiling adapters concurrently
while a workload executes.

Generates:
- Individual JSON report for every profiling tool.
- One unified JSON report.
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

    def _write_json(self, path, data):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, default=str)

    def _generate_reports(
        self,
        run_directory,
        run_id,
        workload,
        interval,
        count
    ):

        tool_names = list(self.profiler.adapters.keys())

        individual_reports = {}
        successful_runs = 0
        failed_runs = 0

        for tool_name in tool_names:

            tool_samples = []

            for cycle in self.samples:

                tool_result = cycle["tools"].get(
                    tool_name,
                    {
                        "status": "failed",
                        "error": "No result recorded"
                    }
                )

                record = {
                    "cycle_number": cycle["cycle_number"],
                    "cycle_started_at": cycle["started_at"],
                    "cycle_finished_at": cycle["finished_at"],
                    "overlaps_workload": cycle.get(
                        "overlaps_workload", False
                    ),
                    "measurement_scope": cycle.get(
                        "measurement_scope",
                        "unknown"
                    ),
                    "result": tool_result
                }

                tool_samples.append(record)

                if tool_result.get("status") == "success":
                    successful_runs += 1
                else:
                    failed_runs += 1

            tool_success = sum(
                1 for item in tool_samples
                if item["result"].get("status") == "success"
            )

            tool_status = (
                "success"
                if tool_success == len(tool_samples)
                and tool_success > 0
                else "partial_success"
                if tool_success > 0
                else "failed"
            )

            report = {
                "run_id": run_id,
                "tool": tool_name,
                "status": tool_status,
                "workload": workload,
                "number_of_cycles": len(tool_samples),
                "successful_collections": tool_success,
                "failed_collections": (
                    len(tool_samples) - tool_success
                ),
                "requested_interval_seconds": interval,
                "requested_samples_per_tool": count,
                "samples": tool_samples
            }

            report_path = (
                run_directory
                / tool_name
                / f"{tool_name}_results.json"
            )

            self._write_json(report_path, report)

            individual_reports[tool_name] = str(report_path)

        unified_report = {
            "component": "HPC Performance Characterization Framework",
            "run_id": run_id,
            "generated_at": utc_now(),
            "workload": workload,
            "monitoring": {
                "collection_method": "concurrent",
                "number_of_collection_cycles": len(self.samples),
                "successful_tool_runs": successful_runs,
                "failed_tool_runs": failed_runs,
                "total_tool_runs": (
                    successful_runs + failed_runs
                ),
                "errors": self.errors
            },
            "individual_reports": individual_reports,
            "tool_results": {
                name: [
                    cycle["tools"].get(name, {
                        "status": "failed",
                        "error": "No result recorded"
                    })
                    for cycle in self.samples
                ]
                for name in tool_names
            }
        }

        self._write_json(
            run_directory / "unified_report.json",
            unified_report
        )

        return {
            "report_directory": str(run_directory),
            "individual_reports": individual_reports,
            "unified_report": str(
                run_directory / "unified_report.json"
            ),
            "successful_tool_runs": successful_runs,
            "failed_tool_runs": failed_runs
        }

    def run(
        self,
        command,
        interval=1,
        count=2,
        timeout=None,
        output_file="outputs/system_profiling/workload_monitor.json",
        run_name="workload"
    ):

        if not isinstance(command, (list, tuple)) or not command:
            raise ValueError(
                "command must be a non-empty list or tuple."
            )

        if not isinstance(interval, int) or interval <= 0:
            raise ValueError("interval must be positive.")

        if not isinstance(count, int) or count <= 0:
            raise ValueError("count must be positive.")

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
                workload_end_mono - workload_start_mono,
                4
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
                    workload_end_mono - workload_start_mono,
                    4
                )

            if process is not None:
                return_code = process.returncode

        finally:

            self.stop_event.set()

            if self.monitor_thread is not None:
                self.monitor_thread.join()

            self.running = False

        # Mark collection cycles that overlap workload execution.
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

        workload = {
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
        }

        successful_cycles = sum(
            1 for sample in self.samples
            if any(
                tool.get("status") == "success"
                for tool in sample["tools"].values()
            )
        )

        monitoring_status = (
            "success"
            if successful_cycles == len(self.samples)
            and successful_cycles > 0
            else "partial_success"
            if successful_cycles > 0
            else "failed"
        )

        # Create unique report directory.
        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S")

        run_id = f"{run_name}_run_{timestamp}"

        run_directory = (
            Path("outputs")
            / "system_profiling"
            / run_id
        )

        run_directory.mkdir(
            parents=True,
            exist_ok=False
        )

        report_info = self._generate_reports(
            run_directory,
            run_id,
            workload,
            interval,
            count
        )

        result = {
            "component": "System Monitor",
            "timestamp": utc_now(),
            "run_id": run_id,
            "workload": workload,
            "monitoring": {
                "status": monitoring_status,
                "collection_method": "concurrent",
                "requested_interval_seconds": interval,
                "requested_samples_per_tool": count,
                "number_of_collection_cycles": len(self.samples),
                "samples": self.samples,
                "errors": self.errors,
                "successful_tool_runs": report_info[
                    "successful_tool_runs"
                ],
                "failed_tool_runs": report_info[
                    "failed_tool_runs"
                ]
            },
            "report_directory": report_info["report_directory"],
            "individual_reports": report_info["individual_reports"],
            "unified_report": report_info["unified_report"]
        }

        # Also preserve the requested top-level monitor report.
        self._write_json(output_file, result)

        print("\nProfiling reports generated.")
        print("Run ID:", run_id)
        print("Report directory:", run_directory)

        for name, path in report_info["individual_reports"].items():
            print(f"{name}: {path}")

        print("Unified report:", report_info["unified_report"])

        return result

    def collect_results(self):

        if not self.samples:
            raise RuntimeError(
                "No monitoring samples available."
            )

        return self.samples
