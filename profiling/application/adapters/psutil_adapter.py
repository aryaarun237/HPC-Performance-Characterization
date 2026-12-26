#!/usr/bin/env python3
"""Monitor a workload and its child processes using psutil."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(
        description="Run a workload while sampling CPU and memory."
    )
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    command = args.command
    if command and command[0] == "--":
        command = command[1:]

    if not command:
        parser.error(
            "Provide a workload command after --, for example: "
            "-- python3 workload/resnet50_cifar10/run_workload.py"
        )
    if args.interval <= 0:
        parser.error("--interval must be greater than zero")

    run_id = os.environ.get(
        "HPC_PROFILE_RUN_ID",
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    output_dir = args.output_dir or (
        ROOT / "results" / "parsed" / "psutil" / run_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "process_metrics.csv"
    summary_path = output_dir / "summary.json"

    samples = []
    start_wall = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    print("psutil monitoring enabled")
    print("Workload:", " ".join(command))
    print("CSV output:", csv_path)

    with subprocess.Popen(command) as child:
        root_process = psutil.Process(child.pid)
        root_process.cpu_percent(interval=None)

        try:
            while child.poll() is None:
                sample_time = time.time()
                processes = []

                try:
                    processes = [root_process] + root_process.children(
                        recursive=True
                    )
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    processes = []

                cpu_percent = 0.0
                rss_bytes = 0
                process_count = 0

                for proc in processes:
                    try:
                        cpu_percent += proc.cpu_percent(interval=None)
                        rss_bytes += proc.memory_info().rss
                        process_count += 1
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue

                system_cpu = psutil.cpu_percent(interval=None)
                system_memory = psutil.virtual_memory()

                samples.append({
                    "timestamp_unix": sample_time,
                    "elapsed_seconds": round(
                        time.perf_counter() - start, 3
                    ),
                    "process_cpu_percent": round(cpu_percent, 2),
                    "process_rss_bytes": rss_bytes,
                    "process_rss_mb": round(
                        rss_bytes / (1024 * 1024), 2
                    ),
                    "process_count": process_count,
                    "system_cpu_percent": round(system_cpu, 2),
                    "system_memory_percent": system_memory.percent,
                    "system_memory_available_bytes":
                        system_memory.available,
                })

                time.sleep(args.interval)

        except KeyboardInterrupt:
            child.terminate()
            child.wait()
            raise

        exit_code = child.wait()

    duration = time.perf_counter() - start

    fields = [
        "timestamp_unix",
        "elapsed_seconds",
        "process_cpu_percent",
        "process_rss_bytes",
        "process_rss_mb",
        "process_count",
        "system_cpu_percent",
        "system_memory_percent",
        "system_memory_available_bytes",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(samples)

    def average(field):
        values = [row[field] for row in samples]
        return round(sum(values) / len(values), 2) if values else None

    summary = {
        "schema_version": "1.0",
        "tool": "psutil",
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "started_at": start_wall,
        "command": command,
        "exit_code": exit_code,
        "duration_seconds": round(duration, 3),
        "sample_interval_seconds": args.interval,
        "sample_count": len(samples),
        "average_process_cpu_percent": average(
            "process_cpu_percent"
        ),
        "peak_process_cpu_percent": max(
            (row["process_cpu_percent"] for row in samples),
            default=None,
        ),
        "average_process_rss_mb": average("process_rss_mb"),
        "peak_process_rss_mb": max(
            (row["process_rss_mb"] for row in samples),
            default=None,
        ),
        "average_system_cpu_percent": average(
            "system_cpu_percent"
        ),
        "average_system_memory_percent": average(
            "system_memory_percent"
        ),
        "outputs": {
            "csv": str(csv_path),
            "summary_json": str(summary_path),
        },
    }

    summary_path.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
