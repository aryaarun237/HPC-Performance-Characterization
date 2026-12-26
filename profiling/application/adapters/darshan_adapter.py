#!/usr/bin/env python3
"""Run a workload with Darshan and preserve its profiling artifacts."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INSTALL = Path.home() / "opt/darshan/darshan-install"
LIBRARY = INSTALL / "lib/libdarshan.so"
PARSER = INSTALL / "bin/darshan-parser"
LOG_DIR = Path.home() / "opt/darshan/logs"

sys.path.insert(0, str(ROOT / "profiling/application/parsers"))
from darshan_parser import parse_report


def main():
    arg_parser = argparse.ArgumentParser(
        description="Profile an application with Darshan."
    )
    arg_parser.add_argument(
        "--", dest="unused", help=argparse.SUPPRESS, nargs="*"
    )
    arg_parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Workload command; separate options with --",
    )
    args = arg_parser.parse_args()
    command = args.command

    if command and command[0] == "--":
        command = command[1:]

    if not command:
        arg_parser.error(
            "Provide a workload command, for example: -- ./io_test"
        )

    if not LIBRARY.is_file():
        sys.exit(f"Darshan runtime library not found: {LIBRARY}")
    if not PARSER.is_file():
        sys.exit(f"Darshan parser not found: {PARSER}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    raw_root = ROOT / "results/raw/darshan"
    parsed_root = ROOT / "results/parsed/darshan"
    normalized_root = ROOT / "results/normalized/darshan"

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_dir = raw_root / run_id
    parsed_dir = parsed_root / run_id
    normalized_dir = normalized_root / run_id

    for directory in (raw_dir, parsed_dir, normalized_dir):
        directory.mkdir(parents=True, exist_ok=True)

    existing_logs = set(LOG_DIR.rglob("*.darshan"))

    env = os.environ.copy()
    old_preload = env.get("LD_PRELOAD", "")
    env["LD_PRELOAD"] = (
        str(LIBRARY) + (":" + old_preload if old_preload else "")
    )
    env["DARSHAN_ENABLE_NONMPI"] = "1"

    print("Darshan runtime:", LIBRARY)
    print("Darshan log directory:", LOG_DIR)
    print("Workload:", " ".join(command))

    start = time.perf_counter()
    try:
        completed = subprocess.run(command, env=env, check=False)
        exit_code = completed.returncode
    except FileNotFoundError as exc:
        sys.exit(f"Cannot start workload: {exc}")
    duration = time.perf_counter() - start

    # Allow runtime shutdown and log finalization to finish.
    time.sleep(1)
    generated_logs = sorted(
        (p for p in LOG_DIR.rglob("*.darshan") if p not in existing_logs),
        key=lambda p: p.stat().st_mtime,
    )

    metadata = {
        "run_id": run_id,
        "command": command,
        "exit_code": exit_code,
        "duration_seconds": round(duration, 6),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_library": str(LIBRARY),
        "parser": str(PARSER),
    }

    if not generated_logs:
        result = {
            "schema_version": "1.0",
            "tool": "darshan",
            "metadata": metadata,
            "status": "no_log_generated",
            "message": (
                "The workload finished, but no new .darshan log was found. "
                "Check the runtime configuration and non-MPI support."
            ),
        }
        out = normalized_dir / "run.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 1

    log_records = []
    for index, log in enumerate(generated_logs, start=1):
        copied_log = raw_dir / f"{index}_{log.name}"
        shutil.copy2(log, copied_log)

        report_path = parsed_dir / f"{copied_log.stem}_report.txt"
        with report_path.open("w", encoding="utf-8") as report:
            parsed = subprocess.run(
                [str(PARSER), str(copied_log)],
                stdout=report,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )

        record = {
            "raw_log": str(copied_log),
            "report": str(report_path),
            "parser_exit_code": parsed.returncode,
            "parser_stderr": parsed.stderr,
        }

        if parsed.returncode == 0:
            metric_dir = parsed_dir / f"{copied_log.stem}_metrics"
            summary = parse_report(report_path, metric_dir, metadata)
            record["metrics_json"] = str(metric_dir / "metrics.json")
            record["metrics_csv"] = str(metric_dir / "metrics.csv")
            record["metric_row_count"] = summary["metric_row_count"]

        log_records.append(record)

    result = {
        "schema_version": "1.0",
        "tool": "darshan",
        "status": "completed" if exit_code == 0 else "workload_failed",
        "metadata": metadata,
        "logs": log_records,
    }

    out = normalized_dir / "run.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result, indent=2))
    print("Normalized run record:", out)
    return 0 if exit_code == 0 else exit_code


if __name__ == "__main__":
    sys.exit(main())
