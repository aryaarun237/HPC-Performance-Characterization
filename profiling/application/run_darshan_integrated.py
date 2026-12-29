#!/usr/bin/env python3
"""ResNet-50-specific supervisor for PyTorch Profiler, psutil, and Darshan."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "profiling" / "application"
RESULTS = ROOT / "results" / "profiler_framework"
FRAMEWORK = APP / "pytorch_psutil_framework.py"

DARSHAN_LIB = Path("/content/darshan-install/lib/libdarshan.so")
DARSHAN_PARSER = Path("/content/darshan-install/bin/darshan-parser")
DARSHAN_ROOT = Path("/content/darshan-logs")

STATE = RESULTS / "darshan_launcher_state.json"


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return default if default is not None else {}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)


def list_darshan_logs():
    if not DARSHAN_ROOT.exists():
        return set()
    return {p.resolve() for p in DARSHAN_ROOT.rglob("*.darshan") if p.is_file()}


def process_alive(pid):
    if not pid:
        return False
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text().split()
        if len(stat) > 2 and stat[2] == "Z":
            return False
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, IndexError):
        return False


def find_run_dir(before_dirs, started_epoch):
    candidates = []
    if RESULTS.exists():
        for p in RESULTS.glob("resnet50_*"):
            if p.is_dir() and p not in before_dirs:
                try:
                    candidates.append((p.stat().st_mtime, p))
                except OSError:
                    pass
    if candidates:
        return max(candidates, key=lambda x: x[0])[1]

    # Fallback if the framework created the directory just before a snapshot.
    candidates = []
    if RESULTS.exists():
        for p in RESULTS.glob("resnet50_*"):
            if p.is_dir():
                try:
                    if p.stat().st_mtime >= started_epoch - 2:
                        candidates.append((p.stat().st_mtime, p))
                except OSError:
                    pass
    return max(candidates, key=lambda x: x[0])[1] if candidates else None


def collect_darshan(before_logs, run_dir):
    """Copy new logs into the run and parse each copied log."""
    darshan_dir = run_dir / "darshan"
    logs_dir = darshan_dir / "darshan_logs"
    reports_dir = darshan_dir / "parser_reports"
    logs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    new_logs = sorted(
        p for p in list_darshan_logs()
        if p not in before_logs
    )

    copied = []
    parsed = []
    errors = []

    for source in new_logs:
        try:
            destination = logs_dir / source.name
            # Avoid collisions if different source directories contain the same name.
            if destination.exists():
                destination = logs_dir / f"{source.stem}_{uuid.uuid4().hex[:8]}{source.suffix}"
            shutil.copy2(source, destination)
            copied.append(str(destination))

            if DARSHAN_PARSER.is_file():
                report = reports_dir / f"{destination.name}.parser.txt"
                with report.open("w") as handle:
                    result = subprocess.run(
                        [str(DARSHAN_PARSER), str(destination)],
                        stdout=handle,
                        stderr=subprocess.PIPE,
                        text=True,
                        check=False,
                    )
                if result.returncode == 0:
                    parsed.append(str(report))
                else:
                    errors.append(
                        f"{destination.name}: parser exit {result.returncode}: "
                        f"{result.stderr[-1000:]}"
                    )
            else:
                errors.append(f"Darshan parser unavailable: {DARSHAN_PARSER}")
        except Exception as exc:
            errors.append(f"{source}: {exc}")

    return {
        "status": "completed" if copied and parsed and not errors else
                  "partial" if copied or parsed else "no_logs_found",
        "logs_found": len(new_logs),
        "logs_copied": copied,
        "parser_reports": parsed,
        "errors": errors,
        "parser_path": str(DARSHAN_PARSER),
        "library_path": str(DARSHAN_LIB),
    }


def summarize_parser_reports(parser_reports):
    """Extract conservative POSIX totals from parser output, when available."""
    totals = {
        "files_with_posix_read_counters": 0,
        "posix_bytes_read_sum": 0,
        "posix_bytes_written_sum": 0,
        "posix_opens_sum": 0,
        "note": (
            "Counter totals are sums of parsed records, not proof of physical "
            "disk traffic. Avoid summing multiple process logs as a single "
            "workload total without deduplication."
        ),
    }
    for report in parser_reports:
        try:
            with open(report, errors="replace") as handle:
                for line in handle:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) < 5:
                        continue
                    module, counter = fields[0], fields[3]
                    value = fields[4].strip()
                    if module != "POSIX":
                        continue
                    if counter == "POSIX_BYTES_READ":
                        totals["files_with_posix_read_counters"] += 1
                        totals["posix_bytes_read_sum"] += int(value)
                    elif counter == "POSIX_BYTES_WRITTEN":
                        totals["posix_bytes_written_sum"] += int(value)
                    elif counter == "POSIX_OPENS":
                        totals["posix_opens_sum"] += int(value)
        except (OSError, ValueError):
            continue
    return totals


def make_report(run_dir, summary, darshan):
    """Generate the complete final report from actual run artifacts."""
    run_dir = Path(run_dir)
    artifacts = summary.get("artifacts", {})
    workload = summary.get("workload_result", {})
    if not isinstance(workload, dict):
        workload = {}

    training = workload.get("training", {})
    evaluation = workload.get("evaluation", {})
    if not isinstance(training, dict):
        training = {}
    if not isinstance(evaluation, dict):
        evaluation = {}

    def metric(value, suffix=""):
        if value is None or value == "":
            return "unknown"
        return f"{value}{suffix}"

    def verified_path(label, path):
        path = Path(path) if path else None
        exists = path.exists() if path else False
        return f"- **{label}:** {'FOUND' if exists else 'MISSING'} — `{path or 'not recorded'}`"

    trace_path = artifacts.get("pytorch_trace", run_dir / "pytorch" / "trace.json")
    operator_path = artifacts.get(
        "operator_summary", run_dir / "pytorch" / "operator_summary.csv"
    )
    psutil_path = artifacts.get(
        "resource_metrics", run_dir / "psutil" / "process_metrics.csv"
    )
    workload_output_path = artifacts.get(
        "workload_outputs", run_dir / "workload_outputs"
    )
    darshan_logs = darshan.get("logs_copied", [])
    parser_reports = darshan.get("parser_reports", [])
    io = darshan.get("io_summary", {})

    lines = [
        "# ResNet-50 CIFAR-10 — Final Profiling Report",
        "",
        f"- **Run ID:** `{summary.get('run_id', run_dir.name)}`",
        f"- **Status:** {summary.get('status', 'unknown')}",
        f"- **GPU:** {summary.get('gpu', summary.get('gpu_name', 'unknown'))}",
        f"- **Execution time:** {metric(summary.get('elapsed_seconds'), ' seconds')}",
        f"- **Optimizer steps observed:** {metric(summary.get('optimizer_steps_observed', summary.get('optimizer_steps')))}",
        f"- **psutil samples:** {metric(summary.get('resource_samples'))}",
        "",
        "## Workload results",
        "",
        f"- **Workload:** {workload.get('workload', summary.get('workload', 'ResNet-50 CIFAR-10'))}",
        f"- **Training loss (reported epoch):** {metric(training.get('loss'))}",
        f"- **Training accuracy:** {metric(training.get('accuracy_percent'), '%')}",
        f"- **Test loss:** {metric(evaluation.get('test_loss'))}",
        f"- **Test accuracy:** {metric(evaluation.get('test_accuracy_percent'), '%')}",
        f"- **Inference throughput:** {metric(evaluation.get('inference_images_per_second'), ' images/second')}",
        "",
        "## Profiling tools",
        "",
        "- **PyTorch Profiler:** CPU/CUDA activity trace and operator summary.",
        "- **psutil:** process/system CPU and memory samples.",
        "- **Darshan:** instrumented file-I/O records and parser reports.",
        "",
        "## Artifact verification",
        "",
        verified_path("PyTorch trace", trace_path),
        verified_path("Operator summary", operator_path),
        verified_path("psutil metrics", psutil_path),
        verified_path("Workload outputs", workload_output_path),
        verified_path("Darshan logs directory", run_dir / "darshan" / "darshan_logs"),
        verified_path("Darshan parser reports directory", run_dir / "darshan" / "parser_reports"),
        "",
        "## Darshan collection",
        "",
        f"- **Status:** {darshan.get('status', 'unknown')}",
        f"- **Logs collected:** {len(darshan_logs)}",
        f"- **Parser reports:** {len(parser_reports)}",
        f"- **Parser/collection warnings:** {len(darshan.get('errors', []))}",
        "",
        "### Counter totals across parsed records",
        "",
        f"- POSIX bytes-read counter sum: {io.get('posix_bytes_read_sum', 'unknown')}",
        f"- POSIX bytes-written counter sum: {io.get('posix_bytes_written_sum', 'unknown')}",
        f"- POSIX opens counter sum: {io.get('posix_opens_sum', 'unknown')}",
        "",
        "**Caution:** These sums can include records from multiple processes. "
        "They are not necessarily unique workload totals or physical storage traffic. "
        "Do not classify the workload as I/O-bound from these totals alone.",
        "",
        "## Conclusion",
        "",
        "This report summarizes the configured ResNet-50 CIFAR-10 run and the "
        "artifacts collected from PyTorch Profiler, psutil, and Darshan. A bottleneck "
        "should only be assigned after correlating operator timings, resource "
        "utilization, and correctly attributed file-I/O activity.",
        "",
    ]

    report_path = run_dir / "profiling_report.md"
    report_path.write_text("\n".join(lines))
    return report_path

def worker(token, profile_steps, resume):
    RESULTS.mkdir(parents=True, exist_ok=True)
    state = read_json(STATE)
    if state.get("token") != token:
        raise RuntimeError("Launcher state token does not match this worker.")

    started_epoch = time.time()
    before_dirs = set(RESULTS.glob("resnet50_*"))
    before_logs = list_darshan_logs()

    run_dir = None
    error_text = None
    exit_code = 0
    darshan = {}

    try:
        # Import only after this process was started with LD_PRELOAD configured.
        sys.path.insert(0, str(APP))
        from pytorch_psutil_framework import run
        run(profile_steps=profile_steps, resume=resume)
    except BaseException:
        exit_code = 1
        error_text = traceback.format_exc()
        print(error_text, file=sys.stderr, flush=True)
    finally:
        run_dir = find_run_dir(before_dirs, started_epoch)

        if run_dir is not None:
            try:
                # Keep a copy of the ResNet-50 outputs/checkpoints with this run.
                workload_outputs = ROOT / "outputs" / "resnet50_cifar10"
                if workload_outputs.is_dir():
                    archived_outputs = run_dir / "outputs" / "resnet50_cifar10"
                    archived_outputs.parent.mkdir(parents=True, exist_ok=True)
                    if archived_outputs.exists():
                        shutil.rmtree(archived_outputs)
                    shutil.copytree(workload_outputs, archived_outputs)

                darshan = collect_darshan(before_logs, run_dir)
                darshan["io_summary"] = summarize_parser_reports(
                    darshan.get("parser_reports", [])
                )
                write_json(run_dir / "darshan" / "darshan_collection_summary.json", darshan)

                summary_path = run_dir / "framework_summary.json"
                summary = read_json(summary_path)
                if not summary:
                    summary = {
                        "status": "failed" if exit_code else "completed",
                        "error": error_text,
                    }

                existing_profilers = summary.get("profilers", [])
                if "Darshan" not in existing_profilers:
                    existing_profilers.append("Darshan")
                summary["profilers"] = existing_profilers
                summary["darshan"] = {
                    "status": darshan.get("status"),
                    "logs_copied": darshan.get("logs_copied", []),
                    "parser_reports": darshan.get("parser_reports", []),
                    "summary_file": str(run_dir / "darshan" / "darshan_collection_summary.json"),
                }
                if error_text:
                    summary["status"] = "failed"
                    summary["launcher_error"] = error_text
                elif summary.get("status") != "failed":
                    summary["status"] = "completed"
                write_json(summary_path, summary)

                report_path = make_report(run_dir, summary, darshan)
            except Exception:
                exit_code = 1
                error_text = (error_text or "") + "\nFinalization error:\n" + traceback.format_exc()
                print(error_text, file=sys.stderr, flush=True)
                report_path = None
        else:
            report_path = None
            if not error_text:
                error_text = "Framework did not create a run directory."
                exit_code = 1

        state = read_json(STATE)
        if state.get("token") == token:
            state.update({
                "status": "completed" if exit_code == 0 else "failed",
                "pid": os.getpid(),
                "exit_code": exit_code,
                "completed_at": datetime.now().astimezone().isoformat(),
                "run_dir": str(run_dir) if run_dir else None,
                "report_path": str(report_path) if report_path else None,
                "darshan_status": darshan.get("status", "unavailable"),
                "error": error_text,
            })
            write_json(STATE, state)

    print("\n========== FINAL RUN STATUS ==========", flush=True)
    print(json.dumps(read_json(STATE), indent=2), flush=True)
    if run_dir:
        print(f"\nRun directory: {run_dir}", flush=True)
        if report_path:
            print(f"Final report: {report_path}", flush=True)
            print("\n========== FINAL PROFILING REPORT ==========\n", flush=True)
            print(report_path.read_text(), flush=True)
    return exit_code


def start(profile_steps=10, resume=False):
    RESULTS.mkdir(parents=True, exist_ok=True)

    old = read_json(STATE)
    if old.get("status") == "running" and process_alive(old.get("pid")):
        print("A profiling run is already active:")
        print(json.dumps(old, indent=2))
        return 2

    if not FRAMEWORK.is_file():
        raise FileNotFoundError(FRAMEWORK)
    if not DARSHAN_LIB.is_file():
        raise FileNotFoundError(f"Darshan shared library not found: {DARSHAN_LIB}")
    if not DARSHAN_PARSER.is_file():
        raise FileNotFoundError(f"Darshan parser not found: {DARSHAN_PARSER}")

    token = uuid.uuid4().hex
    state = {
        "token": token,
        "status": "running",
        "pid": None,
        "started_at": datetime.now().astimezone().isoformat(),
        "profile_steps": profile_steps,
        "resume": resume,
        "run_dir": None,
        "report_path": None,
        "darshan_status": "pending",
    }
    write_json(STATE, state)

    env = os.environ.copy()
    env["LD_PRELOAD"] = str(DARSHAN_LIB) + (
        (":" + env["LD_PRELOAD"]) if env.get("LD_PRELOAD") else ""
    )
    env["DARSHAN_ENABLE_NONMPI"] = "1"
    env["DARSHAN_JOB_ID"] = f"resnet50_{token}"
    env["PYTHONUNBUFFERED"] = "1"

    launch_dir = RESULTS / f"launcher_{token}"
    launch_dir.mkdir(parents=True)
    stdout_path = launch_dir / "stdout.log"
    stderr_path = launch_dir / "stderr.log"

    command = [
        sys.executable, str(Path(__file__).resolve()), "_worker",
        "--token", token,
        "--profile-steps", str(profile_steps),
    ]
    if resume:
        command.append("--resume")

    with stdout_path.open("w") as stdout_handle, stderr_path.open("w") as stderr_handle:
        proc = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=env,
            stdout=stdout_handle,
            stderr=stderr_handle,
            start_new_session=True,
        )

    state.update({
        "pid": proc.pid,
        "launcher_dir": str(launch_dir),
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
    })
    write_json(STATE, state)

    print("ResNet-50 profiling supervisor started.")
    print("PID:", proc.pid)
    print("State:", STATE)
    print("Logs:", launch_dir)
    print("Use the status command to check completion.")
    return 0


def status():
    state = read_json(STATE)
    if not state:
        print("No profiling run state found. Start a run first.")
        return 1

    if state.get("status") == "running" and not process_alive(state.get("pid")):
        # The worker should write its final state. If it died unexpectedly,
        # report a failure instead of leaving the run marked as active forever.
        state["status"] = "failed"
        state["error"] = state.get("error") or (
            "Worker process is no longer active and did not finalize launcher state."
        )
        state["completed_at"] = datetime.now().astimezone().isoformat()
        write_json(STATE, state)

    print(json.dumps(state, indent=2))

    for label in ("stdout_path", "stderr_path"):
        path = state.get(label)
        if path and Path(path).is_file():
            print(f"\n========== {label} (last 30 lines) ==========")
            lines = Path(path).read_text(errors="replace").splitlines()
            print("\n".join(lines[-30:]))

    report = state.get("report_path")
    if state.get("status") == "completed" and report and Path(report).is_file():
        print("\n========== FINAL PROFILING REPORT ==========\n")
        print(Path(report).read_text())
    elif state.get("status") == "running":
        print("\nTraining/profiling is still running.")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        parser = argparse.ArgumentParser()
        parser.add_argument("_action")
        parser.add_argument("--token", required=True)
        parser.add_argument("--profile-steps", type=int, default=10)
        parser.add_argument("--resume", action="store_true")
        args = parser.parse_args()
        return worker(args.token, args.profile_steps, args.resume)

    parser = argparse.ArgumentParser(
        description="Automatic ResNet-50 CIFAR-10 profiling launcher"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    start_parser = sub.add_parser("start")
    start_parser.add_argument("--profile-steps", type=int, default=10)
    start_parser.add_argument("--resume", action="store_true")
    sub.add_parser("status")
    args = parser.parse_args()

    if args.action == "start":
        return start(args.profile_steps, args.resume)
    return status()


if __name__ == "__main__":
    sys.exit(main())
