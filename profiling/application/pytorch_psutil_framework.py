
"""Joint PyTorch Profiler + psutil framework for the existing workload."""

import csv
import json
import os
import shutil
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
WORKLOAD_DIR = ROOT / "workload" / "resnet50_cifar10"
OUTPUT_DIR = ROOT / "outputs" / "resnet50_cifar10"


def run(profile_steps=10, resume=False):
    run_id = "resnet50_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ROOT / "results" / "profiler_framework" / run_id
    pt_dir = run_dir / "pytorch"
    run_dir.mkdir(parents=True, exist_ok=False)
    pt_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Refusing an unexpected CPU run.")

    device_name = torch.cuda.get_device_name(0)
    print("Run:", run_id)
    print("GPU:", device_name)
    print("Results:", run_dir)

    # Import the existing workload entry point, without editing its source.
    import sys
    sys.path.insert(0, str(WORKLOAD_DIR))
    sys.path.insert(0, str(WORKLOAD_DIR / "src"))
    from run_workload import run_workload

    # Preserve any pre-existing workload outputs. The workload expects its
    # checkpoint and metrics in OUTPUT_DIR during training/evaluation.
    backup_dir = None
    if OUTPUT_DIR.exists():
        backup_dir = ROOT / "outputs" / (OUTPUT_DIR.name + "_backup_" + run_id)
        OUTPUT_DIR.rename(backup_dir)

    stop_monitor = threading.Event()
    monitor_errors = []
    ps_dir = run_dir / "psutil"
    ps_dir.mkdir(parents=True, exist_ok=True)
    monitor_path = ps_dir / "process_metrics.csv"
    process = psutil.Process(os.getpid())
    started = time.perf_counter()
    workload_result = None
    error = None
    trace_written = False
    profiler = None

    def monitor():
        process.cpu_percent(interval=None)
        with monitor_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "elapsed_seconds", "process_cpu_percent",
                "system_cpu_percent", "process_rss_mb",
                "system_memory_percent", "gpu_allocated_mb",
                "gpu_reserved_mb"
            ])
            while not stop_monitor.is_set():
                try:
                    writer.writerow([
                        round(time.perf_counter() - started, 3),
                        process.cpu_percent(interval=None),
                        psutil.cpu_percent(interval=None),
                        round(process.memory_info().rss / 1024**2, 2),
                        psutil.virtual_memory().percent,
                        round(torch.cuda.memory_allocated() / 1024**2, 2),
                        round(torch.cuda.memory_reserved() / 1024**2, 2),
                    ])
                    f.flush()
                except Exception as exc:
                    monitor_errors.append(str(exc))
                stop_monitor.wait(0.5)

    def export_trace(p):
        nonlocal trace_written
        p.export_chrome_trace(str(pt_dir / "trace.json"))
        with (pt_dir / "operator_summary.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "operator", "calls", "cpu_time_total_us",
                "self_cpu_time_us", "device_time_total_us",
                "self_device_time_total_us", "cpu_memory_bytes",
                "device_memory_bytes"
            ])
            for event in p.key_averages():
                writer.writerow([
                    event.key, event.count,
                    getattr(event, "cpu_time_total", 0),
                    getattr(event, "self_cpu_time_total", 0),
                    getattr(event, "device_time_total", 0),
                    getattr(event, "self_device_time_total", 0),
                    getattr(event, "cpu_memory_usage", 0),
                    getattr(event, "device_memory_usage", 0),
                ])
        trace_written = True

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()

    # Advance the profiler once per SGD optimizer step. This bounds the trace
    # to the first profile_steps training steps while the workload continues.
    original_step = torch.optim.SGD.step
    step_count = {"value": 0}

    def instrumented_step(optimizer, *args, **kwargs):
        result = original_step(optimizer, *args, **kwargs)
        if profiler is not None:
            profiler.step()
            step_count["value"] += 1
        return result

    status = "failed"
    try:
        torch.optim.SGD.step = instrumented_step
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=0, warmup=2, active=profile_steps, repeat=1
            ),
            on_trace_ready=export_trace,
            record_shapes=True,
            profile_memory=True,
        ) as active_profiler:
            profiler = active_profiler
            workload_result = run_workload(resume=resume)

        torch.cuda.synchronize()
        status = "completed"

    except Exception:
        error = traceback.format_exc()
        print(error)

    finally:
        torch.optim.SGD.step = original_step
        profiler = None
        stop_monitor.set()
        monitor_thread.join(timeout=5)

        # Preserve generated workload artifacts separately, then restore
        # any original outputs so previous results are not overwritten.
        if OUTPUT_DIR.exists():
            saved = run_dir / "workload_outputs"
            shutil.copytree(OUTPUT_DIR, saved, dirs_exist_ok=True)
            if backup_dir is not None:
                shutil.rmtree(OUTPUT_DIR)
                backup_dir.rename(OUTPUT_DIR)
        elif backup_dir is not None and backup_dir.exists():
            backup_dir.rename(OUTPUT_DIR)

    elapsed = round(time.perf_counter() - started, 2)
    report = {
        "run_id": run_id,
        "workload": "Member 1 ResNet50 CIFAR-10",
        "status": status,
        "gpu": device_name,
        "elapsed_seconds": elapsed,
        "profilers": ["PyTorch Profiler", "psutil"],
        "profile_steps_requested": profile_steps,
        "optimizer_steps_observed": step_count["value"],
        "trace_generated": trace_written,
        "resource_samples": max(
            0, sum(1 for _ in monitor_path.open()) - 1
        ) if monitor_path.exists() else 0,
        "monitor_errors": monitor_errors,
        "error": error,
        "workload_result": workload_result,
        "artifacts": {
            "resource_metrics": str(monitor_path),
            "pytorch_trace": str(pt_dir / "trace.json"),
            "operator_summary": str(pt_dir / "operator_summary.csv"),
            "workload_outputs": str(run_dir / "workload_outputs"),
        },
    }
    (run_dir / "framework_summary.json").write_text(
        json.dumps(report, indent=2, default=str)
    )

    print("\n===== FRAMEWORK SUMMARY =====")
    print(json.dumps(report, indent=2, default=str))
    print("\n===== GENERATED FILES =====")
    for p in sorted(run_dir.rglob("*")):
        if p.is_file():
            print(p.relative_to(ROOT), f"({p.stat().st_size:,} bytes)")

    if status != "completed":
        raise RuntimeError(
            f"Workload failed. Review {run_dir / 'framework_summary.json'}"
        )
    return report


if __name__ == "__main__":
    run()
