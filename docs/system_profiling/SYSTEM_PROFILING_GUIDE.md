# System Profiling Guide

## Purpose
Collect system metrics while an AI/ML workload executes.

## Components
- iostat_adapter.py: disk and CPU I/O statistics.
- pidstat_adapter.py: process CPU and memory statistics.
- vmstat_adapter.py: overall system statistics.
- nvidia_smi_adapter.py: NVIDIA GPU monitoring.
- network_adapter.py: network interface statistics.
- system_profiler.py: registers and validates adapters.
- system_monitor.py: concurrent workload monitoring and report generation.

## Execution
Use SystemMonitor.run() with the workload command.

## Reports
Each run creates five individual JSON reports and unified_report.json.
