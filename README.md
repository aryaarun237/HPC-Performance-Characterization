# HPC Performance Characterization and Bottleneck Detection Framework

## Project Overview

This project aims to develop a framework for characterizing HPC storage performance, profiling application execution, and identifying potential performance bottlenecks in AI/ML and scientific workloads.

The framework uses a benchmark-first approach. It first executes suitable storage benchmarks to establish baseline performance and then runs the actual application with selected profiling tools.

## Representative Workload

**ResNet50 Training with CIFAR-10 Dataset**

The workload will be used to study:
- Dataset loading and I/O behaviour.
- CPU and GPU utilization.
- Training and data-loading performance.
- Storage access patterns.
- Application-level performance.

## Project Architecture

The framework consists of five layers:

1. **User and Input Layer:** Accepts workload scripts, configurations and system information.
2. **Discovery and Recommendation Layer:** Analyses workload requirements, discovers HPC resources and recommends suitable benchmark tools.
3. **Execution and Orchestration Layer:** Executes approved benchmarks first, followed by the actual workload with selected profiling tools.
4. **Metrics Collection and Storage Layer:** Collects, parses and stores benchmark and profiling results while preserving original tool outputs.
5. **Analysis and Reporting Layer:** Compares results, identifies possible bottlenecks and generates a unified report.

## Tools Under Consideration

### Benchmark Tools
- MLPerf Storage
- FIO
- IOR
- mdtest

### Application Profiling Tools
- Darshan
- Linux perf
- PyTorch Profiler

### System Profiling Tools
- iostat
- pidstat
- vmstat
- nvidia-smi
- Network monitoring utilities

Tool selection will depend on workload characteristics, environment compatibility and user approval.

## Team Responsibilities

| Member | Responsibility |
|---|---|
| Member 1 | Workload preparation and framework foundation |
| Member 2 | Application profiling tools and integration |
| Member 3 | System profiling tools and integration |
| Member 4 | Benchmark tools and integration |

## Execution Workflow

1. Submit workload and system information.
2. Parse workload details and discover HPC resources.
3. Recommend benchmark tools and obtain user approval.
4. Execute selected benchmarks and collect baseline results.
5. Execute the actual workload with selected profiling tools.
6. Parse and store metrics.
7. Compare results and detect possible bottlenecks.
8. Generate a unified report.

## Development Environment

Initial development and module-level testing will be carried out using Google Colab Linux runtimes. Actual HPC performance evaluation will require the target HPC environment and shared storage access.

## Repository Development

Each team member will develop their assigned module in a separate Git branch. Modules will be integrated into the main branch through GitHub pull requests.

Large datasets, virtual environments, model checkpoints and benchmark-generated files will not be committed to this repository.
