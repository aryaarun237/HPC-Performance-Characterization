# Common Adapter Interface

All framework modules must implement the BaseAdapter interface.

## Location

framework/core/base_adapter.py

## Required methods

Every adapter must implement these five methods:

1. validate()
   Checks configuration and execution prerequisites.
   Returns True when validation succeeds.

2. prepare()
   Prepares the execution environment and output directories.

3. execute()
   Executes the assigned module.

4. collect_results()
   Collects raw results produced by execution.

5. parse_results(raw_results)
   Converts raw results into the common framework result structure.

## Adapter constructor

Each adapter should accept a configuration argument:

    def __init__(self, config):
        super().__init__(config)

The configuration may contain a dictionary or a configuration path.
The adapter must document its expected configuration format.

## Common result structure

Every adapter must produce a result dictionary containing:

- experiment_id: Unique identifier for the experiment.
- module: workload, benchmark, application_profiling, or system_profiling.
- status: completed, failed, or another documented execution status.
- start_time: Execution start timestamp.
- end_time: Execution end timestamp.
- metrics: Dictionary of collected measurements.
- raw_output: Location of original output files.

## Metrics

Each metric should preserve its name, numerical value, and unit
where applicable.

Do not discard tool-specific metrics during normalization.

## Module responsibilities

Member 1:
Workload and framework foundation.

Member 2:
Application profiling using Darshan, Linux perf,
and PyTorch Profiler.

Member 3:
System profiling using iostat, pidstat, vmstat,
nvidia-smi, and optional network tools.

Member 4:
Benchmarking using MLPerf Storage/DLIO, FIO, IOR,
and mdtest.

## Execution sequence

The framework will follow this sequence:

1. System discovery.
2. Benchmark execution.
3. Actual workload execution with selected profiling.
4. Result collection.
5. Result normalization.
6. Bottleneck analysis and unified reporting.

## Collaboration rules

- Develop on your assigned feature branch.
- Do not push directly to main.
- Preserve raw tool outputs.
- Do not commit datasets, virtual environments,
  checkpoints, or generated performance outputs.
- Coordinate before changing the common interface.
