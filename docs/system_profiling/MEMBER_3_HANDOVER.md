# Member 3 Handover: System Profiling

## Responsibility
Implementation of system-level profiling and workload monitoring.

## Implemented tools
- iostat
- pidstat
- vmstat
- NVIDIA SMI
- Network interface monitoring

## Implementation
Five profiling adapters are coordinated by SystemProfiler.
SystemMonitor collects adapter results concurrently while a workload executes.
Individual JSON reports and a unified JSON report are generated.

## Controlled integration test
- 5 collection cycles
- 25 successful tool collections
- 0 failed collections

## ResNet50 CIFAR-10 experiment
- Execution time: 465.8671 seconds
- Collection cycles: 418
- Successful tool collections: 2090
- Failed tool collections: 0

## Handover
Member 1 can use the profiling adapters and inspect the generated JSON reports.
Existing workload and other team members' files should be preserved.

## Limitations
GPU measurements require NVIDIA GPU and driver access.
Network statistics are interface-level measurements.
Concurrent tools may have slightly different sampling windows.
