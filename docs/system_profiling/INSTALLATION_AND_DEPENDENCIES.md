# Installation and Dependencies

## Python dependencies
Run: pip install -r requirements.txt

## Ubuntu system utilities
Run: sudo apt-get update
Run: sudo apt-get install -y sysstat procps iproute2

sysstat provides iostat and pidstat.
procps provides vmstat.
iproute2 provides the ip utility.

NVIDIA SMI requires a compatible NVIDIA driver environment.

## Verify
Run: which iostat pidstat vmstat nvidia-smi ip
