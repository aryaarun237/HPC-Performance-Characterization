
"""
Network system profiling adapter.

Collects network interface statistics from /proc/net/dev
and calculates traffic rates between samples.
"""

import shutil
import time
from pathlib import Path
from datetime import datetime, timezone


class NetworkAdapter:

    PROC_NET_DEV = Path("/proc/net/dev")

    def __init__(self):
        self.results = None

    def validate(self):
        """Check network monitoring availability."""

        ip_path = shutil.which("ip")

        if not self.PROC_NET_DEV.exists():
            return {
                "status": "unavailable",
                "reason": "/proc/net/dev not found"
            }

        if not ip_path:
            return {
                "status": "unavailable",
                "reason": "ip utility not found"
            }

        return {
            "status": "available",
            "executable": ip_path,
            "source": str(self.PROC_NET_DEV)
        }

    def parse_output(self, output):
        """Parse Linux /proc/net/dev statistics."""

        interfaces = {}

        for line in output.splitlines():

            if ":" not in line:
                continue

            interface, values = line.split(":", 1)

            interface = interface.strip()
            fields = values.split()

            if len(fields) != 16:
                continue

            rx_bytes = int(fields[0])
            rx_packets = int(fields[1])
            rx_errors = int(fields[2])
            rx_dropped = int(fields[3])

            tx_bytes = int(fields[8])
            tx_packets = int(fields[9])
            tx_errors = int(fields[10])
            tx_dropped = int(fields[11])

            interfaces[interface] = {
                "rx_bytes": rx_bytes,
                "rx_packets": rx_packets,
                "rx_errors": rx_errors,
                "rx_dropped": rx_dropped,
                "tx_bytes": tx_bytes,
                "tx_packets": tx_packets,
                "tx_errors": tx_errors,
                "tx_dropped": tx_dropped
            }

        return interfaces

    def collect(self, interval=1, count=2):
        """Collect network statistics periodically."""

        if not isinstance(interval, int) or interval <= 0:
            raise ValueError(
                "interval must be a positive integer."
            )

        if not isinstance(count, int) or count <= 0:
            raise ValueError(
                "count must be a positive integer."
            )

        validation = self.validate()

        if validation["status"] != "available":
            raise RuntimeError(validation["reason"])

        samples = []
        previous = None

        for index in range(count):

            timestamp = datetime.now(
                timezone.utc
            ).isoformat()

            start = time.monotonic()

            output = self.PROC_NET_DEV.read_text(
                encoding="utf-8"
            )

            current = self.parse_output(output)

            sample = {
                "sample_index": index + 1,
                "timestamp": timestamp,
                "interfaces": {}
            }

            for interface, metrics in current.items():

                result = dict(metrics)

                if previous and interface in previous:

                    elapsed = max(
                        start - previous["_time"], 0.000001
                    )

                    old = previous[interface]

                    for key in metrics:

                        delta = max(
                            metrics[key] - old[key], 0
                        )

                        result[key.replace(
                            "_bytes", "_bytes_delta"
                        ).replace(
                            "_packets", "_packets_delta"
                        ).replace(
                            "_errors", "_errors_delta"
                        ).replace(
                            "_dropped", "_dropped_delta"
                        )] = delta

                    result["rx_bytes_per_sec"] = (
                        result["rx_bytes_delta"] / elapsed
                    )

                    result["tx_bytes_per_sec"] = (
                        result["tx_bytes_delta"] / elapsed
                    )

                sample["interfaces"][interface] = result

            samples.append(sample)

            previous = dict(current)
            previous["_time"] = start

            if index < count - 1:
                time.sleep(interval)

        self.results = {
            "status": "success",
            "tool": "network",
            "number_of_samples": len(samples),
            "samples": samples
        }

        return self.results

    def collect_results(self):
        """Return collected network results."""

        if self.results is None:
            raise RuntimeError(
                "No network results available. "
                "Run collect() first."
            )

        return self.results
