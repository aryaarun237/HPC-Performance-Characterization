
import shutil
import subprocess
from datetime import datetime, timezone


class VmstatAdapter:

    def __init__(self, executable="vmstat"):
        self.executable = executable
        self.results = None

    def validate(self):
        path = shutil.which(self.executable)

        if path is None:
            raise FileNotFoundError(
                "vmstat is not installed."
            )

        return {
            "status": "available",
            "executable": path
        }

    def collect(self, interval=1, count=2):

        if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
            raise ValueError("interval must be a positive integer.")

        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("count must be a positive integer.")

        self.validate()

        command = [
            self.executable,
            "-w",
            str(interval),
            str(count)
        ]

        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=interval * count + 30,
            check=False
        )

        if process.returncode != 0:
            raise RuntimeError(
                process.stderr.strip() or "vmstat execution failed."
            )

        self.results = self.parse_output(process.stdout)

        return self.results

    def parse_output(self, output):

        lines = [
            line.split()
            for line in output.splitlines()
            if line.strip()
        ]

        header_index = None

        for index, parts in enumerate(lines):
            if "r" in parts and "swpd" in parts and "id" in parts:
                header_index = index
                break

        if header_index is None:
            raise ValueError("Could not find vmstat column headers.")

        headers = lines[header_index]
        samples = []

        for parts in lines[header_index + 1:]:

            if len(parts) != len(headers):
                continue

            try:
                values = [int(value) for value in parts]
            except ValueError:
                continue

            samples.append(dict(zip(headers, values)))

        if not samples:
            raise ValueError("No valid vmstat samples found.")

        return {
            "tool": "vmstat",
            "status": "success",
            "collected_at": datetime.now(timezone.utc).isoformat(),
            "samples": samples
        }

    def collect_results(self):

        if self.results is None:
            raise RuntimeError(
                "No vmstat results available. Run collect() first."
            )

        return self.results
