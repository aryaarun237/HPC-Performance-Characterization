"""
Central orchestrator for the HPC Performance Characterization Framework.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "outputs" / "experiments"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class Orchestrator:
    """Register, execute and collect results from framework adapters."""

    def __init__(self, results_dir=None):
        self.adapters = {}
        self.results_dir = Path(results_dir or RESULTS_DIR)

    def register_adapter(self, name, adapter):
        """Register an adapter under a unique module name."""

        if name in self.adapters:
            raise ValueError(f"Adapter already registered: {name}")

        self.adapters[name] = adapter

    def run_adapter(self, name):
        """Execute one registered adapter and save normalized results."""

        if name not in self.adapters:
            raise KeyError(f"Adapter not registered: {name}")

        adapter = self.adapters[name]
        experiment_id = str(uuid.uuid4())
        start_time = timestamp()

        try:
            adapter.validate()
            adapter.prepare()
            adapter.execute()

            raw_results = adapter.collect_results()
            normalized = adapter.parse_results(raw_results)

            normalized["experiment_id"] = experiment_id
            normalized["module"] = name
            normalized["status"] = "completed"
            normalized["start_time"] = start_time
            normalized["end_time"] = timestamp()

        except Exception as error:
            normalized = {
                "experiment_id": experiment_id,
                "module": name,
                "status": "failed",
                "start_time": start_time,
                "end_time": timestamp(),
                "metrics": {},
                "raw_output": None,
                "error": {
                    "type": type(error).__name__,
                    "message": str(error),
                },
            }

        self.results_dir.mkdir(parents=True, exist_ok=True)

        output_path = self.results_dir / f"{experiment_id}.json"

        with output_path.open("w") as file:
            json.dump(normalized, file, indent=4)

        normalized["result_file"] = str(output_path)

        return normalized
