"""
ResNet50 CIFAR-10 adapter implementing the common framework interface.
"""

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

WORKLOAD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WORKLOAD_DIR.parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(WORKLOAD_DIR) not in sys.path:
    sys.path.insert(0, str(WORKLOAD_DIR))

from framework.core.base_adapter import BaseAdapter
from framework.config.config_manager import ConfigManager
from run_workload import run_workload


RESULT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "resnet50_cifar10"
    / "workload_results.json"
)


class ResNet50CIFAR10Adapter(BaseAdapter):
    """Adapter for the ResNet50 CIFAR-10 training workload."""

    def __init__(self, config=None):
        self.config_path = (
            Path(config).expanduser().resolve()
            if config
            else WORKLOAD_DIR / "configs" / "workload.yaml"
        )

        self.experiment_id = str(uuid.uuid4())
        self.start_time = None
        self.end_time = None
        self.execution_result = None
        self.config_manager = ConfigManager(self.config_path)

        super().__init__({"config_path": str(self.config_path)})

    def validate(self):
        """Validate workload configuration."""

        self.workload_config = self.config_manager.load_config()
        return self.config_manager.validate_config()

    def prepare(self):
        """Prepare output directory."""

        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        return {"status": "prepared"}

    def execute(self):
        """Execute the ResNet50 workload."""

        self.validate()
        self.prepare()

        self.start_time = datetime.now(timezone.utc).isoformat()

        try:
            self.execution_result = run_workload(
                config_path=self.config_path
            )
            return self.execution_result
        finally:
            self.end_time = datetime.now(timezone.utc).isoformat()

    def collect_results(self):
        """Collect raw workload results."""

        if self.execution_result is not None:
            return self.execution_result

        if not RESULT_PATH.is_file():
            raise FileNotFoundError(
                "Workload results not found. Execute the workload first."
            )

        with RESULT_PATH.open("r") as file:
            return json.load(file)

    def parse_results(self, raw_results):
        """Normalize workload results into the common format."""

        return {
            "experiment_id": self.experiment_id,
            "module": "workload",
            "status": raw_results.get("status", "unknown"),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "metrics": {
                "training": raw_results.get("training", {}),
                "evaluation": raw_results.get("evaluation", {}),
                "total_execution_time_seconds": (
                    raw_results.get("total_execution_time_seconds")
                ),
            },
            "raw_output": str(RESULT_PATH),
        }
