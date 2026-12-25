"""
Workload adapter for ResNet50 CIFAR-10.
Provides a common interface for framework integration.
"""

import json
import sys
from pathlib import Path

WORKLOAD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WORKLOAD_DIR.parents[1]

# Make workload directory importable
if str(WORKLOAD_DIR) not in sys.path:
    sys.path.insert(0, str(WORKLOAD_DIR))

from run_workload import run_workload, load_config

RESULT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "resnet50_cifar10"
    / "workload_results.json"
)


class ResNet50CIFAR10Adapter:

    def __init__(self, config_path=None):
        self.config_path = (
            Path(config_path).resolve()
            if config_path
            else WORKLOAD_DIR / "configs" / "workload.yaml"
        )

    def validate(self):
        """Validate configuration and required sections."""

        if not self.config_path.exists():
            raise FileNotFoundError(self.config_path)

        config = load_config(self.config_path)

        required_sections = [
            "workload",
            "dataset",
            "training",
            "evaluation",
        ]

        for section in required_sections:
            if section not in config:
                raise ValueError(
                    f"Missing configuration section: {section}"
                )

        return True

    def prepare(self):
        """Prepare output directory."""

        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)

        return {"status": "prepared"}

    def execute(self, resume=False):
        """Execute training and evaluation."""

        self.validate()
        self.prepare()

        return run_workload(
            config_path=self.config_path,
            resume=resume,
        )

    def collect_results(self):
        """Read unified workload results."""

        if not RESULT_PATH.exists():
            raise FileNotFoundError(
                "Execute the workload before collecting results."
            )

        with open(RESULT_PATH, "r") as file:
            return json.load(file)
