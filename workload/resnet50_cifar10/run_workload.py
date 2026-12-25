"""
Common entry point for the ResNet50 CIFAR-10 workload.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import yaml


# Resolve workload paths
WORKLOAD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WORKLOAD_DIR.parents[1]
SRC_DIR = WORKLOAD_DIR / "src"
CONFIG_PATH = WORKLOAD_DIR / "configs" / "workload.yaml"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "resnet50_cifar10"

sys.path.insert(0, str(SRC_DIR))

from train import train
from evaluate import evaluate


def load_config(config_path):
    """Load workload configuration from YAML."""

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    return config


def read_latest_metrics(path):
    """Read the latest row from a CSV metrics file."""

    if not path.exists():
        return {}

    with open(path, "r", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        return {}

    return rows[-1]


def run_workload(config_path=None, resume=None):
    """
    Execute training followed by evaluation.

    Return a unified workload result dictionary.
    """

    selected_config = (
        Path(config_path).resolve()
        if config_path
        else CONFIG_PATH
    )

    config = load_config(selected_config)

    training_config = config["training"]
    evaluation_config = config["evaluation"]

    if resume is None:
        training_resume = training_config.get("resume", False)
    else:
        training_resume = resume

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nStarting ResNet50 CIFAR-10 workload")
    print("-----------------------------------")

    start_time = time.time()

    # Execute training
    train(
        epochs=training_config["epochs"],
        batch_size=training_config["batch_size"],
        learning_rate=training_config["learning_rate"],
        resume=training_resume,
    )

    # Read latest training metrics
    training_metrics = read_latest_metrics(
        OUTPUT_DIR / "training_metrics.csv"
    )

    # Execute evaluation
    evaluation_results = evaluate(
        batch_size=evaluation_config["batch_size"],
    )

    total_time = time.time() - start_time

    # Unified workload result
    result = {
        "workload": config["workload"]["name"],
        "status": "completed",
        "total_execution_time_seconds": round(total_time, 2),
        "training": training_metrics,
        "evaluation": evaluation_results,
    }

    result_path = OUTPUT_DIR / "workload_results.json"

    with open(result_path, "w") as file:
        json.dump(result, file, indent=4)

    print("\nWorkload execution completed.")
    print("Result file:", result_path)

    return result


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint",
    )

    args = parser.parse_args()

    results = run_workload(resume=args.resume)

    print("\nUnified workload results:")
    print(json.dumps(results, indent=4))
