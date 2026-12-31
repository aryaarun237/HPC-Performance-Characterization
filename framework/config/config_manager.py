"""
Central configuration manager for the HPC Performance
Characterization Framework.
"""

from pathlib import Path
import math
import yaml


class ConfigManager:
    """Load and validate YAML workload configurations."""

    REQUIRED_SECTIONS = [
        "workload",
        "dataset",
        "training",
        "evaluation",
    ]

    def __init__(self, config_path):
        self.config_path = Path(config_path).expanduser()
        self.config = None

    def load_config(self):
        """Load configuration from a YAML file."""

        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"Configuration file not found: {self.config_path}"
            )

        try:
            with self.config_path.open("r") as file:
                self.config = yaml.safe_load(file)
        except yaml.YAMLError as error:
            raise ValueError(
                f"Invalid YAML configuration: {error}"
            ) from error

        if not isinstance(self.config, dict):
            raise ValueError(
                "Configuration must contain a YAML dictionary."
            )

        return self.config

    def validate_config(self):
        """Validate required sections and basic settings."""

        if self.config is None:
            self.load_config()

        errors = []

        for section in self.REQUIRED_SECTIONS:
            if section not in self.config:
                errors.append(f"Missing required section: {section}")
            elif not isinstance(self.config[section], dict):
                errors.append(
                    f"Configuration section '{section}' must be a dictionary."
                )

        if errors:
            raise ValueError("\n".join(errors))

        workload = self.config["workload"]
        training = self.config["training"]
        evaluation = self.config["evaluation"]

        if not isinstance(workload.get("name"), str) or not workload["name"].strip():
            errors.append("Workload name must be a non-empty string.")

        for key in ["epochs", "batch_size"]:
            value = training.get(key)
            if type(value) is not int or value <= 0:
                errors.append(
                    f"Training {key} must be a positive integer."
                )

        learning_rate = training.get("learning_rate")
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            errors.append("Learning rate must be a positive finite number.")

        eval_batch_size = evaluation.get("batch_size")
        if type(eval_batch_size) is not int or eval_batch_size <= 0:
            errors.append(
                "Evaluation batch size must be a positive integer."
            )

        if errors:
            raise ValueError("\n".join(errors))

        return True

    def get_config(self):
        """Return the loaded configuration."""

        if self.config is None:
            self.load_config()

        return self.config

    def get_section(self, section):
        """Return a particular configuration section."""

        config = self.get_config()

        if section not in config:
            raise KeyError(
                f"Configuration section not found: {section}"
            )

        return config[section]
