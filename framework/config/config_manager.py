"""
Central configuration manager for the HPC Performance
Characterization Framework.
"""

from pathlib import Path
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
        self.config_path = Path(config_path)
        self.config = None

    def load_config(self):
        """Load configuration from a YAML file."""

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {self.config_path}"
            )

        try:
            with open(self.config_path, "r") as file:
                self.config = yaml.safe_load(file)

        except yaml.YAMLError as error:
            raise ValueError(
                f"Invalid YAML configuration: {error}"
            )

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
                errors.append(
                    f"Missing required section: {section}"
                )

        if errors:
            raise ValueError("\n".join(errors))

        # Validate workload information
        if not self.config["workload"].get("name"):
            errors.append("Workload name is missing.")

        # Validate training settings
        training = self.config["training"]

        for key in ["epochs", "batch_size", "learning_rate"]:
            if key not in training:
                errors.append(
                    f"Missing training setting: {key}"
                )

        if "epochs" in training and training["epochs"] <= 0:
            errors.append("Training epochs must be positive.")

        if "batch_size" in training and training["batch_size"] <= 0:
            errors.append("Training batch size must be positive.")

        if "learning_rate" in training and training["learning_rate"] <= 0:
            errors.append("Learning rate must be positive.")

        # Validate evaluation settings
        evaluation = self.config["evaluation"]

        if "batch_size" not in evaluation:
            errors.append("Evaluation batch size is missing.")
        elif evaluation["batch_size"] <= 0:
            errors.append("Evaluation batch size must be positive.")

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
