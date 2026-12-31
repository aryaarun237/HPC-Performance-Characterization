
from framework.config.config_manager import ConfigManager
from framework.metadata.system_metadata import collect_system_metadata
from framework.metadata.workload_metadata import build_workload_metadata
from framework.recommendation.recommendation_engine import recommend_tools
from framework.planning.experiment_planner import ExperimentPlanner
from framework.core.orchestrator import Orchestrator


class ExperimentManager:
    """Coordinates metadata collection, recommendations and planning."""

    def __init__(self, config_path, system_metadata_collector=None):
        self.config_manager = ConfigManager(config_path)
        self.planner = ExperimentPlanner()
        self.orchestrator = Orchestrator()

        self.system_metadata_collector = (
            system_metadata_collector or collect_system_metadata
        )

        self.system_metadata = None
        self.workload_metadata = None
        self.recommendations = None
        self.plan = None

    def register_adapter(self, tool_name, adapter):
        """Register a tool adapter with the orchestrator."""
        self.orchestrator.register_adapter(tool_name, adapter)

    def prepare_experiment(self):
        """Collect metadata and generate a proposed experiment plan."""

        config = self.config_manager.load_config()
        self.config_manager.validate_config()

        self.system_metadata = self.system_metadata_collector()

        self.workload_metadata = build_workload_metadata(config)

        registered_adapters = set(
            self.orchestrator.adapters.keys()
        )

        self.recommendations = recommend_tools(
            self.system_metadata,
            self.workload_metadata,
            registered_adapters=registered_adapters
        )

        self.plan = self.planner.create_plan(
            self.system_metadata,
            self.workload_metadata,
            self.recommendations
        )

        return self.plan

    def approve_tools(self, selected_tools):
        """Approve selected tools in the generated plan."""

        if self.plan is None:
            raise RuntimeError(
                "Prepare an experiment before approving tools."
            )

        return self.planner.approve_tools(selected_tools)

    def get_plan(self):
        return self.plan
