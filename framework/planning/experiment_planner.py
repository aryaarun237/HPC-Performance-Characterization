
"""Create and validate proposed experiment plans."""

from datetime import datetime, timezone
from uuid import uuid4


class ExperimentPlanner:

    def __init__(self):
        self.plans = {}

    def create_plan(
        self,
        system_metadata,
        workload_metadata,
        recommendations
    ):
        """Create a plan awaiting explicit user approval."""

        experiment_id = str(uuid4())

        proposed_tools = []

        for item in recommendations:
            proposed_tools.append({
                "tool": item["tool"],
                "category": item["category"],
                "purpose": item["purpose"],
                "priority": item.get("priority", "medium"),
                "reason": item["reason"],
                "matched_characteristics": item.get(
                    "matched_characteristics", []
                ),
                "suitable": item.get("suitable", False),
                "installed": item.get("installed", False),
                "adapter_registered": item.get(
                    "adapter_registered", False
                ),
                "executable": item.get("executable", False),
                "selected": False
            })

        plan = {
            "experiment_id": experiment_id,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "status": "awaiting_user_approval",
            "system_metadata": system_metadata,
            "workload_metadata": workload_metadata,
            "proposed_tools": proposed_tools,
            "selected_tools": []
        }

        self.plans[experiment_id] = plan

        return plan

    def approve_tools(self, selected_tools):
        """Approve only tools that are marked executable."""

        if not self.plans:
            raise RuntimeError("No experiment plan has been created.")

        # Use the most recently created plan.
        plan = list(self.plans.values())[-1]

        if plan["status"] != "awaiting_user_approval":
            raise RuntimeError(
                "This plan is not awaiting approval."
            )

        if len(selected_tools) != len(set(selected_tools)):
            raise ValueError("Duplicate tool selections are not allowed.")

        proposed = {
            item["tool"]: item
            for item in plan["proposed_tools"]
        }

        unknown = [
            tool for tool in selected_tools
            if tool not in proposed
        ]

        if unknown:
            raise ValueError(f"Unknown tools selected: {unknown}")

        not_ready = [
            tool for tool in selected_tools
            if not proposed[tool]["executable"]
        ]

        if not_ready:
            raise ValueError(
                f"Tools are not ready for execution: {not_ready}"
            )

        for item in plan["proposed_tools"]:
            item["selected"] = item["tool"] in selected_tools

        plan["selected_tools"] = list(selected_tools)
        plan["status"] = "approved"

        return plan

    def get_plan(self, experiment_id):
        """Retrieve a plan using its experiment ID."""
        return self.plans.get(experiment_id)
