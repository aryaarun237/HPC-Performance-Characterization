
from framework.core.experiment_manager import ExperimentManager

CONFIG_PATH = (
    "workload/resnet50_cifar10/configs/workload.yaml"
)

manager = ExperimentManager(CONFIG_PATH)

print("\nPreparing experiment...\n")

plan = manager.prepare_experiment()

print("WORKLOAD IDENTIFICATION")
print("-----------------------")
print("Workload:", manager.workload_metadata["workload"]["name"])
print("Framework:", manager.workload_metadata["workload"]["framework"])
print("Model:", manager.workload_metadata["workload"]["model"])

print("\nSYSTEM DISCOVERY")
print("----------------")
print("System metadata collected:",
      manager.system_metadata is not None)

print("\nTOOL RECOMMENDATIONS")
print("--------------------")

for tool in plan["proposed_tools"]:
    print("\nTool:", tool["tool"])
    print("Suitable:", tool["suitable"])
    print("Installed:", tool["installed"])
    print("Adapter registered:", tool["adapter_registered"])
    print("Executable:", tool["executable"])
    print("Reason:", tool["reason"])

print("\nEXPERIMENT PLAN")
print("---------------")
print("Experiment ID:", plan["experiment_id"])
print("Status:", plan["status"])
print("Selected tools:", plan["selected_tools"])

assert plan["status"] == "awaiting_user_approval"
assert manager.workload_metadata["workload"]["name"] == "resnet50_cifar10"

print("\nEXPERIMENT MANAGER TEST PASSED")
print("No workload or benchmark was executed.")
