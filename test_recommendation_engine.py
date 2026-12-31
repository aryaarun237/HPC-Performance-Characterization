
from framework.config.config_manager import ConfigManager
from framework.metadata.system_metadata import collect_system_metadata
from framework.metadata.workload_metadata import build_workload_metadata

from framework.recommendation.recommendation_engine import (
    characterize_workload,
    recommend_tools
)

CONFIG_PATH = (
    "workload/resnet50_cifar10/configs/workload.yaml"
)

# Load workload configuration
config_manager = ConfigManager(CONFIG_PATH)
config = config_manager.load_config()
config_manager.validate_config()

# Collect metadata
system_metadata = collect_system_metadata()
workload_metadata = build_workload_metadata(config)

# Characterize workload
characteristics = characterize_workload(workload_metadata)

print("\nWORKLOAD CHARACTERISTICS")
print("------------------------")

for characteristic in characteristics:
    print("-", characteristic)

# Generate recommendations
recommendations = recommend_tools(
    system_metadata,
    workload_metadata
)

print("\nTOOL RECOMMENDATIONS")
print("--------------------")

for item in recommendations:
    print("\nTool:", item["tool"])
    print("Suitable:", item["suitable"])
    print("Installed:", item["installed"])
    print("Adapter registered:", item["adapter_registered"])
    print("Executable:", item["executable"])
    print("Reason:", item["reason"])

# MLPerf Storage must not be recommended
recommended_names = [
    item["tool"] for item in recommendations
]

assert "mlperf_storage" not in recommended_names

print("\nRECOMMENDATION ENGINE TEST PASSED")
