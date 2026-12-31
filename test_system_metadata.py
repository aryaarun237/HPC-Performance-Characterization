import json
from framework.metadata.system_metadata import collect_system_metadata

metadata = collect_system_metadata()

print("EXECUTION CONTEXT")
print(json.dumps(metadata["execution_context"], indent=2))

print("\nSYSTEM HARDWARE")
print(json.dumps({
    "cpu": metadata["system"].get("cpu"),
    "memory": metadata["system"].get("memory"),
    "gpu": metadata["system"].get("gpu"),
}, indent=2))

assert "execution_context" in metadata
assert "cpu" in metadata["system"]
assert "memory" in metadata["system"]
assert "gpu" in metadata["system"]

print("\nSYSTEM METADATA TEST PASSED")
