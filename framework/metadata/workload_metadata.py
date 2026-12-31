"""
Standard workload metadata representation.
"""


def build_workload_metadata(config):
    """Extract workload characteristics from a workload configuration."""

    workload = config.get("workload", {})
    dataset = config.get("dataset", {})
    training = config.get("training", {})
    evaluation = config.get("evaluation", {})

    return {
        "schema_version": "1.0",

        "workload": {
            "name": workload.get("name"),
            "framework": workload.get("framework"),
            "model": workload.get("model"),
            "description": workload.get("description"),
        },

        "dataset": {
            "name": dataset.get("name"),
            "num_classes": dataset.get("num_classes"),
            "image_size": dataset.get("image_size"),
            "channels": dataset.get("channels"),
            "train_samples": dataset.get("train_samples"),
            "test_samples": dataset.get("test_samples"),
            "data_dir": dataset.get("data_dir"),
        },

        "training": {
            "batch_size": training.get("batch_size"),
            "epochs": training.get("epochs"),
            "learning_rate": training.get("learning_rate"),
            "optimizer": training.get("optimizer"),
            "num_workers": training.get("num_workers"),
        },

        "evaluation": {
            "batch_size": evaluation.get("batch_size"),
        },
    }
