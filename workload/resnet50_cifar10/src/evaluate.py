
"""
Evaluate a trained ResNet50 model on CIFAR-10.
"""

import csv
import time
from pathlib import Path

import torch
import torch.nn as nn

from model import build_model
from data_loader import get_data_loaders


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "resnet50_cifar10"

CHECKPOINT_PATH = OUTPUT_DIR / "latest_checkpoint.pth"

METRICS_PATH = OUTPUT_DIR / "evaluation_metrics.csv"


def evaluate(batch_size=128):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    data_dir = PROJECT_ROOT / "data" / "cifar10"

    _, test_loader = get_data_loaders(
        data_dir=str(data_dir),
        batch_size=batch_size,
        num_workers=2,
    )

    model = build_model().to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.time()

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            total += labels.size(0)

            correct += (
                predictions == labels
            ).sum().item()

    if device.type == "cuda":
        torch.cuda.synchronize()

    evaluation_time = time.time() - start_time

    accuracy = 100.0 * correct / total

    average_loss = total_loss / len(test_loader)

    throughput = total / evaluation_time

    print("\nEvaluation Results")
    print("--------------------------")
    print("Test samples:", total)
    print(f"Test loss: {average_loss:.4f}")
    print(f"Test accuracy: {accuracy:.2f}%")
    print(f"Evaluation time: {evaluation_time:.2f} seconds")
    print(f"Inference throughput: {throughput:.2f} images/second")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(METRICS_PATH, "w", newline="") as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow([
            "test_samples",
            "test_loss",
            "test_accuracy_percent",
            "evaluation_time_seconds",
            "inference_images_per_second",
        ])

        writer.writerow([
            total,
            f"{average_loss:.4f}",
            f"{accuracy:.2f}",
            f"{evaluation_time:.2f}",
            f"{throughput:.2f}",
        ])

    print("\nEvaluation metrics saved to:", METRICS_PATH)
    return {
        "test_samples": total,
        "test_loss": average_loss,
        "test_accuracy_percent": accuracy,
        "evaluation_time_seconds": evaluation_time,
        "inference_images_per_second": throughput,
    }
if __name__ == "__main__":
    evaluate()
