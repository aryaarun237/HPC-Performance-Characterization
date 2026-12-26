"""
Train ResNet50 on CIFAR-10 with checkpoint, resume and optional profiling.
"""

import argparse
import csv
import json
import os
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from model import build_model
from data_loader import get_data_loaders


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "resnet50_cifar10"
CHECKPOINT_PATH = OUTPUT_DIR / "latest_checkpoint.pth"
LOG_PATH = OUTPUT_DIR / "training_metrics.csv"


def save_checkpoint(epoch, model, optimizer, best_accuracy):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_accuracy": best_accuracy,
    }, CHECKPOINT_PATH)

    print(f"Checkpoint saved: {CHECKPOINT_PATH}")


def export_operator_metrics(profiler, profile_dir, run_id):
    """Export aggregated PyTorch operator statistics as CSV and JSON."""

    profile_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for event in profiler.key_averages():
        rows.append({
            "operator": event.key,
            "calls": event.count,
            "self_cpu_time_us": round(event.self_cpu_time_total, 3),
            "cpu_time_total_us": round(event.cpu_time_total, 3),
            "self_cuda_time_us": round(
                getattr(event, "self_cuda_time_total", 0.0), 3
            ),
            "cuda_time_total_us": round(
                getattr(event, "cuda_time_total", 0.0), 3
            ),
            "self_cpu_memory_bytes": getattr(
                event, "self_cpu_memory_usage", 0
            ),
            "self_device_memory_bytes": getattr(
                event, "self_device_memory_usage", 0
            ),
        })

    csv_path = profile_dir / "operator_metrics.csv"
    fieldnames = [
        "operator",
        "calls",
        "self_cpu_time_us",
        "cpu_time_total_us",
        "self_cuda_time_us",
        "cuda_time_total_us",
        "self_cpu_memory_bytes",
        "self_device_memory_bytes",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = profile_dir / "operator_metrics.json"
    result = {
        "schema_version": "1.0",
        "tool": "pytorch_profiler",
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trace_directory": str(profile_dir),
        "operator_count": len(rows),
        "metrics": rows,
    }

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("PyTorch operator CSV:", csv_path)
    print("PyTorch operator JSON:", json_path)


def train(epochs=2, batch_size=128, learning_rate=0.01, resume=False):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    profile_enabled = os.environ.get("HPC_PROFILE", "0") == "1"
    run_id = os.environ.get(
        "HPC_PROFILE_RUN_ID",
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    profile_dir = Path(
        os.environ.get(
            "HPC_PROFILE_DIR",
            str(PROJECT_ROOT / "results" / "raw" / "pytorch" / run_id),
        )
    )

    if profile_enabled:
        profile_dir.mkdir(parents=True, exist_ok=True)
        activities = [torch.profiler.ProfilerActivity.CPU]

        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        print("PyTorch Profiler: ENABLED")
        print("Profiler output directory:", profile_dir)

        profile_context = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=1, warmup=1, active=5, repeat=1
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                str(profile_dir)
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )
    else:
        print("PyTorch Profiler: DISABLED")
        profile_context = nullcontext(None)

    data_dir = PROJECT_ROOT / "data" / "cifar10"

    train_loader, _ = get_data_loaders(
        data_dir=str(data_dir),
        batch_size=batch_size,
        num_workers=2,
    )

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=0.9,
        weight_decay=5e-4,
    )

    start_epoch = 0
    best_accuracy = 0.0

    if resume and CHECKPOINT_PATH.exists():
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"]
        best_accuracy = checkpoint["best_accuracy"]

        print(f"Resuming after epoch {start_epoch}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_exists = LOG_PATH.exists()

    with open(LOG_PATH, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)

        if not log_exists:
            writer.writerow([
                "epoch",
                "loss",
                "accuracy_percent",
                "epoch_time_seconds",
                "throughput_images_per_second",
            ])

        with profile_context as profiler:
            for epoch in range(start_epoch, epochs):

                model.train()

                if device.type == "cuda":
                    torch.cuda.synchronize()

                epoch_start = time.time()
                total_loss = 0.0
                correct = 0
                total = 0

                for images, labels in train_loader:
                    images = images.to(device)
                    labels = labels.to(device)

                    optimizer.zero_grad()

                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    predictions = outputs.argmax(dim=1)
                    total += labels.size(0)
                    correct += (predictions == labels).sum().item()

                    if profiler is not None:
                        profiler.step()

                if device.type == "cuda":
                    torch.cuda.synchronize()

                epoch_time = time.time() - epoch_start
                accuracy = 100.0 * correct / total
                average_loss = total_loss / len(train_loader)
                throughput = total / epoch_time

                best_accuracy = max(best_accuracy, accuracy)

                print(f"\nEpoch {epoch + 1}/{epochs}")
                print(f"Loss: {average_loss:.4f}")
                print(f"Training accuracy: {accuracy:.2f}%")
                print(f"Epoch time: {epoch_time:.2f} seconds")
                print(f"Throughput: {throughput:.2f} images/second")

                writer.writerow([
                    epoch + 1,
                    f"{average_loss:.4f}",
                    f"{accuracy:.2f}",
                    f"{epoch_time:.2f}",
                    f"{throughput:.2f}",
                ])
                csvfile.flush()

                save_checkpoint(
                    epoch + 1,
                    model,
                    optimizer,
                    best_accuracy,
                )

    if profile_enabled:
        export_operator_metrics(profiler, profile_dir, run_id)

    print("\nTraining completed.")
    print("Best training accuracy:", f"{best_accuracy:.2f}%")
    print("Metrics saved to:", LOG_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        resume=args.resume,
    )
