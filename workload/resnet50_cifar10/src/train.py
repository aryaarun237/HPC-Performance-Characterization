
"""
Train ResNet50 on CIFAR-10 with checkpoint and resume support.
"""

import argparse
import csv
import time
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


def train(epochs=2, batch_size=128, learning_rate=0.01, resume=False):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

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
