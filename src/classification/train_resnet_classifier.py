
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from src.classification.resnet_classifier import (
    BrainTumorDataset,
    ResNetClassifier,
    LABEL_NAMES,
    NUM_CLASSES,
)

EPOCHS = 5
BATCH_SIZE = 2
LEARNING_RATE = 0.0001

OUTPUT_DIR = Path("outputs/models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT = OUTPUT_DIR / "resnet18_multilabel_best.pth"


def calculate_metrics(targets, predictions):
    results = []

    for i, name in enumerate(LABEL_NAMES):
        tp = np.sum((targets[:, i] == 1) & (predictions[:, i] == 1))
        fp = np.sum((targets[:, i] == 0) & (predictions[:, i] == 1))
        fn = np.sum((targets[:, i] == 1) & (predictions[:, i] == 0))

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        results.append((name, precision, recall, f1))

    return results


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    train_dataset = BrainTumorDataset("train")
    val_dataset = BrainTumorDataset("validation")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Calculate class weights from training masks only
    positive_counts = np.zeros(NUM_CLASSES)

    for name in train_dataset.names:
        mask = np.load(train_dataset.__class__.__module__ and
                       train_dataset.__class__.__module__ and
                       Path("data/processed_v2/masks/2d") / f"{name}.npy")
        for i, label in enumerate((1, 2, 3)):
            positive_counts[i] += np.any(mask == label)

    negative_counts = len(train_dataset) - positive_counts
    pos_weights = negative_counts / np.maximum(positive_counts, 1)

    pos_weights = torch.tensor(
        pos_weights, dtype=torch.float32, device=device
    )

    model = ResNetClassifier().to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    print("Starting ResNet18 multi-label training")
    print("Device:", device)
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Epochs:", EPOCHS)

    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        all_targets = []
        all_predictions = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                probabilities = torch.sigmoid(outputs)
                predictions = (probabilities >= 0.5).int()

                all_targets.append(labels.cpu().numpy())
                all_predictions.append(predictions.cpu().numpy())

        val_loss /= len(val_loader)

        targets = np.concatenate(all_targets)
        predictions = np.concatenate(all_predictions)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation loss: {val_loss:.4f}")

        for name, precision, recall, f1 in calculate_metrics(
            targets, predictions
        ):
            print(
                f"{name}: Precision={precision:.4f}, "
                f"Recall={recall:.4f}, F1={f1:.4f}"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": val_loss,
                    "positive_weights": pos_weights.cpu(),
                },
                CHECKPOINT,
            )

            print("Best model checkpoint saved.")

    print("\nTraining completed.")
    print("Best validation loss:", round(best_val_loss, 4))
    print("Checkpoint:", CHECKPOINT)


if __name__ == "__main__":
    main()

