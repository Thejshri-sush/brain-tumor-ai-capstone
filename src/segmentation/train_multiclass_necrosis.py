from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from src.segmentation.unet_multiclass import UNetMultiClass


ROOT = Path("data/processed_v2")
IMAGE_DIR = ROOT / "images/2d"
MASK_DIR = ROOT / "masks/2d"
SPLIT_DIR = ROOT / "splits_patient_v2"

OUTPUT_DIR = Path("outputs/models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 2
EPOCHS = 3
LEARNING_RATE = 1e-3
NUM_CLASSES = 4
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class BrainMRIMultiClassDataset(Dataset):
    def __init__(self, split):
        split_file = SPLIT_DIR / f"{split}.txt"

        self.names = [
            line.strip()
            for line in split_file.read_text().splitlines()
            if line.strip()
        ]

        if not self.names:
            raise ValueError(f"No samples found for {split}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]

        image = np.load(IMAGE_DIR / f"{name}.npy").astype(np.float32)
        mask = np.load(MASK_DIR / f"{name}.npy").astype(np.int64)

        if image.shape != (192, 256):
            raise ValueError(f"Invalid image shape: {name}")

        if mask.shape != (192, 256):
            raise ValueError(f"Invalid mask shape: {name}")

        if not np.isfinite(image).all():
            raise ValueError(f"Non-finite image: {name}")

        if not np.isin(mask, [0, 1, 2, 3]).all():
            raise ValueError(f"Invalid mask labels: {name}")

        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask)

        return image, mask


def calculate_class_weights():
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    names = [
        line.strip()
        for line in (SPLIT_DIR / "train.txt").read_text().splitlines()
        if line.strip()
    ]

    for name in names:
        mask = np.load(MASK_DIR / f"{name}.npy")
        counts += np.bincount(
            mask.ravel(),
            minlength=NUM_CLASSES,
        )[:NUM_CLASSES]

    frequencies = counts / counts.sum()
    weights = 1.0 / np.sqrt(frequencies)
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.25, 5.0)

    print("Training class counts:", counts.tolist())
    print("Class weights:", weights.tolist())

    return torch.tensor(weights, dtype=torch.float32)


def calculate_slice_sampling_weights(dataset):
    weights = []
    necrosis_count = 0
    enhancing_count = 0
    edema_count = 0
    background_count = 0
    for name in dataset.names:
        mask = np.load(MASK_DIR / f"{name}.npy")
        labels = np.unique(mask)
        if 1 in labels:
            weights.append(8.0)
            necrosis_count += 1
        elif 3 in labels:
            weights.append(4.0)
            enhancing_count += 1
        elif 2 in labels:
            weights.append(2.0)
            edema_count += 1
        else:
            weights.append(1.0)
            background_count += 1
    print("Necrosis-containing slices:", necrosis_count)
    print("Enhancing-only slices:", enhancing_count)
    print("Edema-only slices:", edema_count)
    print("Background-only slices:", background_count)
    return torch.DoubleTensor(weights)


def multiclass_dice_loss(logits, targets):
    probabilities = torch.softmax(logits, dim=1)

    one_hot = nn.functional.one_hot(
        targets,
        num_classes=NUM_CLASSES,
    ).permute(0, 3, 1, 2).float()

    dimensions = (0, 2, 3)

    intersection = (probabilities * one_hot).sum(dimensions)
    denominator = probabilities.sum(dimensions) + one_hot.sum(dimensions)

    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)

    # Exclude background and classes absent from this batch.
    present_classes = one_hot.sum(dimensions) > 0

    # Include only tumour classes present in the ground truth.
    present_tumor_classes = present_classes[1:]

    if not present_tumor_classes.any():
        # Background-only batch: cross-entropy still provides learning.
        return logits.sum() * 0.0

    selected_dice = dice[1:][present_tumor_classes]

    return 1.0 - selected_dice.mean()


def evaluate(model, loader, device):
    model.eval()

    intersection = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    prediction_sum = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    target_sum = torch.zeros(NUM_CLASSES, dtype=torch.float64)

    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            predictions = torch.argmax(logits, dim=1)

            total_loss += nn.functional.cross_entropy(
                logits, masks
            ).item()
            total_batches += 1

            for class_id in range(NUM_CLASSES):
                predicted_class = predictions == class_id
                target_class = masks == class_id

                intersection[class_id] += (
                    predicted_class & target_class
                ).sum().item()

                prediction_sum[class_id] += predicted_class.sum().item()
                target_sum[class_id] += target_class.sum().item()

    dice_scores = {}

    for class_id in range(NUM_CLASSES):
        denominator = prediction_sum[class_id] + target_sum[class_id]

        if denominator == 0:
            dice_scores[class_id] = float("nan")
        else:
            dice_scores[class_id] = (
                2.0 * intersection[class_id] / denominator
            ).item()

    mean_tumor_dice = np.nanmean([
        dice_scores[1],
        dice_scores[2],
        dice_scores[3],
    ])

    return total_loss / total_batches, dice_scores, mean_tumor_dice


def main():
    set_seed(SEED)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print("Device:", device)

    train_dataset = BrainMRIMultiClassDataset("train")
    val_dataset = BrainMRIMultiClassDataset("validation")

    sampling_weights = calculate_slice_sampling_weights(train_dataset)
    sampler = WeightedRandomSampler(
        weights=sampling_weights,
        num_samples=len(train_dataset),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print("Training slices:", len(train_dataset))
    print("Validation slices:", len(val_dataset))

    model = UNetMultiClass(
        in_channels=1,
        num_classes=NUM_CLASSES,
        features=16,
    ).to(device)

    class_weights = calculate_class_weights().to(device)

    cross_entropy = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_dice = -1.0
    checkpoint_path = OUTPUT_DIR / "unet_multiclass_necrosis_best.pth"

    for epoch in range(EPOCHS):
        model.train()

        running_loss = 0.0

        for batch_index, (images, masks) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            logits = model(images)

            ce_loss = cross_entropy(logits, masks)
            dice_loss = multiclass_dice_loss(logits, masks)

            loss = ce_loss + dice_loss

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (batch_index + 1) % 25 == 0 or batch_index + 1 == len(train_loader):
                print(f"Epoch {epoch + 1}/{EPOCHS} | Batch {batch_index + 1}/{len(train_loader)} | Loss: {loss.item():.4f}", flush=True)

        train_loss = running_loss / len(train_loader)

        val_loss, dice_scores, mean_tumor_dice = evaluate(
            model,
            val_loader,
            device,
        )

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation loss: {val_loss:.4f}")

        for class_id, class_name in enumerate([
            "Background",
            "Necrosis",
            "Edema",
            "Enhancing lesion",
        ]):
            score = dice_scores[class_id]
            print(f"{class_name} Dice: {score:.4f}")

        print(f"Mean tumour Dice: {mean_tumor_dice:.4f}")

        if np.isfinite(mean_tumor_dice) and mean_tumor_dice > best_dice:
            best_dice = mean_tumor_dice

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "mean_tumor_dice": best_dice,
                    "class_weights": class_weights.cpu(),
                },
                checkpoint_path,
            )

            print("Best model checkpoint saved.")

    print("\nTRAINING COMPLETED")
    print("Best validation tumour Dice:", best_dice)
    print("Checkpoint:", checkpoint_path)


if __name__ == "__main__":
    main()
