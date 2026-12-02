
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18


ROOT = Path("data/processed_v2")
IMAGE_DIR = ROOT / "images/2d"
MASK_DIR = ROOT / "masks/2d"
SPLIT_DIR = ROOT / "splits_patient_v2"

LABEL_NAMES = ["Necrosis", "Edema", "Enhancing tumour"]
NUM_CLASSES = 3
IMAGE_SIZE = 224


class BrainTumorDataset(Dataset):

    def __init__(self, split):
        self.names = (SPLIT_DIR / f"{split}.txt").read_text().splitlines()
        self.split = split

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]

        image = np.load(IMAGE_DIR / f"{name}.npy").astype(np.float32)
        mask = np.load(MASK_DIR / f"{name}.npy")

        # Standardize each MRI slice independently
        mean = image.mean()
        std = image.std()
        image = (image - mean) / max(float(std), 1e-6)

        image = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)
        image = F.interpolate(
            image,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        ).squeeze(0)

        # Convert grayscale into three channels
        image = image.repeat(3, 1, 1)

        # Multi-label targets: 1=Necrosis, 2=Edema, 3=Enhancing
        labels = np.array(
            [np.any(mask == label) for label in (1, 2, 3)],
            dtype=np.float32
        )

        return image, torch.from_numpy(labels)


class ResNetClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = resnet18(weights=None)
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            NUM_CLASSES
        )

    def forward(self, x):
        return self.model(x)


def main():

    print("Preparing classification datasets...")

    train_dataset = BrainTumorDataset("train")
    val_dataset = BrainTumorDataset("validation")

    # Calculate positive weights using training labels only
    positive_counts = np.zeros(NUM_CLASSES)

    for i in range(len(train_dataset)):
        _, labels = train_dataset[i]
        positive_counts += labels.numpy()

    negative_counts = len(train_dataset) - positive_counts
    pos_weights = negative_counts / np.maximum(positive_counts, 1)

    print("\nTraining samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    print("\nPositive training labels:")
    for name, count, weight in zip(
        LABEL_NAMES, positive_counts, pos_weights
    ):
        print(f"{name}: {int(count)} | positive weight: {weight:.3f}")

    train_loader = DataLoader(
        train_dataset, batch_size=2, shuffle=True
    )

    images, labels = next(iter(train_loader))

    print("\nBatch verification:")
    print("Image shape:", tuple(images.shape))
    print("Label shape:", tuple(labels.shape))
    print("Image dtype:", images.dtype)
    print("Labels:")
    print(labels)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model = ResNetClassifier().to(device)

    print("\nModel:", "ResNet18")
    print("Output classes:", NUM_CLASSES)
    print("Device:", device)
    print("Classification setup: SUCCESS")


if __name__ == "__main__":
    main()
