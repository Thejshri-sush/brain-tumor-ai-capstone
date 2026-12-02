from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.preprocessing.inference_preprocessing import prepare_nifti_volume
from src.classification.resnet_classifier import ResNetClassifier, LABEL_NAMES

CHECKPOINT_PATH = Path("outputs/models/resnet18_multilabel_best.pth")
EXPECTED_XY_SHAPE = (192, 256)
EXPECTED_SPACING = (0.9375, 0.9375, 3.0)
IMAGE_SIZE = 224
THRESHOLD = 0.5


def run_classification(input_path):
    volume, affine, spacing = prepare_nifti_volume(input_path)

    if volume.shape[:2] != EXPECTED_XY_SHAPE:
        raise ValueError(
            "Unsupported MRI dimensions. Expected "
            + str(EXPECTED_XY_SHAPE)
            + ", received "
            + str(volume.shape[:2])
        )

    if not np.allclose(spacing, EXPECTED_SPACING, atol=1e-4):
        raise ValueError(
            "Unsupported voxel spacing. Expected "
            + str(EXPECTED_SPACING)
            + ", received "
            + str(spacing)
        )

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError("ResNet18 checkpoint not found.")

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model = ResNetClassifier().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    slice_results = []
    positive_counts = {name: 0 for name in LABEL_NAMES}

    with torch.inference_mode():
        for index in range(volume.shape[2]):
            image = volume[:, :, index].copy()

            mean = float(image.mean())
            std = float(image.std())
            image = (image - mean) / max(std, 1e-6)

            tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)

            tensor = F.interpolate(
                tensor,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False
            )

            tensor = tensor.squeeze(0).repeat(3, 1, 1)
            tensor = tensor.unsqueeze(0).to(device)

            probabilities = torch.sigmoid(model(tensor))[0].cpu().numpy()
            predictions = (probabilities >= THRESHOLD).astype(int)

            result = {
                "slice_index": index,
                "probabilities": {},
                "predictions": {}
            }

            for class_index, name in enumerate(LABEL_NAMES):
                probability = float(probabilities[class_index])
                predicted = int(predictions[class_index])

                result["probabilities"][name] = round(probability, 6)
                result["predictions"][name] = predicted
                positive_counts[name] += predicted

            slice_results.append(result)

    return {
        "status": "success",
        "model": "ResNet18 multi-label classifier",
        "checkpoint_epoch": checkpoint.get("epoch"),
        "device": str(device),
        "volume_shape": list(volume.shape),
        "voxel_spacing_mm": list(spacing),
        "threshold": THRESHOLD,
        "total_slices": len(slice_results),
        "positive_slice_counts": positive_counts,
        "slice_results": slice_results
    }
