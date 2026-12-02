from pathlib import Path
import json

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.segmentation.unet_multiclass import UNetMultiClass


ROOT = Path("data/processed_v2")
IMAGE_DIR = ROOT / "images/2d"
MASK_DIR = ROOT / "masks/2d"
SPLIT_FILE = ROOT / "splits_patient_v2/validation.txt"

CHECKPOINT = Path(
    "outputs/models/unet_multiclass_necrosis_best.pth"
)

OUTPUT_DIR = Path("outputs/multiclass_validation_necrosis_eval")

CLASS_NAMES = [
    "Background",
    "Necrosis",
    "Edema",
    "Enhancing tumour",
]

NUM_CLASSES = 4


def calculate_metrics(confusion):
    results = {}

    for class_id, name in enumerate(CLASS_NAMES):
        intersection = int(confusion[class_id, class_id])
        target_pixels = int(confusion[class_id, :].sum())
        predicted_pixels = int(confusion[:, class_id].sum())

        denominator_dice = target_pixels + predicted_pixels
        denominator_iou = (
            target_pixels + predicted_pixels - intersection
        )

        dice = (
            2 * intersection / denominator_dice
            if denominator_dice else float("nan")
        )

        iou = (
            intersection / denominator_iou
            if denominator_iou else float("nan")
        )

        results[name] = {
            "dice": dice,
            "iou": iou,
            "ground_truth_pixels": target_pixels,
            "predicted_pixels": predicted_pixels,
        }

    return results


def main():
    print("========== MULTICLASS VALIDATION EVALUATION ==========")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Validation split not found: {SPLIT_FILE}")

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. "
            "Please preserve it; choose a new output folder before rerunning."
        )

    names = [
        line.strip()
        for line in SPLIT_FILE.read_text().splitlines()
        if line.strip()
    ]

    if len(names) != 60:
        raise ValueError(f"Expected 60 validation slices, found {len(names)}")

    patients = {name.split("_slice_")[0] for name in names}

    if patients != {"UPENN-GBM-00002"}:
        raise ValueError(f"Unexpected validation patients: {patients}")

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("Device:", device)
    print("Validation slices:", len(names))
    print("Validation patient:", sorted(patients))

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    model = UNetMultiClass(
        in_channels=1,
        num_classes=NUM_CLASSES,
        features=16,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded checkpoint:", CHECKPOINT)
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Stored validation tumour Dice:",
          checkpoint.get("mean_tumor_dice"))

    OUTPUT_DIR.mkdir(parents=True)
    prediction_dir = OUTPUT_DIR / "predicted_masks"
    visualization_dir = OUTPUT_DIR / "visualizations"
    prediction_dir.mkdir()
    visualization_dir.mkdir()

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64,
    )

    tumour_slice_indices = []

    for index, name in enumerate(names):
        image_path = IMAGE_DIR / f"{name}.npy"
        mask_path = MASK_DIR / f"{name}.npy"

        if not image_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Missing image or mask: {name}")

        image = np.load(image_path).astype(np.float32)
        target = np.load(mask_path).astype(np.int64)

        if image.shape != (192, 256) or target.shape != (192, 256):
            raise ValueError(f"Invalid array shape: {name}")

        if not np.isfinite(image).all():
            raise ValueError(f"Non-finite MRI values: {name}")

        if not np.isin(target, [0, 1, 2, 3]).all():
            raise ValueError(f"Invalid mask labels: {name}")

        # Match the training input: raw float32 MRI, no extra normalization.
        tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)
        tensor = tensor.to(device)

        with torch.inference_mode():
            logits = model(tensor)
            prediction = torch.argmax(logits, dim=1)[0].cpu().numpy()

        np.save(prediction_dir / f"{name}_prediction.npy", prediction)

        # Rows = ground truth, columns = predicted class.
        confusion += np.bincount(
            target.ravel() * NUM_CLASSES + prediction.ravel(),
            minlength=NUM_CLASSES ** 2,
        ).reshape(NUM_CLASSES, NUM_CLASSES)

        if np.any(target > 0):
            tumour_slice_indices.append(index)

        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{len(names)} slices")

    metrics = calculate_metrics(confusion)

    tumour_dice_values = [
        metrics[name]["dice"]
        for name in CLASS_NAMES[1:]
        if np.isfinite(metrics[name]["dice"])
    ]

    mean_tumour_dice = (
        float(np.mean(tumour_dice_values))
        if tumour_dice_values else float("nan")
    )

    tumour_iou_values = [
        metrics[name]["iou"]
        for name in CLASS_NAMES[1:]
        if np.isfinite(metrics[name]["iou"])
    ]

    mean_tumour_iou = (
        float(np.mean(tumour_iou_values))
        if tumour_iou_values else float("nan")
    )

    report = {
        "evaluation": "Validation only",
        "patient": "UPENN-GBM-00002",
        "number_of_slices": len(names),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "confusion_matrix_rows_ground_truth_columns_prediction":
            confusion.tolist(),
        "class_metrics": metrics,
        "mean_tumour_dice": mean_tumour_dice,
        "mean_tumour_iou": mean_tumour_iou,
    }

    # Save a machine-readable report.
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=4, allow_nan=True)
    )

    # Save a human-readable report.
    lines = [
        "MULTICLASS U-NET VALIDATION REPORT",
        "==================================",
        "Patient: UPENN-GBM-00002",
        f"Validation slices: {len(names)}",
        f"Checkpoint: {CHECKPOINT}",
        f"Checkpoint epoch: {checkpoint['epoch']}",
        "",
        "CLASS METRICS",
        "-------------",
    ]

    for name, values in metrics.items():
        lines.extend([
            name,
            f"  Dice: {values['dice']:.6f}",
            f"  IoU: {values['iou']:.6f}",
            f"  Ground truth pixels: {values['ground_truth_pixels']}",
            f"  Predicted pixels: {values['predicted_pixels']}",
            "",
        ])

    lines.extend([
        f"Mean tumour Dice: {mean_tumour_dice:.6f}",
        f"Mean tumour IoU: {mean_tumour_iou:.6f}",
        "",
        "Confusion matrix (rows=ground truth, columns=prediction):",
        str(confusion),
    ])

    (OUTPUT_DIR / "validation_report.txt").write_text(
        "\n".join(lines)
    )

    # Create first, middle and last tumour-containing comparisons.
    if tumour_slice_indices:
        positions = [
            tumour_slice_indices[0],
            tumour_slice_indices[len(tumour_slice_indices) // 2],
            tumour_slice_indices[-1],
        ]

        sample_indices = sorted(set(positions))

        label_map = ListedColormap([
            "black", "red", "lime", "cyan"
        ])

        for index in sample_indices:
            name = names[index]
            image = np.load(IMAGE_DIR / f"{name}.npy")
            target = np.load(MASK_DIR / f"{name}.npy")
            prediction = np.load(
                prediction_dir / f"{name}_prediction.npy"
            )

            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(image, cmap="gray")
            axes[0].set_title("MRI")

            axes[1].imshow(target, cmap=label_map, vmin=0, vmax=3)
            axes[1].set_title("Ground Truth")

            axes[2].imshow(prediction, cmap=label_map, vmin=0, vmax=3)
            axes[2].set_title("U-Net Prediction")

            for ax in axes:
                ax.axis("off")

            fig.suptitle(name)
            fig.tight_layout()

            fig.savefig(
                visualization_dir / f"{name}_comparison.png",
                dpi=150,
                bbox_inches="tight",
            )
            plt.close(fig)

    print("\n========== VALIDATION RESULTS ==========")

    for name, values in metrics.items():
        print(
            f"{name}: "
            f"Dice={values['dice']:.4f}, "
            f"IoU={values['iou']:.4f}"
        )

    print(f"\nMean tumour Dice: {mean_tumour_dice:.6f}")
    print(f"Mean tumour IoU: {mean_tumour_iou:.6f}")

    print("\nSaved results in:", OUTPUT_DIR)
    print("Prediction masks:", prediction_dir)
    print("Visual comparisons:", visualization_dir)
    print("Report: validation_report.txt")
    print("\nVALIDATION EVALUATION COMPLETE.")
    print("No training was performed. Original checkpoint was not modified.")


if __name__ == "__main__":
    main()
