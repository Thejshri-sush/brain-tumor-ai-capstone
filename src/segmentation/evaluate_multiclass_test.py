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
SPLIT_FILE = ROOT / "splits_patient_v2/test.txt"
CHECKPOINT = Path("outputs/models/unet_multiclass_necrosis_best.pth")
OUTPUT_DIR = Path("outputs/multiclass_test_necrosis_eval")
CLASS_NAMES = ["Background", "Necrosis", "Edema", "Enhancing tumour"]
NUM_CLASSES = 4

def calculate_metrics(confusion):
    results = {}
    for class_id, name in enumerate(CLASS_NAMES):
        intersection = int(confusion[class_id, class_id])
        target_pixels = int(confusion[class_id, :].sum())
        predicted_pixels = int(confusion[:, class_id].sum())
        dice_denominator = target_pixels + predicted_pixels
        iou_denominator = target_pixels + predicted_pixels - intersection
        dice = 2 * intersection / dice_denominator if dice_denominator else float("nan")
        iou = intersection / iou_denominator if iou_denominator else float("nan")
        results[name] = {"dice": dice, "iou": iou, "ground_truth_pixels": target_pixels, "predicted_pixels": predicted_pixels}
    return results

def main():
    print("========== INDEPENDENT U-NET TEST EVALUATION ==========")
    if not CHECKPOINT.exists() or not SPLIT_FILE.exists():
        raise FileNotFoundError("Checkpoint or test split is missing")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"{OUTPUT_DIR} already exists; preserving existing results")
    names = [line.strip() for line in SPLIT_FILE.read_text().splitlines() if line.strip()]
    patients = {name.split("_slice_")[0] for name in names}
    if len(names) != 60 or patients != {"UPENN-GBM-00010"}:
        raise ValueError(f"Unexpected test split: {len(names)} slices, {patients}")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = UNetMultiClass(in_channels=1, num_classes=NUM_CLASSES, features=16).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("Patient:", sorted(patients))
    print("Test slices:", len(names))
    print("Device:", device)
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    OUTPUT_DIR.mkdir(parents=True)
    prediction_dir = OUTPUT_DIR / "predicted_masks"
    visualization_dir = OUTPUT_DIR / "visualizations"
    prediction_dir.mkdir()
    visualization_dir.mkdir()
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    tumour_indices = []
    for index, name in enumerate(names):
        image_path = IMAGE_DIR / f"{name}.npy"
        mask_path = MASK_DIR / f"{name}.npy"
        if not image_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Missing test pair: {name}")
        image = np.load(image_path).astype(np.float32)
        target = np.load(mask_path).astype(np.int64)
        if image.shape != (192, 256) or target.shape != (192, 256):
            raise ValueError(f"Unexpected array shape: {name}")
        if not np.isfinite(image).all() or not np.isin(target, [0, 1, 2, 3]).all():
            raise ValueError(f"Invalid image or mask values: {name}")
        tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)
        with torch.inference_mode():
            prediction = torch.argmax(model(tensor), dim=1)[0].cpu().numpy()
        np.save(prediction_dir / f"{name}_prediction.npy", prediction)
        confusion += np.bincount(target.ravel() * NUM_CLASSES + prediction.ravel(), minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
        if np.any(target > 0):
            tumour_indices.append(index)
        if (index + 1) % 10 == 0:
            print(f"Processed {index + 1}/{len(names)} slices")
    metrics = calculate_metrics(confusion)
    tumour_dice = [metrics[name]["dice"] for name in CLASS_NAMES[1:] if np.isfinite(metrics[name]["dice"])]
    tumour_iou = [metrics[name]["iou"] for name in CLASS_NAMES[1:] if np.isfinite(metrics[name]["iou"])]
    mean_dice = float(np.mean(tumour_dice)) if tumour_dice else float("nan")
    mean_iou = float(np.mean(tumour_iou)) if tumour_iou else float("nan")
    report = {"evaluation": "Independent test", "patient": "UPENN-GBM-00010", "number_of_slices": len(names), "checkpoint": str(CHECKPOINT), "checkpoint_epoch": int(checkpoint["epoch"]), "confusion_matrix_rows_ground_truth_columns_prediction": confusion.tolist(), "class_metrics": metrics, "mean_tumour_dice": mean_dice, "mean_tumour_iou": mean_iou}
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(report, indent=4, allow_nan=True))
    lines = ["MULTICLASS U-NET INDEPENDENT TEST REPORT", "Patient: UPENN-GBM-00010", f"Test slices: {len(names)}", f"Checkpoint epoch: {checkpoint[chr(101)+chr(112)+chr(111)+chr(99)+chr(104)]}", "", "CLASS METRICS"]
    for name, values in metrics.items():
        lines.extend([name, f"Dice: {values[chr(100)+chr(105)+chr(99)+chr(101)]:.6f}", f"IoU: {values[chr(105)+chr(111)+chr(117)]:.6f}", f"Ground truth pixels: {values[chr(103)+chr(114)+chr(111)+chr(117)+chr(110)+chr(100)+chr(95)+chr(116)+chr(114)+chr(117)+chr(116)+chr(104)+chr(95)+chr(112)+chr(105)+chr(120)+chr(101)+chr(108)+chr(115)]}", f"Predicted pixels: {values[chr(112)+chr(114)+chr(101)+chr(100)+chr(105)+chr(99)+chr(116)+chr(101)+chr(100)+chr(95)+chr(112)+chr(105)+chr(120)+chr(101)+chr(108)+chr(115)]}", ""])
    lines.extend([f"Mean tumour Dice: {mean_dice:.6f}", f"Mean tumour IoU: {mean_iou:.6f}", "", "Confusion matrix (rows=ground truth, columns=prediction):", str(confusion)])
    (OUTPUT_DIR / "test_report.txt").write_text("\n".join(lines))
    if tumour_indices:
        positions = sorted(set([tumour_indices[0], tumour_indices[len(tumour_indices)//2], tumour_indices[-1]]))
        label_map = ListedColormap(["black", "red", "lime", "cyan"])
        for index in positions:
            name = names[index]
            image = np.load(IMAGE_DIR / f"{name}.npy")
            target = np.load(MASK_DIR / f"{name}.npy")
            prediction = np.load(prediction_dir / f"{name}_prediction.npy")
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            for ax, array, title in zip(axes, [image, target, prediction], ["MRI", "Ground Truth", "U-Net Prediction"]):
                ax.imshow(array, cmap="gray" if title == "MRI" else label_map, vmin=None if title == "MRI" else 0, vmax=None if title == "MRI" else 3)
                ax.set_title(title)
                ax.axis("off")
            fig.suptitle(name)
            fig.tight_layout()
            fig.savefig(visualization_dir / f"{name}_comparison.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    print("\nTEST RESULTS")
    for name, values in metrics.items():
        print(f"{name}: Dice={values[chr(100)+chr(105)+chr(99)+chr(101)]:.4f}, IoU={values[chr(105)+chr(111)+chr(117)]:.4f}")
    print("Mean tumour Dice:", round(mean_dice, 6))
    print("Mean tumour IoU:", round(mean_iou, 6))
    print("Reports and visualizations saved in:", OUTPUT_DIR)
    print("Independent test evaluation completed. No training or threshold tuning performed.")

if __name__ == "__main__":
    main()
