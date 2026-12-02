from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.classification.resnet_classifier import BrainTumorDataset, ResNetClassifier, LABEL_NAMES

def main():
    split = Path("data/processed_v2/splits_patient_v2/test.txt")
    names = [x.strip() for x in split.read_text().splitlines() if x.strip()]
    patients = {x.split("_slice_")[0] for x in names}
    if len(names) != 60 or patients != {"UPENN-GBM-00010"}:
        raise ValueError(f"Unexpected test split: {len(names)} slices, {patients}")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dataset = BrainTumorDataset("test")
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    checkpoint_path = Path("outputs/models/resnet18_multilabel_best.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = ResNetClassifier().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    targets_all, predictions_all = [], []
    with torch.inference_mode():
        for images, labels in loader:
            probabilities = torch.sigmoid(model(images.to(device)))
            predictions_all.append((probabilities >= 0.5).int().cpu().numpy())
            targets_all.append(labels.numpy())
    targets = np.concatenate(targets_all).astype(int)
    predictions = np.concatenate(predictions_all).astype(int)
    results = {}
    print("RESNET18 INDEPENDENT TEST EVALUATION")
    print("Patient: UPENN-GBM-00010")
    print("Test slices:", len(dataset))
    print("Checkpoint epoch:", checkpoint["epoch"])
    for i, name in enumerate(LABEL_NAMES):
        tp = int(((targets[:, i] == 1) & (predictions[:, i] == 1)).sum())
        fp = int(((targets[:, i] == 0) & (predictions[:, i] == 1)).sum())
        fn = int(((targets[:, i] == 1) & (predictions[:, i] == 0)).sum())
        tn = int(((targets[:, i] == 0) & (predictions[:, i] == 0)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        results[name] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": precision, "recall": recall, "f1": f1}
        print(f"\n{name}: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
        print(f"Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")
    macro_f1 = float(np.mean([v["f1"] for v in results.values()]))
    report = {"evaluation": "Independent test", "patient": "UPENN-GBM-00010", "slices": len(dataset), "checkpoint": str(checkpoint_path), "checkpoint_epoch": int(checkpoint["epoch"]), "threshold": 0.5, "class_metrics": results, "macro_f1": macro_f1}
    output = Path("outputs/classification_test_evaluation")
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    print("\nMacro F1:", round(macro_f1, 4))
    print("Report saved:", output / "metrics.json")

if __name__ == "__main__":
    main()
