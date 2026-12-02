import numpy as np
import torch
from torch.utils.data import DataLoader
from src.classification.resnet_classifier import BrainTumorDataset, ResNetClassifier, LABEL_NAMES

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dataset = BrainTumorDataset("validation")
    loader = DataLoader(dataset, batch_size=2, shuffle=False)
    checkpoint = torch.load("outputs/models/resnet18_multilabel_best.pth", map_location=device, weights_only=False)
    model = ResNetClassifier().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    targets_all, predictions_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            probabilities = torch.sigmoid(model(images.to(device)))
            predictions_all.append((probabilities >= 0.5).int().cpu().numpy())
            targets_all.append(labels.numpy())
    targets = np.concatenate(targets_all).astype(int)
    predictions = np.concatenate(predictions_all).astype(int)
    scores = []
    print("RESNET18 VALIDATION EVALUATION")
    print("Best checkpoint epoch:", checkpoint["epoch"])
    print("Validation slices:", len(dataset))
    for i, name in enumerate(LABEL_NAMES):
        tp = int(((targets[:,i] == 1) & (predictions[:,i] == 1)).sum())
        fp = int(((targets[:,i] == 0) & (predictions[:,i] == 1)).sum())
        fn = int(((targets[:,i] == 1) & (predictions[:,i] == 0)).sum())
        tn = int(((targets[:,i] == 0) & (predictions[:,i] == 0)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        scores.append(f1)
        print(f"\n{name}")
        print(f"TP: {tp} | FP: {fp} | FN: {fn} | TN: {tn}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-score: {f1:.4f}")
    print("\nMacro F1-score:", round(float(np.mean(scores)), 4))
    print("Validation evaluation completed. Test patient was not accessed.")

if __name__ == "__main__":
    main()
