from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from src.classification.resnet_classifier import BrainTumorDataset, ResNetClassifier, LABEL_NAMES

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dataset = BrainTumorDataset("validation")
    checkpoint = torch.load("outputs/models/resnet18_multilabel_best.pth", map_location=device, weights_only=False)

    model = ResNetClassifier().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    activations = {}
    gradients = {}

    def forward_hook(module, inputs, output):
        activations["value"] = output
        output.register_hook(lambda grad: gradients.__setitem__("value", grad))

    hook = model.model.layer4[-1].register_forward_hook(forward_hook)
    output_dir = Path("outputs/gradcam")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("RESNET18 GRAD-CAM")
    print("Device:", device)
    print("Using validation slices:", len(dataset))

    for class_index, class_name in enumerate(LABEL_NAMES):
        found = False

        for index in range(len(dataset)):
            image, labels = dataset[index]
            model.zero_grad(set_to_none=True)
            logits = model(image.unsqueeze(0).to(device))
            probability = torch.sigmoid(logits)[0, class_index].item()

            if labels[class_index].item() == 1 and probability >= 0.5:
                logits[0, class_index].backward()

                activation = activations["value"]
                gradient = gradients["value"]
                weights = gradient.mean(dim=(2, 3), keepdim=True)
                cam = (weights * activation).sum(dim=1, keepdim=True).relu()
                cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
                cam = cam[0, 0].detach().cpu().numpy()
                cam = cam / (cam.max() + 1e-8)

                original = image[0].numpy()
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.imshow(original, cmap="gray")
                ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
                ax.set_title(f"{class_name} Grad-CAM | Probability: {probability:.3f}")
                ax.axis("off")

                filename = class_name.lower().replace(" ", "_") + "_gradcam.png"
                fig.savefig(output_dir / filename, bbox_inches="tight", dpi=150)
                plt.close(fig)

                print(f"{class_name}: saved {output_dir / filename}")
                print(f"  Validation slice: {dataset.names[index]}")
                print(f"  Predicted probability: {probability:.4f}")
                found = True
                break

        if not found:
            print(f"{class_name}: no correctly predicted positive validation slice found")

    hook.remove()
    print("Grad-CAM generation completed. Test patient was not accessed.")

if __name__ == "__main__":
    main()
