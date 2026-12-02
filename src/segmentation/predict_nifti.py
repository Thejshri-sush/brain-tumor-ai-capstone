from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from src.preprocessing.inference_preprocessing import prepare_nifti_volume
from src.segmentation.unet_multiclass import UNetMultiClass


INPUT_PATH = "outputs/reconstructed/UPENN-GBM-00002_FLAIR_dicom_reconstructed.nii.gz"
CHECKPOINT_PATH = "outputs/models/unet_multiclass_necrosis_best.pth"
OUTPUT_PATH = Path("outputs/predictions/UPENN-GBM-00002_unet_prediction.nii.gz")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    volume, affine, spacing = prepare_nifti_volume(INPUT_PATH)
    source_image = nib.load(INPUT_PATH)

    model = UNetMultiClass(
        in_channels=1,
        num_classes=4,
        features=16
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prediction = np.zeros(volume.shape, dtype=np.uint8)

    print("Starting 3D segmentation...")
    print("Device:", device)
    print("Input volume:", volume.shape)
    print("Checkpoint epoch:", checkpoint.get("epoch"))

    with torch.no_grad():
        for index in range(volume.shape[2]):
            slice_image = volume[:, :, index].copy()
            tensor = torch.from_numpy(slice_image).unsqueeze(0).unsqueeze(0)
            tensor = tensor.to(device)

            logits = model(tensor)
            predicted_slice = torch.argmax(logits, dim=1)
            prediction[:, :, index] = predicted_slice[0].cpu().numpy().astype(np.uint8)

            if (index + 1) % 10 == 0:
                print("Processed slices:", index + 1, "/", volume.shape[2])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    output_image = nib.Nifti1Image(
        prediction,
        affine,
        header=source_image.header.copy()
    )
    output_image.set_data_dtype(np.uint8)
    output_image.set_qform(affine, code=1)
    output_image.set_sform(affine, code=1)
    nib.save(output_image, str(OUTPUT_PATH))

    print("\n3D inference completed.")
    print("Output:", OUTPUT_PATH)
    print("Prediction shape:", prediction.shape)
    print("Voxel spacing:", spacing)

    classes, counts = np.unique(prediction, return_counts=True)
    print("Predicted voxel counts:")
    for label, count in zip(classes, counts):
        print("Class", int(label), ":", int(count))

    print("Output affine preserved:", np.allclose(nib.load(str(OUTPUT_PATH)).affine, affine))


if __name__ == "__main__":
    main()
