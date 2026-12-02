from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from src.preprocessing.inference_preprocessing import prepare_nifti_volume
from src.segmentation.unet_multiclass import UNetMultiClass

CHECKPOINT_PATH = Path("outputs/models/unet_multiclass_necrosis_best.pth")
EXPECTED_XY_SHAPE = (192, 256)
EXPECTED_SPACING = (0.9375, 0.9375, 3.0)

def run_segmentation(input_path, output_path):
    input_path = Path(input_path)
    output_path = Path(output_path)

    volume, affine, spacing = prepare_nifti_volume(input_path)

    if volume.shape[:2] != EXPECTED_XY_SHAPE:
        raise ValueError(
            "Unsupported MRI dimensions. Expected first two dimensions: "
            + str(EXPECTED_XY_SHAPE) + ", received: " + str(volume.shape[:2])
        )

    if not np.allclose(spacing, EXPECTED_SPACING, atol=1e-4):
        raise ValueError(
            "Unsupported voxel spacing. Expected: "
            + str(EXPECTED_SPACING) + ", received: " + str(spacing)
        )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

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

    with torch.no_grad():
        for index in range(volume.shape[2]):
            slice_image = volume[:, :, index].copy()
            tensor = torch.from_numpy(slice_image).unsqueeze(0).unsqueeze(0).to(device)
            logits = model(tensor)
            predicted_slice = torch.argmax(logits, dim=1)
            prediction[:, :, index] = predicted_slice[0].cpu().numpy().astype(np.uint8)

    source_image = nib.load(str(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_image = nib.Nifti1Image(
        prediction,
        affine,
        header=source_image.header.copy()
    )
    output_image.set_data_dtype(np.uint8)
    output_image.set_qform(affine, code=1)
    output_image.set_sform(affine, code=1)
    nib.save(output_image, str(output_path))

    return {
        "shape": list(prediction.shape),
        "voxel_spacing_mm": list(spacing),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "device": str(device),
        "class_voxel_counts": {
            str(int(label)): int(count)
            for label, count in zip(*np.unique(prediction, return_counts=True))
        },
        "output_path": str(output_path)
    }
