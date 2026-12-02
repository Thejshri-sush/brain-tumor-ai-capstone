from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

mri_path = "outputs/reconstructed/UPENN-GBM-00002_FLAIR_dicom_reconstructed.nii.gz"
mask_path = "outputs/predictions/UPENN-GBM-00002_unet_prediction.nii.gz"
output_dir = Path("outputs/prediction_visualizations")
output_dir.mkdir(parents=True, exist_ok=True)

mri_img = nib.load(mri_path)
mask_img = nib.load(mask_path)
mri = mri_img.get_fdata(dtype=np.float32)
mask = mask_img.get_fdata().astype(np.uint8)

if mri.shape != mask.shape:
    raise ValueError("MRI and prediction dimensions differ.")
if not np.allclose(mri_img.affine, mask_img.affine, atol=1e-5):
    raise ValueError("MRI and prediction affine matrices differ.")

counts = np.count_nonzero(mask, axis=(0, 1))
slice_index = int(np.argmax(counts))
image = mri[:, :, slice_index]
low, high = np.percentile(image, [1, 99])
image = np.clip((image - low) / max(high - low, 1e-8), 0, 1)

colors = ListedColormap(["yellow", "lime", "red"])
norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], colors.N)

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
axes[0].imshow(image.T, cmap="gray", origin="lower")
axes[0].set_title("Original FLAIR MRI")
axes[0].axis("off")

axes[1].imshow(image.T, cmap="gray", origin="lower")
overlay = np.ma.masked_where(mask[:, :, slice_index].T == 0, mask[:, :, slice_index].T)
axes[1].imshow(overlay, cmap=colors, norm=norm, alpha=0.6, origin="lower", interpolation="nearest")
axes[1].set_title("U-Net Predicted Tumour Regions")
axes[1].axis("off")
legend = [Patch(color="yellow", label="Necrosis"), Patch(color="lime", label="Edema"), Patch(color="red", label="Enhancing tumour")]
axes[1].legend(handles=legend, loc="lower right", fontsize=8)

fig.suptitle("U-Net 3D Prediction — Slice " + str(slice_index))
fig.tight_layout()
output_path = output_dir / "unet_prediction_overlay.png"
fig.savefig(output_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print("Visualization saved:", output_path)
print("Selected slice:", slice_index)
print("MRI shape:", mri.shape)
print("Prediction shape:", mask.shape)
print("Tumour voxels on selected slice:", int(counts[slice_index]))
print("Visualization completed successfully.")
