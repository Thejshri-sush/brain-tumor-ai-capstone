from pathlib import Path

import nibabel as nib
import numpy as np


def normalize_mri(volume):
    volume = np.asarray(volume, dtype=np.float32)
    valid = np.isfinite(volume) & (volume != 0)

    if not np.any(valid):
        raise ValueError("MRI contains no valid nonzero voxels.")

    values = volume[valid]
    mean = float(values.mean())
    std = float(values.std())

    if not np.isfinite(std) or std < 1e-8:
        raise ValueError("MRI intensity variation is too small.")

    normalized = np.zeros_like(volume, dtype=np.float32)
    normalized[valid] = (values - mean) / std
    return normalized


def prepare_nifti_volume(input_path):
    path = Path(input_path)

    if not path.is_file():
        raise FileNotFoundError(f"MRI file not found: {path}")

    image = nib.load(str(path))

    if len(image.shape) != 3:
        raise ValueError("Expected a 3D MRI volume.")

    affine = np.asarray(image.affine, dtype=np.float64)

    if not np.all(np.isfinite(affine)):
        raise ValueError("MRI affine contains invalid values.")

    if abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError("MRI affine is not invertible.")

    raw_volume = image.get_fdata(dtype=np.float32)
    normalized = normalize_mri(raw_volume)
    spacing = tuple(float(x) for x in image.header.get_zooms()[:3])

    return normalized, affine, spacing


def get_slice(volume, index, axis=2):
    if volume.ndim != 3:
        raise ValueError("Expected a 3D volume.")

    if axis not in (0, 1, 2):
        raise ValueError("Axis must be 0, 1, or 2.")

    if index < 0 or index >= volume.shape[axis]:
        raise IndexError("Slice index is outside the volume.")

    return np.take(volume, index, axis=axis)
