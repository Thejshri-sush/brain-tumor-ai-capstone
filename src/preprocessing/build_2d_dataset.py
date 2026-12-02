from pathlib import Path
import csv
import numpy as np
import nibabel as nib

PROJECT = Path(__file__).resolve().parents[2]
SOURCE_DIR = PROJECT / "outputs" / "reconstructed"
OUTPUT_DIR = PROJECT / "data" / "processed_v2"

SUBJECTS = [
    f"UPENN-GBM-{i:05d}"
    for i in range(2, 11)
]

TRAIN_SUBJECTS = SUBJECTS[:7]
VALIDATION_SUBJECTS = SUBJECTS[7:8]
TEST_SUBJECTS = SUBJECTS[8:9]


def normalize_mri(volume):
    volume = volume.astype(np.float32)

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


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. "
            "Refusing to overwrite existing data."
        )

    image_dir = OUTPUT_DIR / "images" / "2d"
    mask_dir = OUTPUT_DIR / "masks" / "2d"
    split_dir = OUTPUT_DIR / "splits"

    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)

    manifest = []
    total_slices = 0

    print("===== BUILDING 2D DATASET =====")

    for subject in SUBJECTS:
        image_path = (
            SOURCE_DIR /
            f"{subject}_FLAIR_dicom_reconstructed.nii.gz"
        )
        mask_path = (
            SOURCE_DIR /
            f"{subject}_FLAIR_segmentation_labels.nii.gz"
        )

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)

        image_obj = nib.load(str(image_path))
        mask_obj = nib.load(str(mask_path))

        if image_obj.shape != mask_obj.shape:
            raise ValueError(f"{subject}: shape mismatch.")

        if not np.allclose(
            image_obj.affine,
            mask_obj.affine,
            atol=1e-5
        ):
            raise ValueError(f"{subject}: affine mismatch.")

        image = image_obj.get_fdata(dtype=np.float32)
        mask = np.asarray(mask_obj.dataobj)

        if not np.isfinite(image).all():
            raise ValueError(f"{subject}: MRI has non-finite values.")

        if not np.isfinite(mask).all():
            raise ValueError(f"{subject}: mask has non-finite values.")

        labels = set(np.unique(mask).astype(int).tolist())

        if not labels.issubset({0, 1, 2, 3}):
            raise ValueError(
                f"{subject}: unexpected labels {sorted(labels)}"
            )

        normalized = normalize_mri(image)

        tumour_slices = 0

        for slice_index in range(image.shape[2]):
            image_slice = normalized[:, :, slice_index]
            mask_slice = mask[:, :, slice_index].astype(np.uint8)

            stem = f"{subject}_slice_{slice_index:03d}"

            image_output = image_dir / f"{stem}.npy"
            mask_output = mask_dir / f"{stem}.npy"

            np.save(image_output, image_slice.astype(np.float32))
            np.save(mask_output, mask_slice)

            if np.any(mask_slice > 0):
                tumour_slices += 1

            manifest.append({
                "filename": stem,
                "subject": subject,
                "slice_index": slice_index,
                "has_tumour": int(np.any(mask_slice > 0)),
            })

            total_slices += 1

        print(
            f"{subject}: {image.shape[2]} slices saved; "
            f"{tumour_slices} tumour-containing slices."
        )

    split_groups = {
        "train.txt": TRAIN_SUBJECTS,
        "validation.txt": VALIDATION_SUBJECTS,
        "test.txt": TEST_SUBJECTS,
    }

    for filename, subjects in split_groups.items():
        names = [
            row["filename"]
            for row in manifest
            if row["subject"] in subjects
        ]

        (split_dir / filename).write_text(
            "\n".join(names) + "\n"
        )

    manifest_path = OUTPUT_DIR / "manifest.csv"

    with manifest_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "subject",
                "slice_index",
                "has_tumour",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest)

    print("\n===== DATASET CREATED =====")
    print("Total subjects:", len(SUBJECTS))
    print("Total slices:", total_slices)
    print("Image files:", len(list(image_dir.glob("*.npy"))))
    print("Mask files:", len(list(mask_dir.glob("*.npy"))))
    print("Output:", OUTPUT_DIR)

    for filename, subjects in split_groups.items():
        print(
            f"{filename}: {len(subjects)} subjects, "
            f"{sum(row['subject'] in subjects for row in manifest)} slices"
        )

    print("\nOriginal data and outputs were not modified.")


if __name__ == "__main__":
    main()
