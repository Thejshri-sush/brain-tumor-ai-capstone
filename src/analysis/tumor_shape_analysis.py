import json
from pathlib import Path
import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine

MASK = Path("data/processed/masks/UPENN-GBM-00002_11_mask.nii.gz")
SUMMARY = Path("outputs/tumor_boundary_analysis/boundary_summary.json")
OUTPUT = Path("outputs/tumor_boundary_analysis/shape_summary.json")
REGIONS = {1: "necrosis", 2: "edema", 4: "enhancing_tumour", "total": "total_tumour"}

def main():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists; refusing to overwrite")
    image = nib.load(str(MASK))
    data = np.asarray(image.dataobj)
    spacing = np.asarray(image.header.get_zooms()[:3], dtype=float)
    boundary = json.loads(SUMMARY.read_text())["regions"]
    results = {}

    for label, name in REGIONS.items():
        mask = data > 0 if label == "total" else data == label
        coords = np.argwhere(mask)
        if len(coords) == 0:
            continue

        centroid_voxel = coords.mean(axis=0)
        centroid_world = apply_affine(image.affine, centroid_voxel)
        dimensions = (coords.max(axis=0) - coords.min(axis=0) + 1) * spacing
        volume = float(len(coords) * np.prod(spacing))
        area = float(boundary[name]["surface_area_mm2"])
        ratio = area / volume
        sphericity = float(np.pi ** (1/3) * (6 * volume) ** (2/3) / area)

        results[name] = {
            "centroid_world_mm": centroid_world.tolist(),
            "bounding_box_dimensions_mm": dimensions.tolist(),
            "surface_area_to_volume_ratio_per_mm": float(ratio),
            "sphericity": sphericity
        }
        print(f"\n{name}")
        print("Centroid (world mm):", np.round(centroid_world, 2).tolist())
        print("Bounding-box dimensions (mm):", dimensions.tolist())
        print("Surface-to-volume ratio (1/mm):", round(ratio, 5))
        print("Sphericity:", round(sphericity, 4))

    OUTPUT.write_text(json.dumps({
        "source_mask": str(MASK),
        "regions": results
    }, indent=2))
    print("\nShape analysis completed.")
    print("Results saved in:", OUTPUT)

if __name__ == "__main__":
    main()
