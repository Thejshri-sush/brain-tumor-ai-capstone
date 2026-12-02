import json
from pathlib import Path
import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from skimage.measure import marching_cubes, mesh_surface_area

MASK = Path("data/processed/masks/UPENN-GBM-00002_11_mask.nii.gz")
OUTPUT = Path("outputs/tumor_boundary_analysis")
REGIONS = {1: "necrosis", 2: "edema", 4: "enhancing_tumour", "total": "total_tumour"}

def main():
    if not MASK.exists():
        raise FileNotFoundError(MASK)
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists; refusing to overwrite")
    image = nib.load(str(MASK))
    data = np.asarray(image.dataobj)
    spacing = np.asarray(image.header.get_zooms()[:3], dtype=float)
    results = {}
    OUTPUT.mkdir(parents=True)

    for label, name in REGIONS.items():
        binary = (data > 0) if label == "total" else (data == label)
        count = int(binary.sum())
        if count == 0:
            print(f"Skipping empty region: {name}")
            continue

        padded = np.pad(binary.astype(np.uint8), 1)
        vertices, faces, normals, values = marching_cubes(padded, level=0.5)
        vertices_mm_scaled = (vertices - 1) * spacing
        area = float(mesh_surface_area(vertices_mm_scaled, faces))
        vertices_voxel = vertices - 1
        vertices_world = apply_affine(image.affine, vertices_voxel)

        np.savez_compressed(
            OUTPUT / f"{name}_surface.npz",
            vertices_mm=vertices_world,
            faces=faces,
            normals=normals
        )
        results[name] = {
            "voxel_count": count,
            "volume_mm3": float(count * np.prod(spacing)),
            "surface_area_mm2": area,
            "mesh_vertices": int(len(vertices)),
            "mesh_faces": int(len(faces))
        }
        print(f"\n{name}")
        print("Voxels:", count)
        print("Surface area (mm2):", round(area, 2))
        print("Mesh vertices:", len(vertices))
        print("Mesh faces:", len(faces))

    (OUTPUT / "boundary_summary.json").write_text(json.dumps({
        "source_mask": str(MASK),
        "voxel_spacing_mm": spacing.tolist(),
        "regions": results
    }, indent=2))
    print("\nBoundary extraction completed.")
    print("Results saved in:", OUTPUT)

if __name__ == "__main__":
    main()
