from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from nibabel.affines import apply_affine
from skimage.measure import marching_cubes

REGIONS = {
    1: ("necrosis", [255, 190, 70, 255]),
    2: ("edema", [70, 220, 150, 255]),
    3: ("enhancing_tumour", [245, 90, 100, 255]),
    "total": ("total_tumour", [100, 170, 245, 255]),
}


def analyze_prediction(prediction_path, glb_path):
    prediction_path = Path(prediction_path)
    glb_path = Path(glb_path)

    if not prediction_path.is_file():
        raise FileNotFoundError("Prediction NIfTI file not found.")

    image = nib.load(str(prediction_path))
    data = np.asarray(image.dataobj, dtype=np.uint8)
    affine = np.asarray(image.affine, dtype=np.float64)

    if data.ndim != 3:
        raise ValueError("Expected a 3D prediction volume.")

    if not np.all(np.isfinite(affine)):
        raise ValueError("Prediction affine contains invalid values.")

    voxel_volume = abs(float(np.linalg.det(affine[:3, :3])))
    if voxel_volume < 1e-8:
        raise ValueError("Prediction affine is not invertible.")

    scene = trimesh.Scene()
    results = {}

    for label, (name, color) in REGIONS.items():
        binary = data > 0 if label == "total" else data == label
        count = int(binary.sum())

        result = {
            "voxel_count": count,
            "volume_mm3": count * voxel_volume,
            "volume_cm3": count * voxel_volume / 1000.0,
            "surface_area_mm2": 0.0,
            "centroid_world_mm": None,
            "bounding_box_dimensions_mm": None,
            "mesh_vertices": 0,
            "mesh_faces": 0,
        }

        if count:
            coordinates = np.argwhere(binary)
            centroid = apply_affine(affine, coordinates.mean(axis=0))
            padded = np.pad(binary.astype(np.uint8), 1)

            vertices, faces, _, _ = marching_cubes(
                padded, level=0.5
            )
            vertices_voxel = vertices - 1
            vertices_world = apply_affine(affine, vertices_voxel)

            mesh = trimesh.Trimesh(
                vertices=vertices_world,
                faces=faces,
                process=False,
            )
            mesh.visual.face_colors = np.tile(
                np.asarray(color, dtype=np.uint8),
                (len(faces), 1),
            )

            result.update({
                "surface_area_mm2": float(mesh.area),
                "centroid_world_mm": centroid.tolist(),
                "bounding_box_dimensions_mm": (
                    vertices_world.max(axis=0) -
                    vertices_world.min(axis=0)
                ).tolist(),
                "mesh_vertices": int(len(vertices)),
                "mesh_faces": int(len(faces)),
            })

            scene.add_geometry(mesh, geom_name=name, node_name=name)

        results[name] = result

    if not scene.geometry:
        raise ValueError("No tumour regions were predicted.")

    glb_path.parent.mkdir(parents=True, exist_ok=True)
    glb_path.write_bytes(scene.export(file_type="glb"))

    return {
        "status": "success",
        "source_prediction": str(prediction_path),
        "volume_shape": list(data.shape),
        "voxel_spacing_mm": [
            float(x) for x in image.header.get_zooms()[:3]
        ],
        "regions": results,
        "model_file": str(glb_path),
    }
