import csv
import json
from pathlib import Path

root = Path("outputs/tumor_boundary_analysis")
out = Path("outputs/tumor_quantitative_report")
if out.exists():
    raise FileExistsError(f"{out} already exists; refusing to overwrite")

boundary = json.loads((root / "boundary_summary.json").read_text())["regions"]
shape = json.loads((root / "shape_summary.json").read_text())["regions"]

rows = []
for name, b in boundary.items():
    s = shape[name]
    rows.append({
        "region": name,
        "voxel_count": b["voxel_count"],
        "volume_mm3": b["volume_mm3"],
        "volume_cm3": b["volume_mm3"] / 1000,
        "surface_area_mm2": b["surface_area_mm2"],
        "bounding_box_dimensions_mm": " x ".join(f"{v:.2f}" for v in s["bounding_box_dimensions_mm"]),
        "centroid_world_mm": ", ".join(f"{v:.2f}" for v in s["centroid_world_mm"]),
        "surface_to_volume_ratio_per_mm": s["surface_area_to_volume_ratio_per_mm"],
        "sphericity": s["sphericity"],
    })

out.mkdir(parents=True)
csv_path = out / "tumor_quantitative_report.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

lines = [
    "# 3D Tumour Quantitative Analysis Report",
    "",
    "Source: UPENN-GBM-00002_11 ground-truth NIfTI mask",
    "Voxel spacing: 1 x 1 x 1 mm",
    "",
    "These measurements describe the ground-truth mask, not U-Net predictions.",
    "",
    "| Region | Voxels | Volume (cm3) | Surface area (mm2) | Sphericity |",
    "|---|---:|---:|---:|---:|",
]
for r in rows:
    lines.append(f"| {r['region']} | {r['voxel_count']} | {r['volume_cm3']:.3f} | {r['surface_area_mm2']:.2f} | {r['sphericity']:.4f} |")
lines += ["", "## Additional measurements", ""]
for r in rows:
    lines += [
        f"### {r['region']}",
        f"- Bounding-box dimensions (mm): {r['bounding_box_dimensions_mm']}",
        f"- Centroid (world mm): {r['centroid_world_mm']}",
        f"- Surface-to-volume ratio (1/mm): {r['surface_to_volume_ratio_per_mm']:.5f}",
        "",
    ]
(out / "tumor_quantitative_report.md").write_text("\n".join(lines))
print("SUCCESS: quantitative reports created")
print("Markdown:", out / "tumor_quantitative_report.md")
print("CSV:", csv_path)