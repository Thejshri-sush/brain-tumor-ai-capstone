from pathlib import Path
import numpy as np
import pyvista as pv

SOURCE = Path("outputs/tumor_boundary_analysis")
OUTPUT = Path("outputs/tumor_3d_visualizations_framed")
REGIONS = [
    ("necrosis", "Necrosis", "red"),
    ("edema", "Edema", "lightblue"),
    ("enhancing_tumour", "Enhancing Tumour", "gold"),
    ("total_tumour", "Total Tumour", "mediumseagreen"),
]

def load_mesh(name):
    data = np.load(SOURCE / f"{name}_surface.npz")
    faces = np.column_stack((np.full(len(data["faces"]), 3), data["faces"])).ravel()
    return pv.PolyData(data["vertices_mm"], faces)

def main():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists; refusing to overwrite")
    OUTPUT.mkdir(parents=True)
    plotter = pv.Plotter(shape=(2, 2), window_size=(1600, 1200))
    plotter.set_background("white")

    for i, (key, title, color) in enumerate(REGIONS):
        mesh = load_mesh(key)
        mesh.save(str(OUTPUT / f"{key}.ply"))
        plotter.subplot(i // 2, i % 2)
        plotter.add_mesh(mesh, color=color, smooth_shading=True)
        plotter.add_text(title, font_size=16, color="black")
        plotter.add_axes()
        plotter.view_isometric()
        plotter.reset_camera()
        plotter.camera.zoom(0.75)

    plotter.show(
        screenshot=str(OUTPUT / "tumor_3d_four_views_framed.png"),
        auto_close=True
    )
    print("Improved 3D visualization completed.")
    print("Saved to:", OUTPUT)

if __name__ == "__main__":
    main()
