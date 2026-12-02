from pathlib import Path
import numpy as np
import pyvista as pv

SOURCE = Path("outputs/tumor_boundary_analysis")
OUTPUT = Path("outputs/tumor_3d_visualizations")
REGIONS = [
    ("necrosis", "Necrosis", "red"),
    ("edema", "Edema", "lightblue"),
    ("enhancing_tumour", "Enhancing Tumour", "gold"),
    ("total_tumour", "Total Tumour", "mediumseagreen"),
]

def load_mesh(name):
    path = SOURCE / f"{name}_surface.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    data = np.load(path)
    vertices = data["vertices_mm"]
    faces = data["faces"]
    face_data = np.column_stack((np.full(len(faces), 3), faces)).ravel()
    return pv.PolyData(vertices, face_data)

def main():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists; refusing to overwrite")
    OUTPUT.mkdir(parents=True)

    meshes = {}
    for key, title, color in REGIONS:
        mesh = load_mesh(key)
        meshes[key] = mesh
        mesh.save(str(OUTPUT / f"{key}.ply"))
        print(f"Loaded {title}: {mesh.n_points} vertices, {mesh.n_cells} faces")

    plotter = pv.Plotter(shape=(2, 2), window_size=(1400, 1100))
    plotter.set_background("white")

    for index, (key, title, color) in enumerate(REGIONS):
        row, col = divmod(index, 2)
        plotter.subplot(row, col)
        plotter.add_mesh(meshes[key], color=color, smooth_shading=True)
        plotter.add_text(title, font_size=14, color="black")
        plotter.add_axes()
        plotter.view_isometric()

    plotter.link_views()
    screenshot = OUTPUT / "tumor_3d_four_views.png"
    plotter.show(screenshot=str(screenshot), auto_close=True)

    print("\n3D visualization completed.")
    print("Screenshot:", screenshot)
    print("3D mesh files:", OUTPUT)

if __name__ == "__main__":
    main()
