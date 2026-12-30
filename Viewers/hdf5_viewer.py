
from pathlib import Path
import time

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message="DataFrameGroupBy.apply operated on the grouping columns"
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import imageio.v2 as imageio

from tyssue import Sheet, config
from tyssue.io import hdf5
from tyssue.draw import sheet_view


def update_draw_specs(sheet, draw_specs):
    """
    Update drawing specifications for faces and edges based on:
    - cell_class:
        boundary_fixed = dark purple
        STB = mid purple
        others = light background
    - is_active:
        inactive edges = thick
        active edges = thin
    """

    # ------------------------------------------
    # FACE COLORS
    # ------------------------------------------

    face_color_map = {
        "boundary_fixed": 0.1,
        "STB": 0.5,
    }

    sheet.face_df["color"] = (
        sheet.face_df["cell_class"]
        .map(face_color_map)
        .fillna(0.9)
    )

    draw_specs["face"]["visible"] = True
    draw_specs["face"]["color"] = sheet.face_df["color"]
    draw_specs["face"]["alpha"] = 0.2

    # ------------------------------------------
    # EDGE WIDTHS
    # ------------------------------------------

    edge_width_map = {
        0: 2,
        1: 0.5,
    }

    sheet.edge_df["width"] = (
        sheet.edge_df["is_active"]
        .map(edge_width_map)
    )

    draw_specs["edge"]["visible"] = True
    draw_specs["edge"]["width"] = sheet.edge_df["width"]

    return draw_specs

# --------------------------------------------------
# 1. Settings
# --------------------------------------------------

CT_classes = ["G1", "S", "M", "G2"]

STB_Classes = ["STB", "E"]

FPS = 15
FRAME_DPI = 150

folder = input("Folder path: ").strip().strip('"').strip("'")
folder = Path(folder)

if not folder.is_dir():
    raise NotADirectoryError(f"Folder does not exist: {folder}")


# Output folders
frame_folder = folder / "simulation_frames"
frame_folder.mkdir(parents=True, exist_ok=True)

plot_folder = folder / "population_plots"
plot_folder.mkdir(parents=True, exist_ok=True)

video_path = folder / f"{folder.name}_simulation.mp4"


# --------------------------------------------------
# 2. Load HDF5 snapshot
# --------------------------------------------------

def load_sheet(path):
    """Load a Tyssue Sheet from an HDF5 file."""

    dsets = hdf5.load_datasets(str(path))
    sheet = Sheet("reloaded", dsets)

    return sheet


# --------------------------------------------------
# 3. Extract population statistics
# --------------------------------------------------

def cell_population_record(sheet):

    faces = sheet.face_df

    required_columns = ["cell_class", "area"]

    missing = [
        col for col in required_columns
        if col not in faces.columns
    ]

    if missing:
        raise KeyError(
            f"Missing columns in face_df: {missing}"
        )

    classes = faces["cell_class"].to_numpy()
    areas = faces["area"].to_numpy()

    ct_mask = np.isin(classes, CT_classes)
    f_mask = classes == "F"
    stb_mask = classes == "STB"
    E_mask = classes == "E"

    CT_count = np.count_nonzero(ct_mask)
    F_count = np.count_nonzero(f_mask)
    E_count = np.count_nonzero(E_mask)
    STB_area = areas[stb_mask].sum()
    CT_area = areas[ct_mask].sum()

    return CT_count, F_count, E_count, STB_area, CT_area


# --------------------------------------------------
# 4. Find and sort HDF5 files
# --------------------------------------------------

def get_simulation_time(path):
    """Extract simulation time from simulation_*.hdf5."""

    return float(path.stem.split("_", 1)[1])


files = sorted(
    folder.glob("simulation_*.hdf5"),
    key=get_simulation_time
)

print(f"\nFound {len(files)} HDF5 files.")

if not files:
    raise FileNotFoundError(
        f"No simulation_*.hdf5 files found in {folder}"
    )


# --------------------------------------------------
# 5. Initialize drawing specifications
# --------------------------------------------------

draw_specs = config.draw.sheet_spec()
base_draw_specs = config.draw.sheet_spec()

# --------------------------------------------------
# 6. Process snapshots and generate PNG frames
# --------------------------------------------------

t_start = time.perf_counter()

records = []
frame_files = []

for i, p in enumerate(files):

    t = get_simulation_time(p)

    sheet = None

    try:
        # Load snapshot
        sheet = load_sheet(p)

        # Population statistics
        population = cell_population_record(sheet)

        records.append((t, *population))


        # ------------------------------------------
        # Generate snapshot visualization
        # ------------------------------------------

        # Create fresh drawing specifications
        draw_specs = config.draw.sheet_spec()

        # Apply visualization rules to current snapshot
        draw_specs = update_draw_specs(sheet, draw_specs)

        # Draw the sheet
        fig, ax = sheet_view(
            sheet,
            ["x", "y"],
            **draw_specs
        )

        ax.set_title(f"Time = {t:.4f} hours")
        ax.set_axis_off()

        # Fixed image dimensions: 1280 x 720 pixels
        fig.set_size_inches(12.8, 7.2)
        fig.tight_layout()

        frame_path = frame_folder / f"frame_{i:05d}.png"

        fig.savefig(
            frame_path,
            dpi=100
        )

        plt.close(fig)

        frame_files.append(frame_path)

    except Exception as e:

        raise RuntimeError(
            f"Error processing {p.name}: {e}"
        ) from e

    finally:
        if sheet is not None:
            del sheet

    if (i + 1) % 100 == 0 or i + 1 == len(files):

        print(
            f"Processed {i + 1}/{len(files)}",
            flush=True
        )


elapsed = time.perf_counter() - t_start

print(f"\nProcessing took {elapsed:.1f} seconds.")
print(
    f"Average: {elapsed / len(files) * 1000:.1f} ms per snapshot"
)


# --------------------------------------------------
# 7. Save population records
# --------------------------------------------------

df = pd.DataFrame(
    records,
    columns=[
        "time_hours",
        "CT_number",
        "F_number",
        "STB_area",
        "E_number",
        "CT_area"
    ]
)

output_csv = folder / "population_record.csv"

df.to_csv(output_csv, index=False)

print(f"\nCSV saved to: {output_csv}")


# --------------------------------------------------
# 8. Generate population plots
# --------------------------------------------------

variables = {
    "CT_number": "CT Number",
    "F_number": "F Number",
    "STB_area": "Total STB Area",
    "E_number": "E number",
    "CT_area": "Total CT Area"
}

for column, ylabel in variables.items():

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        df["time_hours"],
        df[column],
        linewidth=1.5
    )

    ax.set_xlabel("Time (hours)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} Over Time")

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        plot_folder / f"{column}.png",
        dpi=300
    )

    plt.close(fig)

print(f"\nPopulation plots saved to: {plot_folder}")


# --------------------------------------------------
# 9. Generate MP4 video
# --------------------------------------------------

print("\nGenerating video...")

with imageio.get_writer(
    str(video_path),
    fps=FPS,
    format="ffmpeg"
) as writer:

    for i, frame_path in enumerate(frame_files):

        image = imageio.imread(frame_path)

        writer.append_data(image)

        if (i + 1) % 100 == 0 or i + 1 == len(frame_files):

            print(
                f"Video: {i + 1}/{len(frame_files)} frames",
                flush=True
            )


print(f"\nVideo saved to: {video_path}")
print(f"PNG frames saved to: {frame_folder}")

print("\nThis is the end of the script.")
