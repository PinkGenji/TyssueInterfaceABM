
import re
import tkinter as tk
from tkinter import filedialog
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from tyssue import Sheet, config
from tyssue.draw import sheet_view
from tyssue.io import hdf5


# ============================================================
# 1. SELECT SIMULATION FOLDERS THROUGH CONSOLE
# ============================================================

from pathlib import Path

def select_folder(label):

    while True:

        folder = input(
            f"\nPaste the folder path for {label}: "
        ).strip().strip('"').strip("'")

        folder = Path(folder)

        if folder.is_dir():
            return folder

        print("Invalid folder path. Please try again.")


folders = {
    'uniform': select_folder('UNIFORM area elasticity'),
    '80percent': select_folder('80% area elasticity'),
    '50percent': select_folder('50% area elasticity')
}

print("\nSelected folders:")

for label, folder in folders.items():
    print(f"{label}: {folder}")

# ============================================================
# 2. SCAN FOLDERS AND EXTRACT SIMULATION TIMES
# ============================================================

def extract_time(filename):

    match = re.search(
        r'simulation_(\d+(?:\.\d+)?)\.hdf5$',
        filename
    )

    if match:
        return float(match.group(1))

    raise ValueError(
        f"Cannot extract simulation time from {filename}"
    )


def scan_folder(folder):

    files = []

    for filepath in folder.iterdir():

        if not filepath.is_file():
            continue

        try:
            simulation_time = extract_time(filepath.name)
            files.append((simulation_time, filepath))

        except ValueError:
            continue

    files.sort(key=lambda item: item[0])

    if not files:
        raise FileNotFoundError(
            f"No simulation_*.hdf5 files found in {folder}"
        )

    return files


simulation_files = {
    label: scan_folder(folder)
    for label, folder in folders.items()
}

print("\nDiscovered simulation files:")

for label, files in simulation_files.items():

    print(f"\n{label}: {len(files)} files")

    for simulation_time, filepath in files:
        print(f"  {simulation_time:g} hours: {filepath.name}")


# ============================================================
# 3. MATCH SIMULATION SNAPSHOTS BY CHRONOLOGICAL ORDER
# ============================================================

file_counts = [
    len(files)
    for files in simulation_files.values()
]

if len(set(file_counts)) != 1:

    raise ValueError(
        "The three folders contain different numbers of "
        "simulation files. Please check the folders."
    )


timepoints = {}

for i in range(file_counts[0]):

    uniform_time, uniform_file = simulation_files['uniform'][i]
    time_80, file_80 = simulation_files['80percent'][i]
    time_50, file_50 = simulation_files['50percent'][i]

    timepoints[uniform_time] = {
        'uniform': (uniform_time, uniform_file),
        '80percent': (time_80, file_80),
        '50percent': (time_50, file_50)
    }


print("\nSuccessfully matched snapshots.")

for timepoint, files in timepoints.items():

    print(
        f"{timepoint:g} hours: "
        f"{files['uniform'][1].name} | "
        f"{files['80percent'][1].name} | "
        f"{files['50percent'][1].name}"
    )


# ============================================================
# 4. OUTPUT DIRECTORIES
# ============================================================

output_root = Path.cwd() / "STB_plots"

boundary_output = output_root / "Boundary_comparisons"
still_output = output_root / "Still_configurations"

boundary_output.mkdir(parents=True, exist_ok=True)
still_output.mkdir(parents=True, exist_ok=True)

print(f"\nOutput directory: {output_root}")


# ============================================================
# 5. PLOTTING SETTINGS
# ============================================================

STB_ids = range(14, 28)

plot_cases = [
    ('uniform', 'tab:blue', 'Uniform area elasticity', 'Uniform'),
    ('80percent', 'tab:orange', '80% area elasticity', '80percent'),
    ('50percent', 'tab:green', '50% area elasticity', '50percent')
]


# ============================================================
# 6. EXTRACT GLOBAL AXIS LIMITS
# ============================================================

print("\nCalculating global axis limits...")

all_x = []
all_y = []

for timepoint, cases in timepoints.items():

    for label, color, legend_label, output_label in plot_cases:

        filepath = cases[label][1]

        dsets = hdf5.load_datasets(str(filepath))
        sheet = Sheet('reloaded', dsets)

        all_x.extend(sheet.vert_df['x'].to_numpy())
        all_y.extend(sheet.vert_df['y'].to_numpy())


x_min = min(all_x)
x_max = max(all_x)
y_max = max(all_y)

# 1% padding

x_pad = (x_max - x_min) * 0.01
y_pad = y_max * 0.01

global_xlim = (
    x_min - x_pad,
    x_max + x_pad
)

global_ylim = (
    0,
    y_max + y_pad
)

print(f"Global x limits: {global_xlim}")
print(f"Global y limits: {global_ylim}")


# ============================================================
# 7. HELPER FUNCTION: EXTRACT STB OUTER BOUNDARY
# ============================================================

def extract_stb_boundary(sheet):

    stb_edges = sheet.edge_df[
        (sheet.edge_df['face'].isin(STB_ids)) &
        (sheet.edge_df['opposite'] == -1)
    ]

    segments = [
        [(row.sx, row.sy), (row.tx, row.ty)]
        for row in stb_edges.itertuples()
    ]

    return segments


# ============================================================
# 8. GENERATE STB BOUNDARY COMPARISON PLOTS
# ============================================================

print("\nGenerating STB boundary comparisons...")

for timepoint, cases in timepoints.items():

    fig, ax = plt.subplots(figsize=(10, 6))

    for label, color, legend_label, output_label in plot_cases:

        filepath = cases[label][1]

        dsets = hdf5.load_datasets(str(filepath))
        sheet = Sheet('reloaded', dsets)

        segments = extract_stb_boundary(sheet)

        lc = LineCollection(
            segments,
            colors=color,
            linewidths=1.5,
            label=legend_label
        )

        ax.add_collection(lc)

    # Axis settings

    ax.set_xlabel('x')
    ax.set_ylabel('y')

    ax.set_title(
        f'STB outer surface comparison - {timepoint:g} hours'
    )

    ax.set_xlim(global_xlim)
    ax.set_ylim(global_ylim)

    ax.set_aspect('equal', adjustable='box')

    # Legend

    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        frameon=False
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    # Save and display

    output_name = (
        boundary_output /
        f'STB_boundary_{timepoint:g}h.png'
    )

    plt.savefig(
        output_name,
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()
    plt.close(fig)

    print(f"Generated: {output_name.name}")


# ============================================================
# 9. HELPER FUNCTION: UPDATE DRAWING SPECIFICATIONS
# ============================================================

def update_draw_specs(sheet, draw_specs):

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


# ============================================================
# 10. GENERATE INDIVIDUAL STILL CONFIGURATIONS
# ============================================================

print("\nGenerating individual still configurations...")

for timepoint, cases in timepoints.items():

    for label, color, legend_label, output_label in plot_cases:

        filepath = cases[label][1]

        # Load HDF5

        dsets = hdf5.load_datasets(str(filepath))
        current_sheet = Sheet('reloaded', dsets)

        # Extract actual time from this specific filename

        sheet_time = extract_time(filepath.name)

        # Create fresh drawing specifications

        draw_specs = update_draw_specs(
            current_sheet,
            config.draw.sheet_spec()
        )

        # Generate still configuration

        fig, ax = sheet_view(
            current_sheet,
            ["x", "y"],
            **draw_specs
        )

        ax.set_aspect('equal', adjustable='box')

        ax.set_title(
            f'{output_label} area elasticity - '
            f'{sheet_time:g} hours'
        )

        ax.set_axis_off()

        plt.tight_layout()

        output_name = (
            still_output /
            f'{output_label}_{sheet_time:g}h.png'
        )

        plt.savefig(
            output_name,
            dpi=300,
            bbox_inches='tight'
        )

        plt.show()
        plt.close(fig)

        print(f"Generated: {output_name.name}")


# ============================================================
# 11. FINISHED
# ============================================================

print("\nAll plots have been generated successfully.")
print(f"Saved in: {output_root}")
