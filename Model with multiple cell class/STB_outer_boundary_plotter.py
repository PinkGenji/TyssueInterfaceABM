
import matplotlib.pyplot as plt
from tyssue import Sheet, config
from tyssue.draw import sheet_view
from tyssue.io import hdf5
from matplotlib.collections import LineCollection
import re

def extract_time(filename):
    match = re.search(r'simulation_(\d+\.\d+)\.hdf5', filename)
    if match:
        return float(match.group(1))
    raise ValueError(f"Cannot extract simulation time from {filename}")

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

# ---- HDF5 filenames ----
timepoints = {
    'uniform': [
        'simulation_0.000.hdf5',
        'simulation_9.600.hdf5',
        'simulation_19.200.hdf5',
        'simulation_28.800.hdf5',
        'simulation_38.400.hdf5',
        'simulation_47.990.hdf5'
    ],

    '80percent': [
        'simulation_0.000.hdf5',
        'simulation_9.600.hdf5',
        'simulation_19.210.hdf5',
        'simulation_28.810.hdf5',
        'simulation_38.410.hdf5',
        'simulation_47.910.hdf5'
    ],

    '50percent': [
        'simulation_0.000.hdf5',
        'simulation_9.600.hdf5',
        'simulation_19.210.hdf5',
        'simulation_28.810.hdf5',
        'simulation_38.410.hdf5',
        'simulation_47.910.hdf5'
    ]
}

# Extract time from the uniform filenames
timepoints = {
    extract_time(filename): [
        timepoints['uniform'][i],
        timepoints['80percent'][i],
        timepoints['50percent'][i]
    ]
    for i, filename in enumerate(timepoints['uniform'])
}

# ---- Generate one plot for each timepoint ----
for timepoint, filenames in timepoints.items():

    # ---- Uniform alpha ----
    dsets = hdf5.load_datasets(
        'uniform_hdf5/' + filenames[0]
    )
    uniform_sheet = Sheet('reloaded', dsets)
    fig, ax = plt.subplots(figsize=(10, 6))

    STB_ids = range(14, 28)
    stb_edges = uniform_sheet.edge_df[
        (uniform_sheet.edge_df['face'].isin(STB_ids)) &
        (uniform_sheet.edge_df['opposite'] == -1)
    ]

    segments = [
        [(row.sx, row.sy), (row.tx, row.ty)]
        for row in stb_edges.itertuples()
    ]

    lc = LineCollection(
        segments,
        colors='tab:blue',
        linewidths=1.5,
        label='Uniform area elasticity'
    )
    ax.add_collection(lc)

    # ---- 80% alpha ----
    dsets2 = hdf5.load_datasets(
        '80p_hdf5/' + filenames[1]
    )
    reduced_sheet = Sheet('reloaded', dsets2)

    STB_ids = range(14, 28)
    stb_edges = reduced_sheet.edge_df[
        (reduced_sheet.edge_df['face'].isin(STB_ids)) &
        (reduced_sheet.edge_df['opposite'] == -1)
    ]

    segments = [
        [(row.sx, row.sy), (row.tx, row.ty)]
        for row in stb_edges.itertuples()
    ]

    lc = LineCollection(
        segments,
        colors='tab:orange',
        linewidths=1.5,
        label='80% area elasticity'
    )
    ax.add_collection(lc)

    # ---- 50% alpha ----
    dsets3 = hdf5.load_datasets(
        '50p_hdf5/' + filenames[2]
    )
    half_sheet = Sheet('reloaded', dsets3)

    STB_ids = range(14, 28)
    stb_edges = half_sheet.edge_df[
        (half_sheet.edge_df['face'].isin(STB_ids)) &
        (half_sheet.edge_df['opposite'] == -1)
    ]

    segments = [
        [(row.sx, row.sy), (row.tx, row.ty)]
        for row in stb_edges.itertuples()
    ]

    lc = LineCollection(
        segments,
        colors='tab:green',
        linewidths=1.5,
        label='50% area elasticity'
    )
    ax.add_collection(lc)
    # ---- Generate the plot ----
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    ax.set_title(f'STB outer surface comparison - {timepoint:g} hours')
    filename = f'STB_boundary_{timepoint:g}h.png'

    # ---- Calculate global axis limits across all timepoints ----
    all_x = []
    all_y = []

    for filenames in timepoints.values():
        for folder, filename in zip(
                ['uniform_hdf5/', '80p_hdf5/', '50p_hdf5/'],
                filenames
        ):
            dsets = hdf5.load_datasets(folder + filename)
            sheet = Sheet('reloaded', dsets)

            all_x.extend(sheet.vert_df['x'].to_numpy())
            all_y.extend(sheet.vert_df['y'].to_numpy())

    x_min = min(all_x)
    x_max = max(all_x)
    y_max = max(all_y)
    y_min = min(all_y)

    # Add 1% padding
    x_pad = (x_max - x_min) * 0.01
    y_pad = y_max * 0.01

    global_xlim = (x_min - x_pad, x_max + x_pad)
    global_ylim = (0, y_max + y_pad)

    # Add 1% padding
    x_pad = (x_max - x_min) * 0.01
    y_pad = (y_max - y_min) * 0.01
    # ---- Apply identical axis limits to every plot ----
    ax.set_xlim(global_xlim)
    ax.set_ylim(global_ylim)
    ax.set_aspect('equal', adjustable='box')

    if timepoint == 'Final':
        ax.set_title('STB outer surface comparison - Final')
        filename = 'STB_boundary_Final.png'
    else:
        ax.set_title(f'STB outer surface comparison - {timepoint} hours')
        filename = f'STB_boundary_{timepoint}h.png'

    # ---- Generate legend relative to the figure ----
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

    plt.show()

    print(f'Generated boundary comparison for {timepoint} hours')# ---- Generate individual still configuration plots ----
# ---- Generate all individual still configuration plots ----

for timepoint, filenames in timepoints.items():

    sheets_to_plot = [
        ('uniform_hdf5/', filenames[0], 'Uniform'),
        ('80p_hdf5/', filenames[1], '80percent'),
        ('50p_hdf5/', filenames[2], '50percent')
    ]

    for folder, current_file, label in sheets_to_plot:

        # Load the corresponding HDF5 file
        dsets = hdf5.load_datasets(folder + current_file)
        current_sheet = Sheet('reloaded', dsets)

        # Extract actual simulation time from filename
        sheet_time = extract_time(current_file)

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
            f'{label} area elasticity - {sheet_time:g} hours'
        )
        ax.set_axis_off()

        plt.tight_layout()

        output_name = f'{label}_{sheet_time:g}h.png'

        plt.savefig(
            output_name,
            dpi=300,
            bbox_inches='tight'
        )

        plt.show()
        plt.close(fig)

        print(f'Generated still configuration: {output_name}')

print('This is the end of the script.')
