"""
This script contains a vertex model that starts with a bilayer structure.
The system has a multi-class system. Three cellular behaviours are modelled: cell proliferation, fusion and extrusion.
This is a baseline model that the only stochasticity is my initial assignment of cell classes.
"""

# Load all required modules.
import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
from tyssue import Sheet
from tyssue.topology.sheet_topology import remove_face, cell_division, fuse_single_cell, auto_dummy_edges, update_prefered_area, update_area_elasticity
from tyssue.topology.base_topology import close_face, drop_face
from tyssue import PlanarGeometry as geom #for simple 2d geometry
from tyssue.dynamics import effectors, model_factory
from tyssue.solvers import QSSolver
# Mute all the version warnings.
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# 2D plotting
from tyssue.draw import sheet_view
from tyssue.draw.plt_draw import plot_forces
from tyssue.topology.sheet_topology import cell_division, boundary_ids
from tyssue.topology.sheet_topology import T3_transition as T3
from tyssue.config.draw import sheet_spec

# import my own functions
from my_headers import *

import os
from tyssue.io import hdf5 # For saving the datasets
import imageio.v2 as imageio
def update_draw_specs(sheet, draw_specs):
    """
    Update drawing specifications for faces and edges based on:
    - cell_class (STB, boundary_fixed, others)
    - is_active (dummy vs real edges)
    """
    # --- FACE COLORS ---
    # boundary_fixed = 0.1 (dark purple)
    # STB            = 0.5 (mid purple)
    # everything else = 0.9 (light background)
    face_color_map = {
        'boundary_fixed': 0.1,
        'STB': 0.5,
    }
    sheet.face_df['color'] = (
        sheet.face_df['cell_class']
        .map(face_color_map)
        .fillna(0.9)
    )
    draw_specs['face']['visible'] = True
    draw_specs['face']['color'] = sheet.face_df['color']
    draw_specs['face']['alpha'] = 0.2
    # --- EDGE WIDTHS ---
    # inactive (0) → thick (2)
    # active   (1) → thin (0.5)
    sheet.edge_df['width'] = sheet.edge_df['is_active'].map({0: 2, 1: 0.5})
    draw_specs['edge']['visible'] = True
    draw_specs['edge']['width'] = sheet.edge_df['width']
    return draw_specs


def stb_ct_interface_length(sheet):
    length = 0.0
    for e in sheet.edge_df.index:
        f1 = sheet.edge_df.loc[e, 'face']
        opp = sheet.edge_df.loc[e, 'opposite']
        if opp == -1:
            continue
        f2 = sheet.edge_df.loc[opp, 'face']

        if (f1 in sheet.face_df.index and f2 in sheet.face_df.index and
            sheet.face_df.loc[f1, 'cell_class'] != sheet.face_df.loc[f2, 'cell_class']):
            length += sheet.edge_df.loc[e, 'length']
    return length


def face_boundary_edges(sheet, face_id):
    """Return all boundary edges belonging to a given face."""
    return sheet.edge_df[
        (sheet.edge_df['face'] == face_id) &
        (sheet.edge_df['opposite'] == -1)
    ].index.tolist()

def cell_population_record(sheet):
    # This is the main function that stores the statistics of the system during evolution.
    CT_count = sheet.face_df["cell_class"].isin(CT_classes).sum()
    F_count = (sheet.face_df["cell_class"] == "F").sum()
    CT_area = sheet.face_df.loc[
        sheet.face_df["cell_class"].isin(CT_classes), "area"
    ].sum()

    return CT_count, F_count, CT_area


# Define the directory name
frames_dir = "fusion_uniform_k_alapha"
# Create directory for frames
if not os.path.exists(frames_dir):
    print(f"Directory '{frames_dir}' does not exist. Creating it.")
    os.makedirs(frames_dir)
else:
    print(f"Directory '{frames_dir}' already exists. Using existing folder.")

# Seed the random number generator
rng = np.random.default_rng(70)


# Generate the initial cell sheet for bilayer.
print('\n Now we change the initial geometry to bilayer.')
num_x = 16
num_y = 4

sheet =Sheet.planar_sheet_2d(identifier='bilayer', nx = num_x, ny = num_y, distx = 1, disty = 1)
geom.update_all(sheet)
#Updates the sheet geometry by updating: * the edge vector coordinates * the edge lengths * the face centroids
# * the normals to each edge associated face * the face areas.
# remove non-enclosed faces
sheet.remove(sheet.get_invalid())

# Repeatedly remove all non-hexagonal faces until none remain
while np.any(sheet.face_df['num_sides'].values != 6):
    bad_face = sheet.face_df[sheet.face_df['num_sides'] != 6].index[0]
    drop_face(sheet, bad_face)

sheet.reset_index(order=True)   #continuous indices in all df, vertices clockwise
geom.update_all(sheet)
sheet.get_extra_indices()

# Plot the figure to see the initial setup is what we want.
fig, ax = sheet_view(sheet)
for face, data in sheet.face_df.iterrows():
    ax.text(data.x, data.y, face)
plt.show()
ax.set_title("Initial Bilayer Setup")  # Adding title
ax.set_axis_off()
print('Initial geometry plot generated. \n')

# Add a new attribute to the face_df, called "cell class"
sheet.face_df['cell_class'] = 'default'
sheet.face_df['timer'] = np.nan
total_cell_num = len(sheet.face_df)
# Min and Max values for different phase time.
# I am using 1 hour = 1 time unit in the simulation, the simulation should run for 4 days. So picking 0<t<96 hours.
tau_G1 = 8   # Min G1 phase time is 8 hours
tau_S = 7    # Min S phase time is 7 hours
tau_G2 = 3   # Min G2 phase time is 3 hours
tau_M = 0.5   # Min M phase time is 0.5 hours
tau_F = 4    # Min F phase time is 4 hours
stb_age = 35      # After 35 hours, STB units can start to extrude with a certain probability at each time step.
print('New attributes: cell_class; timer created for all cells. \n ')
CT_classes = ["G1", "S", "M", "G2"]

for i in range(0,num_x-2):  # These are the indices of the bottom layer.
    # All CTs assigned with class ‘G1’, ‘S’, ‘M’, or ‘G2’ based on probabilities that reflect typical times in each stage of the cell cycle
    # Draw a random number between 0 and 1, it's G1 if  < 11/24, S if < 19/24, M if < 20/24, else, G2.
    random_num = rng.random()
    if random_num < 11/24:
        sheet.face_df.loc[i,'cell_class'] = 'G1'
        sheet.face_df.loc[i, 'timer'] = tau_G1
    elif 11/24 <= random_num < 19/24:
        sheet.face_df.loc[i,'cell_class'] = 'S'
        sheet.face_df.loc[i, 'timer'] = tau_S
    elif 19/24 <= random_num < 20/24:
        sheet.face_df.loc[i,'cell_class'] = 'M'
        sheet.face_df.loc[i, 'timer'] = tau_M
    else:
        sheet.face_df.loc[i,'cell_class'] = 'G2'
        sheet.face_df.loc[i, 'timer'] = tau_G2

for i in range(num_x-2,len(sheet.face_df)):     # These are the indices of the top layer.
    sheet.face_df.loc[i,'cell_class'] = 'STB'
    sheet.face_df.loc[i, 'timer'] = np.nan

# Add dynamics to the model, start with effectors, then change values.
model = model_factory([
    effectors.LineTension,
    effectors.FaceContractility,
    effectors.FaceAreaElasticity
])

specs = {
    'edge': {
        'is_active': 1,
        'line_tension': 10,
        'ux': 0.0,
        'uy': 0.0,
        'uz': 0.0
    },
    'face': {
        'area_elasticity': 110,
        'contractility': 0,
        'is_alive': 1,
        'prefered_area': 2},
    'settings': {
        'grad_norm_factor': 1.0,
        'nrj_norm_factor': 1.0
    },
    'vert': {
        'is_active': 1
    }
}
sheet.vert_df['viscosity'] = 1
# Update the specs (adds / changes the values in the dataframes' columns)
sheet.update_specs(specs, reset=True)
geom.update_all(sheet)

# Adjust for cell-boundary adhesion force.
for i in sheet.edge_df.index:
    if sheet.edge_df.loc[i, 'opposite'] == -1:
        sheet.edge_df.loc[i, 'line_tension'] *= 2
    else:
        continue

# Also update the coefficient value for cell area elasticity
# update_area_elasticity(sheet = sheet,default_value = 110, multiplier = 0.8)

geom.update_all(sheet)

# Use QS solver to start with the steady state of the system.
solver = QSSolver()
res = solver.find_energy_min(sheet, geom, model)
print("Successfull gradient descent? ", res['success'])

# Deactivate the edges between STB units.
for i in sheet.edge_df.index:
    if sheet.edge_df.loc[i,'opposite'] != -1:
        associated_cell = sheet.edge_df.loc[i,'face']
        opposite_edge = sheet.edge_df.loc[i,'opposite']
        opposite_cell = sheet.edge_df.loc[opposite_edge,'face']
        if sheet.face_df.loc[associated_cell,'cell_class'] == 'STB' and sheet.face_df.loc[opposite_cell,'cell_class'] == 'STB':
            sheet.edge_df.loc[i,'is_active'] = 0
            sheet.edge_df.loc[opposite_edge,'is_active'] = 0

# Deactivate the vertices associated with the four corner cells
corner_cells = [0, num_x-3, num_x-2, len(sheet.face_df)-1]
fix_vert_set = set()
for cell in corner_cells:
    # Assign these cells into 'boundary' class, hence no cell class change on them.
    sheet.face_df.loc[cell,"cell_class"] = "boundary_fixed"
    sheet.face_df.loc[cell,"timer"] = np.nan
    # sheet.face_df.loc[cell,'is_alive'] = 0
    vert_list = sheet.edge_df[sheet.edge_df['face'] == cell][['srce', 'trgt']].values.flatten()
    fix_vert_set.update(vert_list)
for vert in fix_vert_set:
    sheet.vert_df.loc[vert,'is_active'] = 0

for cell in [1,num_x-4]:
    sheet.face_df.loc[cell,'cell_class'] = 'stay_as_original'
    sheet.face_df.loc[cell,'timer'] = np.nan

draw_specs = sheet_spec()
# --- Faces ---
draw_specs['face']['visible'] = True
sheet.face_df['color'] = (sheet.face_df['cell_class'].map({'boundary_fixed': 0.1, 'STB': 0.5}).fillna(0.9))
draw_specs['face']['color'] = sheet.face_df['color']
draw_specs['face']['alpha'] = 0.2
# --- Edges ---
draw_specs['edge']['visible'] = True
sheet.edge_df['width'] = sheet.edge_df['is_active'].eq(0).map({True: 2, False: 0.5})
draw_specs['edge']['width'] = sheet.edge_df['width']

fig, ax = sheet_view(sheet, ['x', 'y'], **draw_specs)
ax.set_axis_off()
plt.show()

CT_count, F_count, CT_area = cell_population_record(sheet)
print(f'\n There are {CT_count} CTs and {F_count} F cells.')

result_plots_dir = "fusion_uniform_k_alapha_result_plots"
os.makedirs(result_plots_dir, exist_ok=True)
filename = f"code_test.hdf5"
filepath = os.path.join(result_plots_dir, filename)
hdf5.save_datasets(filepath, sheet)

# Set the threshold values for mesh restructure.
t1_threshold = sheet.edge_df['length'].mean()/10
t2_threshold = sheet.face_df['area'].mean()/10
d_min = t1_threshold
d_sep = d_min *1.5
max_movement = t1_threshold / 2
default_tension = sheet.specs.get('edge').get('line_tension')
# Initialise the tools for tracking the evolution of system:
time_list = []
next_save_time = 0      # we save the system into hdf5 file at the beginning
save_interval = 6       # we then save it every 6 simulation hours
STB_area = []
CT_area_tracking = []
CT_num_tracking = []
F_num_tracking = []
# Also keep the record for initial stb area, stb-ct interface length and stb mean thickness.
initial_stb_area = sheet.face_df.loc[sheet.face_df['cell_class'] == 'STB', 'area'].sum()
initial_stb_ct_interface_length = stb_ct_interface_length(sheet)
initial_stb_thickness = initial_stb_area/initial_stb_ct_interface_length


# Start simulating.
t = 0
t_end = 24

while t <= t_end:
    dt = 0.01  # initial time step, will be updated dynamically later.

    # Mesh restructure check
    # T1 transition, edge rearrangment check
    while True:
        # Check for any edge below the threshold, starting from index 0 upwards
        edge_to_process = None
        # Clean up the vertex mesh to make sure all polygons are valid.
        invalid_edges = sheet.get_invalid()
        unclosed_faces = list(set(sheet.edge_df.loc[invalid_edges, 'face']))
        for face in unclosed_faces:
            try:
                close_face(sheet, face)
            except ValueError:
                pass
        geom.update_all(sheet)
        for index in sheet.edge_df.index:
            if sheet.edge_df.loc[index, 'length'] < t1_threshold:
                # Adding safeguard to skip malformed transitions
                srce = sheet.edge_df.loc[index, 'srce']
                trgt = sheet.edge_df.loc[index, 'trgt']
                # Check for duplicate edges that would cause T1 to break topology
                edge_face = sheet.edge_df.loc[index, 'face']
                is_duplicate = (
                                       (sheet.edge_df['face'] == edge_face) &
                                       (sheet.edge_df['srce'] == srce) &
                                       (sheet.edge_df['trgt'] == trgt)
                               ).sum() > 1

                if is_duplicate:
                    print(f"Skipping edge {index} due to duplicate srce-trgt-face entry.")
                    continue
                edge_to_process = index
                edge_length = sheet.edge_df.loc[edge_to_process, 'length']
                # print(f'Edge {edge_to_process} is too short: {edge_length}')
                # Process the identified edge with T1 transition
                type1_transition(sheet, edge_to_process, remove_tri_faces=False, multiplier=2)
                # Post-processing the mesh after a T1 transition
                sheet.reset_index(order=True)
                geom.update_all(sheet)
                sheet.remove(sheet.get_invalid()) # clean up bad faces/edges
                sheet.get_extra_indices()
                break
                # Exit the loop if no edges are below the threshold
        if edge_to_process is None:
            break
    geom.update_all(sheet)

    # T2 transition check.
    tri_faces = sheet.face_df[(sheet.face_df["num_sides"] < 4) &
                              (sheet.face_df["area"] < t2_threshold)].index
    while len(tri_faces):
        remove_face(sheet, tri_faces[0])
        # Recompute the list of triangular faces below the area threshold after each removal
        tri_faces = sheet.face_df[(sheet.face_df["num_sides"] < 4) &
                                  (sheet.face_df["area"] < t2_threshold)].index
    sheet.reset_index(order=True)
    geom.update_all(sheet)

    # T3 transition.
    boundary_edges, boundary_vertices = boundary_ids(sheet)
    T3(sheet, boundary_vertices, boundary_edges, length_threshold=d_min, multiplier=1.5)
    sheet.reset_index(order=True)
    geom.update_all(sheet)
    sheet.remove(sheet.get_invalid())
    sheet.get_extra_indices()

    ### Cell class governing section starts.
    # For a mature 'S' Cell, it goes to 'G2' Class
    S_cells = sheet.face_df.index[sheet.face_df['cell_class'] == 'S'].tolist()
    for cell in S_cells:
        if sheet.face_df.loc[cell, 'timer'] >0:
            sheet.face_df.loc[cell, 'timer'] -= dt
        else:
            sheet.face_df.loc[cell, 'cell_class'] = 'G2'
            sheet.face_df.loc[cell, 'timer'] = tau_G2

    # A cell that has done the delay time in G2 class, it must become 'F' or 'M' class.
    # If a cell doesn't touch STB, then it has zero probability of F; if it's not a boundary CT, then it can be F or M.
    G2_cells = sheet.face_df.index[sheet.face_df['cell_class'] == 'G2'].tolist()
    for cell in G2_cells:
        if sheet.face_df.loc[cell, 'timer'] < 0:
            neighbours = list(sheet.get_neighbors(cell))
            # Count the number of STB neighbours the cell has.
            # A cell that has finished its G2 delay must become 'F' or 'M'.
            # It can become 'F' only if it touches exactly 2 STB neighbours and has no boundary edge.
            # Even then, it fuses with 30% probability. Otherwise it becomes 'M'.
            neighbours_df = sheet.face_df.loc[neighbours]
            stb_count = (neighbours_df['cell_class'] == 'STB').sum()
            cell_edges = sheet.edge_df[sheet.edge_df['face'] == cell]
            has_boundary_edge = (cell_edges['opposite'] == -1).any()
            cell_fate_roulette = rng.random()
            if stb_count == 2 and not has_boundary_edge and cell_fate_roulette < 0.3:
                sheet.face_df.loc[cell, 'cell_class'] = 'F'
                sheet.face_df.loc[cell, 'timer'] = tau_F
            else:
                # If the first condition is not satisfied, we assign the cell to 'M', because it must be transitioned out of 'G2'.
                sheet.face_df.loc[cell, 'cell_class'] = 'M'
                sheet.face_df.loc[cell, 'timer'] = tau_M
        else:
            sheet.face_df.loc[cell, 'timer'] -= dt

    # Cell division.
    # For all cells in "M", divide the cell. Then cells become "G1".
    # Cells in "M" class can be divided.
    cells_can_divide = sheet.face_df.index[sheet.face_df['cell_class'] == 'M'].tolist()
    for index in cells_can_divide:
        if sheet.face_df.loc[index, 'timer'] > 0:
            sheet.face_df.loc[index, 'timer'] -= dt
        else:
            daughter_index = division_mt(sheet, rng=rng, cell_id=index)
            sheet.face_df.loc[index, 'cell_class'] = 'G1'
            sheet.face_df.loc[daughter_index, 'cell_class'] = 'G1'
            # Add a timer for each cell enters "G1".
            sheet.face_df.loc[index, 'timer'] = tau_G1
            sheet.face_df.loc[daughter_index, 'timer'] = tau_G1
    sheet.reset_index()
    sheet.reset_topo()
    geom.update_all(sheet)

    # At the end of the timer, "G1" class becomes "S".
    G1_cells = sheet.face_df.index[sheet.face_df['cell_class'] == 'G1'].tolist()
    for cell in G1_cells:
        if sheet.face_df.loc[cell, 'timer'] < 0:
            sheet.face_df.loc[cell, 'cell_class'] = 'S'
            sheet.face_df.loc[cell, 'timer'] = tau_S
        else:
            sheet.face_df.loc[cell, 'timer'] -= dt

    # At the end of a timer, "F" class becomes "STB" and dummy edge is generated.
    F_uids = sheet.face_df.loc[sheet.face_df['cell_class'] == 'F', 'unique_id'].tolist()
    for uid in F_uids:
        idx = sheet.face_df.index[sheet.face_df['unique_id'] == uid][0]  # fresh lookup each time
        if sheet.face_df.loc[idx, 'timer'] < 0:
            print(f'fusing cell with unique_id {uid}')
            fused_uid = fuse_single_cell(sheet, idx, 10 * d_min,tau_F)
            if fused_uid is None:
                continue  # postponed; timer was already extended
            idx = sheet.face_df.index[sheet.face_df['unique_id'] == fused_uid][0]
            sheet.face_df.loc[idx, 'cell_class'] = 'STB'
            sheet.face_df.loc[idx, 'timer'] = 0
            geom.update_all(sheet)
        else:
            sheet.face_df.loc[idx, 'timer'] -= dt

    sheet.reset_index()
    sheet.reset_topo()
    geom.update_all(sheet)

    # # Extrude the 'E' units before assigning new 'E' units.
    # E_units = sheet.face_df.index[sheet.face_df['cell_class'] == 'E'].tolist()
    # for unit in E_units:
    #     stb_extrusion(sheet, unit)
    # geom.update_all(sheet)
    #
    # # Work on STB units
    # STB_units = sheet.face_df.index[sheet.face_df['cell_class'] == 'STB'].tolist()
    # for unit in STB_units:
    #     if sheet.face_df.loc[unit, 'timer'] > stb_age:
    #         sheet.face_df.loc[unit, 'cell_class'] = 'E'  # Mark the cell as extruding.
    #         stb_detach(sheet, geom, unit)
    #     else:
    #         sheet.face_df.loc[unit, 'timer'] += dt
    # geom.update_all(sheet)

    # Update dummy edges after all cell class changes.
    auto_dummy_edges(sheet, default_tension = default_tension, only_dummy = False)
    # update_area_elasticity(sheet=sheet, default_value=110, multiplier=0.8)

    # Force computing and updating positions.
    valid_active_verts = sheet.active_verts[sheet.active_verts.isin(sheet.vert_df.index)]
    pos = sheet.vert_df.loc[valid_active_verts, sheet.coords].values
    # get the movement of position based on dynamical dt.
    dt, movement = time_step_bot(sheet, dt, max_dist_allowed=max_movement)
    new_pos = pos + movement
    dt = Decimal(dt)
    # Save the new positions back to `vert_df`
    sheet.vert_df.loc[valid_active_verts, sheet.coords] = new_pos
    geom.update_all(sheet)

    # Tracking STB Area.
    real_time_hours = t
    total_STB = sheet.face_df.loc[sheet.face_df['cell_class'] == 'STB', 'area'].sum()
    STB_area.append(total_STB)
    time_list.append(real_time_hours)
    # Print time in console.
    print(f'At time {real_time_hours:.4f} hours\n')

    # Tracking different cell populations.
    current_CTs, current_Fs, current_CT_area = cell_population_record(sheet)
    CT_num_tracking.append(current_CTs)
    F_num_tracking.append(current_Fs)
    CT_area_tracking.append(current_CT_area)

    # Generate the plot at this time step.
    update_draw_specs(sheet, draw_specs)  # Update drawing specifications based on current sheet state
    fig, ax = sheet_view(sheet, ['x', 'y'], **draw_specs)
    ax.title.set_text(f'time = {real_time_hours:.4f}')
    ax.set_axis_off()
    # Save to file instead of showing.
    frame_path = f"fusion_uniform_k_alapha/frame_{real_time_hours:.4f}.png"
    plt.savefig(frame_path)
    plt.close(fig)  # Close figure to prevent memory leaks

    # Check the time to see if we want to save the system into HDF5 file.
    if t >= next_save_time:
        filename = f"simulation_{next_save_time:.0f}.hdf5"
        filepath = os.path.join(result_plots_dir, filename)
        hdf5.save_datasets(filepath, sheet)
        print(f"Saved simulation at {next_save_time} hours")
        # update the next save time so we won't over-saving.
        next_save_time += save_interval

    # Update time_point
    t += dt

final_stb_area = sheet.face_df.loc[sheet.face_df['cell_class'] == 'STB', 'area'].sum()
final_stb_ct_interface_length = stb_ct_interface_length(sheet)
final_stb_thickness = final_stb_area/final_stb_ct_interface_length

# Save the final simulation state
final_filepath = os.path.join(result_plots_dir,"fusion_uniform_k_alapha_final.hdf5")
hdf5.save_datasets(final_filepath, sheet)

""" Generate the video based on the frames saved. """
# Path to folder containing the frame images
frame_folder = frames_dir

# Helper function to extract the numeric part from a filename
# For example, from "frame_12.png", it extracts 12
def extract_number(fname):
    match = re.search(r'\d+', fname)
    return int(match.group()) if match else -1  # If no number found, use -1

# List and numerically sort all .png files in the frame folder
frame_files = sorted([
    os.path.join(frame_folder, fname)
    for fname in os.listdir(frame_folder)
    if fname.endswith('.png')  # Only include PNG files
], key=lambda x: extract_number(os.path.basename(x)))  # Sort by extracted number

# Create a video with 15 frames per second, change the name to whatever you want the name of mp4 to be.
with imageio.get_writer('fusion_uniform_k_alapha.mp4', fps=15, format='ffmpeg') as writer:
    # Read and append each frame in sorted order
    for filename in frame_files:
        image = imageio.imread(filename)  # Load image from the folder
        writer.append_data(image)        # Write image to video



plt.figure(figsize=(8, 5))
plt.plot(time_list, STB_area, label='Total STB Area', color='purple')
plt.xlabel('Time')
plt.ylabel('STB Area')
plt.title('STB Area Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(result_plots_dir, 'stb_area_over_time.png'),dpi = 500)
plt.close()

# Genrate a number of CTs against time plot.
plt.figure()
plt.plot(time_list, CT_num_tracking, color='darkred')
plt.xlabel('Time')
plt.ylabel('Number of CTs in the system')
plt.title('CT population over time')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(result_plots_dir, 'CT_population.png'),dpi = 500)
plt.close()

# Genrate a number of F cells against time plot.
plt.figure()
plt.plot(time_list, F_num_tracking, color='darkred')
plt.xlabel('Time')
plt.ylabel('Number of F-class cells in the system')
plt.title('F cell population over time')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(result_plots_dir, 'F_population.png'),dpi = 500)
plt.close()

# Create a DataFrame with all tracked quantities
df = pd.DataFrame({
    "time_hours": time_list,
    "CT_number": CT_num_tracking,
    "F_number": F_num_tracking,
    "STB_area": STB_area,
    "CT_area" : CT_area_tracking
})

# Save to CSV
df.to_csv(os.path.join(result_plots_dir, "fusion_uniform_k_alapha.csv"),index=False)
print("Saved csv file \n")

print(f' The initial STB area is {initial_stb_area:.2f},\n the initial STB-CT interface length is {initial_stb_ct_interface_length:.2f},\n and the initial mean thickness is {initial_stb_thickness:.2f}.\n')
print(f' The final STB area is {final_stb_area:.2f},\n the final STB-CT interface length is {final_stb_ct_interface_length:.2f},\n and the final mean thickness is {final_stb_thickness:.2f}.\n')

print('\n This is the end of this script. (＾• ω •＾) ')
