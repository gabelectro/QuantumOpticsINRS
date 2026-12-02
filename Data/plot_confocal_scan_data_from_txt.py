import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog

# ==============================
# 1. Select input file
# ==============================

root = Tk()
root.withdraw()

filename = filedialog.askopenfilename(
    title="Select Confocal Scan Data",
    filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
)

root.destroy()

if not filename:
    raise FileNotFoundError("No file selected.")

# ==============================
# 2. Read data
# ==============================

data = pd.read_csv(
    filename,
    sep=r'\s+',
    comment='#',
    header=None,
    names=[
        'Target_X', 'Actual_X',
        'Target_Y', 'Actual_Y',
        'Serial', 'Power', 'Time'
    ]
)

# Extract coordinates and optical power
x = data['Target_X'].to_numpy()
y = data['Target_Y'].to_numpy()
power = data['Power'].to_numpy()

# ==============================
# 3. Reconstruct 2D scan map
# ==============================

x_positions = np.sort(np.unique(x))
y_positions = np.sort(np.unique(y))

Nx = len(x_positions)
Ny = len(y_positions)

scan_map = np.full((Ny, Nx), np.nan)

for xi, yi, p in zip(x, y, power):

    ix = np.argmin(np.abs(x_positions - xi))
    iy = np.argmin(np.abs(y_positions - yi))

    scan_map[iy, ix] = p

# ==============================
# 4. Plot confocal scan map
# ==============================

fig, ax = plt.subplots(figsize=(9, 7))

im = ax.imshow(
    scan_map,
    extent=[
        x_positions.min(), x_positions.max(),
        y_positions.min(), y_positions.max()
    ],
    origin='lower',
    aspect='equal',
    cmap='jet',
    interpolation='nearest'
)

# Colorbar
cbar = fig.colorbar(im, ax=ax)
cbar.set_label('Optical Power (W)', fontsize=16, fontname='Arial')
cbar.ax.tick_params(labelsize=13)

# Axis labels
ax.set_xlabel('X (µm)', fontsize=18, fontname='Arial')
ax.set_ylabel('Y (µm)', fontsize=18, fontname='Arial')

# Axis formatting
ax.tick_params(
    axis='both',
    which='both',
    direction='in',
    labelsize=14,
    top=True,
    right=True
)

ax.minorticks_on()

for spine in ax.spines.values():
    spine.set_linewidth(1.5)

# Show plot
plt.tight_layout()
plt.show()